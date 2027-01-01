"""LOT G.2: joined clips keep their kind, runs always end, and --resume promises only what it can keep."""
import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
for d in ("src", "train", "tests"):
    sys.path.insert(0, str(ROOT / d))

import train_encoder as te  # noqa: E402
import test_audit_train_resume_and_masks as base  # noqa: E402  (the module: importing its TestCase would run it again)
from tiny_eco.join_clips import groups, join  # noqa: E402

_cmd = base.TestTrainResumeAndMasks._base_cmd


def run(data, out, sp, *extra, steps=6):
    """The last value of a repeated option wins, so `extra` can override the base command."""
    return subprocess.run(_cmd(None, data, out, sp, steps=steps) + [str(e) for e in extra], capture_output=True, text=True)


class TestJoinKeepsKinds(unittest.TestCase):
    def batch(self):
        n = torch.tensor([40, 48, 56, 64, 72, 80])
        x = torch.zeros(6, 80, 80)
        for i, k in enumerate(n.tolist()):
            x[i, :k] = i + 1
        tokens = [[5, 6], [], [7], [], [], [8, 9]]
        has_label = [True, False, True, True, False, True]  # text, teacher-only, text, silence, teacher-only, text
        frames = torch.arange(6)[:, None, None].expand(6, 10, 4).to(torch.uint8).clone()
        return x, n, tokens, has_label, [frames, n // 8]

    def test_kinds_are_never_mixed(self):
        x, n, tokens, has_label, teach = self.batch()
        out, m, toks, lab, t, real, joined = join(x, n, tokens, has_label, teach)
        self.assertTrue(joined)
        self.assertEqual(toks, [[5, 6, 7, 8, 9], [], []])
        self.assertEqual(lab, [True, False, True])  # text, teacher-only, annotated silence
        members = [sorted({int(v) - 1 for v in row[:k, 0].unique() if v > 0}) for row, k in zip(out, m.tolist())]
        self.assertEqual(members, [[0, 2, 5], [1, 4], [3]])
        self.assertEqual(sorted({int(v) for v in t[0][1][real[1]].unique()}), [1, 4])  # the teacher frames follow
        self.assertEqual(int(real.sum()), int((n // 8).sum()))

    def test_a_label_on_an_untranscribed_clip_is_refused(self):
        x, n, tokens, has_label, teach = self.batch()
        tokens[1] = [3]
        with self.assertRaisesRegex(ValueError, "not transcribed carries a label"):
            join(x, n, tokens, has_label, teach)

    def test_a_uniform_batch_is_grouped_as_before(self):
        lengths = [900, 1000, 1100, 1200, 1300, 3000, 10]
        self.assertEqual(groups(lengths, 3400, 4), groups(lengths, 3400, 4, ["text"] * 7))
        self.assertEqual([g for g, _ in groups(lengths, 3400, 4)], [[0, 1, 2], [3, 4], [5, 6]])


class TestRunsEndAndResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = cls.t = Path(cls.tmp.name)
        cls.data, cls.sp = base._make_synthetic_dataset(t / "plain")
        cls.mixed, cls.sp_m = base._make_synthetic_dataset(t / "mixed", mode="mixed")
        cls.unlab, cls.sp_u = base._make_synthetic_dataset(t / "unlab", mode="all_unlabeled")
        cls.long, cls.sp_l = base._make_synthetic_dataset(t / "long")  # labels that cannot fit their audio
        idx = json.loads((cls.long / "tr.index.json").read_text())
        for it in idx:
            it["text"] = " ".join([it["text"]] * 40)
        (cls.long / "tr.index.json").write_text(json.dumps(idx))
        no_loss = ("--kd", 0, "--ipa-weight", 0)
        jobs = {
            "base": (cls.data, cls.sp, (), 6),
            "unordered": (cls.data, cls.sp, ("--stop-at", 3), 6),
            "join": (cls.mixed, cls.sp_m, ("--join-clips",), 10),
            "last_invalid": (cls.long, cls.sp_l, no_loss, 5),
            "all_invalid": (cls.long, cls.sp_l, no_loss, 200),
            "no_transcript_used": (cls.long, cls.sp_l, ("--max-unsupervised-batches", 3), 20),
            "teacher_only": (cls.unlab, cls.sp_u, ("--max-unsupervised-batches", 3), 6),
            "nothing": (cls.unlab, cls.sp_u, no_loss, 6),
        }
        with ThreadPoolExecutor(4) as ex:
            futures = {k: ex.submit(run, d, t / k, sp, *extra, steps=n) for k, (d, sp, extra, n) in jobs.items()}
            cls.r = {k: f.result() for k, f in futures.items()}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def results(self, name):
        self.assertEqual(self.r[name].returncode, 0, self.r[name].stdout + self.r[name].stderr)
        return json.loads((self.t / name / "results.json").read_text())

    def test_joined_run_counts_each_kind(self):
        cov = self.results("join")["loss_coverage"]
        for k in ("clips_labeled", "clips_annotated_silence", "clips_unlabeled"):
            self.assertGreater(cov[k], 0, k)
        self.assertLessEqual(cov["ctc_kept"], cov["clips_labeled"])
        self.assertLessEqual(cov["ipa_kept"], cov["clips_labeled"])

    def test_run_ends_and_saves_when_the_last_batch_is_unusable(self):
        res = self.results("last_invalid")
        self.assertEqual((res["final"]["steps"], res["updates_applied"], res["empty_batches_skipped"]), (5, 0, 5))
        self.assertEqual(torch.load(self.t / "last_invalid" / "ckpt.pt", weights_only=False)["step"], 5)

    def test_endless_unusable_batches_abort(self):
        r = self.r["all_invalid"]
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(f"{te.MAX_EMPTY_BATCHES} batches in a row without any usable loss", r.stderr)

    def test_long_runs_without_transcripts(self):
        r = self.r["no_transcript_used"]
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("3 batches in a row without a usable transcript", r.stderr)
        self.assertEqual(self.results("teacher_only")["longest_unsupervised_streak"], 6)  # no transcript was expected
        self.assertIn("neither transcripts nor teacher targets", self.r["nothing"].stderr)

    def test_resume_of_a_finished_run_does_not_train(self):
        ck = self.t / "base" / "ckpt.pt"
        again = run(self.data, self.t / "again", self.sp, "--resume", ck)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("nothing left to train: step 6", again.stdout)
        res = json.loads((self.t / "again" / "results.json").read_text())
        self.assertEqual((res["final"]["steps"], res["updates_applied"], res["batches_consumed"]), (6, 6, 6))
        a, b = (torch.load(self.t / d / "last.pt", weights_only=False) for d in ("base", "again"))
        self.assertEqual(a["step"], b["step"])
        self.assertTrue(all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"]))

    def test_exact_is_promised_only_with_ordered_batches(self):
        src = self.t / "unordered"
        st = torch.load(src / "ckpt.pt", weights_only=False)
        st["args"]["ordered_batches"] = st["ordered_batches"] = False
        st["resume_fingerprints"]["ordered_batches"] = st["resume_fingerprints"]["options"]["ordered_batches"] = False
        torch.save(st, src / "free.pt")
        cmd = [c for c in _cmd(None, self.data, self.t / "free", self.sp, steps=6) if c != "--ordered-batches"]
        r = subprocess.run(cmd + ["--resume", str(src / "free.pt")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("resume mode: approximate", r.stdout)
        self.assertIn("order of the clips is not reproducible", r.stdout)


class TestCheckResume(unittest.TestCase):
    ARGS = dict(
        seed=42, batch_frames=500, ordered_batches=True, lr=0.002, warmup=20, ema=0.99, dropout=0.05, clip=2.0, weight_decay=0.05,
        kd=1.0, kd_format="mvq", kd_layers=[8, 16], kd_taps=[7, 11], mask_teacher_padding=True, ipa_weight=0.15, inter_weight=0.3,
        augment=True, augment_strength=0.4, tempo_prob=0.4, edges=0.3, time_masks=2, cr=0.0, hard_cuts=False, join_clips=False,
        streaming=False, chunks=[2, 4], d=160, out="x", device="cpu", minutes=5.0, train=["tr"], ipa_cache="a.pt",
    )

    def current(self, **change):
        args = argparse.Namespace(**{**self.ARGS, **change})
        return {"train_specs": list(args.train), "ipa_cache_sha256": "h1", "kd_meta_sha256": "k1", "options": te.resume_options(args)}

    def check(self, state, current, **kw):
        return te.check_resume(state, current, {"edges": 0.0, "dropout": 0.1}.get, **kw)

    def test_each_option_that_changes_the_updates_is_compared(self):
        full = {"resume_fingerprints": self.current()}
        self.assertEqual(self.check(full, self.current()), [])
        self.assertEqual(self.check(full, self.current(out="y", device="cuda", minutes=9.0, chunks=[8])), [])  # without effect
        for k, v in dict(lr=0.001, warmup=5, ema=0.9, dropout=0.0, kd=0.5, kd_taps=[6, 11], kd_format="u8", ipa_weight=0.3, augment_strength=1.0,
                         edges=0.0, seed=1, time_masks=3, cr=0.1, hard_cuts=True, join_clips=True, inter_weight=0.5, weight_decay=0.0).items():
            with self.assertRaisesRegex(ValueError, f"mismatch on '{k}'"):
                self.check(full, self.current(**{k: v}))
        for k in ("ipa_cache_sha256", "kd_meta_sha256"):
            with self.assertRaisesRegex(ValueError, f"mismatch on '{k}'"):
                self.check(full, {**self.current(), k: "other"})
        why = self.check(full, self.current(lr=0.001), allow_schedule_change=True)
        self.assertEqual(why, ["--lr changed from 0.002 to 0.001"])

    def test_old_checkpoints_are_checked_through_their_args(self):
        old = {"args": dict(self.ARGS)}
        why = self.check(old, self.current())
        self.assertIn("legacy checkpoint without resume_fingerprints", why)
        self.assertIn("ipa_cache_sha256 was not recorded", why)
        for k, v in dict(seed=7, lr=0.1, ema=0.5, train=["other"]).items():
            with self.assertRaisesRegex(ValueError, "mismatch on"):
                self.check({"args": {**self.ARGS, k: v}}, self.current())
        part = {k: v for k, v in self.ARGS.items() if k != "edges"}  # the option did not exist yet: default 0.0
        self.check({"args": part}, self.current(edges=0.0))
        with self.assertRaisesRegex(ValueError, "default, not recorded"):
            self.check({"args": part}, self.current(edges=0.3))


if __name__ == "__main__":
    unittest.main()
