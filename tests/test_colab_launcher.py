"""LOT G.6: a Phase 4 run survives the loss of its Colab session, and only a complete one is marked as finished."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parent.parent
for d in ("scripts/colab", "tests"):
    sys.path.insert(0, str(ROOT / d))

import run_p4_part_b as launcher  # noqa: E402
import test_audit_train_resume_and_masks as base  # noqa: E402  (the module: importing its TestCase would run it again)

FILES = ("ckpt.pt", "last.pt", "stats.json", "results.json", "train.log", "tok64.model")


class TestColabLauncher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.data, self.sp = base._make_synthetic_dataset(self.tmp / "set")
        self.commands = []
        for name, value in (("ROOT", ROOT), ("DRIVE_RUNS", self.tmp / "drive"), ("DEVS", ["dv"]), ("PIECES", "tok64.model")):
            p = mock.patch.object(launcher, name, value)
            p.start()
            self.addCleanup(p.stop)

    def session(self, vm, stop_at=None):
        """One Colab session: its own empty local disk, the shared Drive, the real trainer on a tiny set."""
        def command(local_dir, arch, seed, steps, eval_every, ipa_weight, ipa_cache, resume_arg):
            cmd = base.TestTrainResumeAndMasks._base_cmd(None, self.data, local_dir, self.sp, steps=steps)
            cmd += [*resume_arg, *(["--stop-at", str(stop_at)] if stop_at else [])]
            self.commands.append(cmd)
            return cmd
        out = io.StringIO()
        with mock.patch.object(launcher, "LOCAL_RUNS", self.tmp / vm), mock.patch.object(launcher, "train_command", command), contextlib.redirect_stdout(out):
            launcher.run_job("job", "d160", 42, 8, eval_every=4)
        return out.getvalue()

    def drive(self, name):
        return self.tmp / "drive" / "job" / name

    def test_lost_session_resumes_on_a_fresh_disk_and_ends_like_an_uninterrupted_run(self):
        self.session("vm1", stop_at=5)
        self.drive("results.json").unlink()  # the session died before the end: only the checkpoint and log are on Drive
        out = self.session("vm2")
        self.assertIn("[resume] restoring ckpt.pt", out)
        self.assertEqual(self.commands[-1][-2:], ["--resume", str(self.tmp / "vm2" / "job" / "ckpt.pt")])
        for fn in FILES:
            self.assertEqual(launcher.sha256(self.drive(fn)), launcher.sha256(self.tmp / "vm2" / "job" / fn), fn)
        log = self.drive("train.log").read_text()
        self.assertIn('"step": 5', log)  # first session kept
        self.assertIn("resume mode: exact", log)
        resumed = torch.load(self.drive("ckpt.pt"), weights_only=False)
        with mock.patch.object(launcher, "DRIVE_RUNS", self.tmp / "drive_ref"):
            self.session("vm_ref")
        ref = torch.load(self.tmp / "drive_ref" / "job" / "ckpt.pt", weights_only=False)
        self.assertEqual((resumed["step"], resumed["updates_applied"]), (8, 8))
        self.assertTrue(all(torch.allclose(resumed["model"][k].float(), ref["model"][k].float(), atol=1e-5) for k in ref["model"]))
        done = len(self.commands)
        self.assertIn("[skip] job already completed", self.session("vm3"))
        self.assertEqual(len(self.commands), done)

    def test_files_of_different_steps_are_not_marked_complete(self):
        local = self.tmp / "vm" / "job"
        local.mkdir(parents=True)
        for fn in ("stats.json", "train.log", "tok64.model"):
            (local / fn).write_text("x")
        torch.save({"step": 4}, local / "ckpt.pt")
        torch.save({"step": 8}, local / "last.pt")
        (local / "results.json").write_text(json.dumps({"final": {"steps": 8}}))
        with self.assertRaisesRegex(RuntimeError, "different steps"):
            launcher.finish_run(local, self.drive("x").parent)
        self.assertFalse(self.drive("results.json").exists())


if __name__ == "__main__":
    unittest.main()
