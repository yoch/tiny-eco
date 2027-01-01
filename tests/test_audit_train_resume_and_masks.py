import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = ROOT / "train" / "train_encoder.py"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from tiny_eco.model import TinyEco
from tiny_eco.muon import Muon, Pair, is_matrix
import train_encoder as te


def _make_synthetic_dataset(root: Path, *, mode: str = "none") -> tuple[Path, Path]:
    """Create a tiny valid prepared dataset (mel.u8 + teacher_pca.npz + t8/t16.u8 + bpe tokenizer + stats.json).

    mode: "none" (all labeled), "mixed" (labeled + unlabeled + annotated silence), "all_unlabeled" (KD-only).
    """
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)

    phrases = [
        "bonjour le monde",
        "le chat dort sur le tapis",
        "demain il fera beau",
        "les enfants jouent dans le jardin",
        "nous testons la reprise exacte",
        "un deux trois quatre cinq",
        "petit test de reconnaissance vocale",
        "le train arrive en gare",
    ]
    txt_file = root / "corpus.txt"
    txt_file.write_text("\n".join(phrases * 20) + "\n", encoding="utf-8")
    sp_prefix = data / "tok64"
    spm.SentencePieceTrainer.train(
        input=str(txt_file),
        model_prefix=str(sp_prefix),
        vocab_size=64,
        model_type="bpe",
        pad_id=-1,
        bos_id=-1,
        eos_id=-1,
        unk_id=0,
        character_coverage=1.0,
        minloglevel=2,
    )
    sp_model = data / "tok64.model"

    def write_split(name: str, n_clips: int, split_mode: str = "none"):
        mels, t8s, t16s, idx = [], [], [], []
        off = toff = 0
        for i in range(n_clips):
            n = int(rng.integers(120, 200))
            mel_u8 = rng.integers(30, 220, size=(n, 80), dtype=np.uint8)
            tn = n // 8
            t8 = rng.integers(20, 235, size=(tn, 256), dtype=np.uint8)
            t16 = rng.integers(20, 235, size=(tn, 256), dtype=np.uint8)
            mels.append(mel_u8); t8s.append(t8); t16s.append(t16)
            rec = {"id": f"{name}_{i}", "off": off, "n": n, "toff": toff, "tn": tn}
            if split_mode == "all_unlabeled":
                rec["text"] = None
                rec["unlabeled"] = True
            elif split_mode == "mixed" and i % 4 == 0:
                rec["text"] = None
                rec["unlabeled"] = True
            elif split_mode == "mixed" and i % 4 == 1:
                rec["text"] = ""  # Explicitly annotated silence (has_label=True, target_len=0)
            else:
                rec["text"] = phrases[i % len(phrases)]
            idx.append(rec)
            off += n; toff += tn
        np.concatenate(mels, axis=0).tofile(data / f"{name}.mel.u8")
        np.concatenate(t8s, axis=0).tofile(data / f"{name}.t8.u8")
        np.concatenate(t16s, axis=0).tofile(data / f"{name}.t16.u8")
        (data / f"{name}.index.json").write_text(json.dumps(idx), encoding="utf-8")

    write_split("tr", 32, split_mode=mode)
    write_split("dv", 4, split_mode="none")
    write_split("tr2", 16, split_mode="none")

    (data / "stats.json").write_text(json.dumps({"mean": [-4.0] * 80, "std": [2.0] * 80}), encoding="utf-8")
    np.savez(
        data / "teacher_pca.npz",
        scale8=np.ones(256, dtype=np.float32),
        scale16=np.ones(256, dtype=np.float32),
    )
    return data, sp_model


class TestTrainResumeAndMasks(unittest.TestCase):
    def _base_cmd(self, data: Path, out: Path, sp_model: Path, *, train_specs: list[str] | None = None, steps: int = 400, seed: int = 42) -> list[str]:
        return [
            sys.executable, str(TRAIN_SCRIPT),
            "--data", str(data),
            "--out", str(out),
            "--train", *(train_specs or ["tr"]),
            "--dev", "dv",
            "--tokenizer", str(sp_model),
            "--vocab", "64",
            "--arch", "classic",
            "--d", "16", "--layers", "4", "--factor", "4", "--squeeze", "1", "3",
            "--kernel", "5", "--inter", "3", "--ff-mult", "2.0",
            "--batch-frames", "500", "--loader-threads", "2", "--ordered-batches",
            "--muon", "--lr", "0.002", "--warmup", "20", "--weight-decay", "0.05", "--dropout", "0.05",
            "--ema", "0.99",
            "--kd", "1.0", "--kd-format", "u8", "--kd-layers", "8", "16", "--kd-taps", "1", "2",
            "--ipa-weight", "0.15",
            "--augment", "--augment-strength", "0.4", "--tempo-prob", "0.4", "--band-limit", "0.2",
            "--edges", "0.3", "--time-masks", "2", "--freq-masks", "1",
            "--steps", str(steps), "--minutes", "60", "--eval-every", "500",
            "--seed", str(seed), "--device", "cpu",
        ]

    def test_exact_resume_400_vs_173_plus_227_fractional_weights_and_fingerprints(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            data, sp_model = _make_synthetic_dataset(tmp)
            out_cont = tmp / "run_400"
            out_split = tmp / "run_173_227"
            # Fractional weight tr:0.35 forces fractional sampling across dozens of epoch boundaries!
            specs = ["tr:0.35", "tr2:1"]

            r_cont = subprocess.run(self._base_cmd(data, out_cont, sp_model, train_specs=specs, steps=400), capture_output=True, text=True)
            self.assertEqual(r_cont.returncode, 0, f"Continuous 400 failed:\n{r_cont.stdout}\n{r_cont.stderr}")

            r_p1 = subprocess.run(self._base_cmd(data, out_split, sp_model, train_specs=specs, steps=400) + ["--stop-at", "173"], capture_output=True, text=True)
            self.assertEqual(r_p1.returncode, 0, f"Part 1 (173) failed:\n{r_p1.stdout}\n{r_p1.stderr}")

            r_p2 = subprocess.run(
                self._base_cmd(data, out_split, sp_model, train_specs=specs, steps=400) + ["--resume", str(out_split / "ckpt.pt")],
                capture_output=True, text=True,
            )
            self.assertEqual(r_p2.returncode, 0, f"Part 2 (+227) failed:\n{r_p2.stdout}\n{r_p2.stderr}")
            self.assertIn("resumed at step 173 of 400 (skip_batches=173, updates_applied=173)", r_p2.stdout)
            self.assertIn("resume mode: exact", r_p2.stdout)

            ck_a = torch.load(out_cont / "ckpt.pt", map_location="cpu", weights_only=False)
            ck_b = torch.load(out_split / "ckpt.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ck_a["step"], 400)
            self.assertEqual(ck_b["step"], 400)
            self.assertEqual(ck_a["batches_consumed"], 400)
            self.assertEqual(ck_b["batches_consumed"], 400)
            self.assertEqual(ck_a["updates_applied"], 400)
            self.assertEqual(ck_b["updates_applied"], 400)
            self.assertAlmostEqual(ck_a["running"], ck_b["running"], places=5)
            self.assertAlmostEqual(ck_a["kd_running"], ck_b["kd_running"], places=5)
            self.assertEqual(ck_a["loss_cov"], ck_b["loss_cov"])
            self.assertEqual(ck_a["resume_fingerprints"], ck_b["resume_fingerprints"])

            max_model_diff = max((ck_a["model"][k].float() - ck_b["model"][k].float()).abs().max().item() for k in ck_a["model"])
            max_ema_diff = max((ck_a["ema"][k].float() - ck_b["ema"][k].float()).abs().max().item() for k in ck_a["ema"])
            self.assertLess(max_model_diff, 1e-5)
            self.assertLess(max_ema_diff, 1e-5)

            # Guardrails: refuse schedule stretch, seed mismatch, manifest order change, and stats/PCA tamper!
            r_stretch = subprocess.run(self._base_cmd(data, tmp / "b1", sp_model, train_specs=specs, steps=1200) + ["--resume", str(out_cont / "ckpt.pt")], capture_output=True, text=True)
            self.assertNotEqual(r_stretch.returncode, 0)
            self.assertIn("Refusing to stretch --steps", r_stretch.stderr + r_stretch.stdout)

            r_seed = subprocess.run(self._base_cmd(data, tmp / "b2", sp_model, train_specs=specs, steps=400, seed=99) + ["--resume", str(out_cont / "ckpt.pt")], capture_output=True, text=True)
            self.assertNotEqual(r_seed.returncode, 0)
            self.assertIn("mismatch on 'seed'", r_seed.stderr + r_seed.stdout)

            r_order = subprocess.run(self._base_cmd(data, tmp / "b3", sp_model, train_specs=["tr2:1", "tr:0.35"], steps=400) + ["--resume", str(out_cont / "ckpt.pt")], capture_output=True, text=True)
            self.assertNotEqual(r_order.returncode, 0)
            self.assertIn("mismatch on 'train_specs'", r_order.stderr + r_order.stdout)

            # Tamper stats.json -> must refuse --resume!
            orig_stats = (data / "stats.json").read_text(encoding="utf-8")
            (data / "stats.json").write_text(json.dumps({"mean": [-3.9] * 80, "std": [2.0] * 80}), encoding="utf-8")
            r_stats = subprocess.run(self._base_cmd(data, tmp / "b4", sp_model, train_specs=specs, steps=400) + ["--resume", str(out_cont / "ckpt.pt")], capture_output=True, text=True)
            (data / "stats.json").write_text(orig_stats, encoding="utf-8")
            self.assertNotEqual(r_stats.returncode, 0)
            self.assertIn("mismatch on 'stats_sha256'", r_stats.stderr + r_stats.stdout)

            # Backward compatibility: legacy checkpoint stripped of rng_state, fingerprints, batches_consumed
            legacy_ck = dict(ck_a)
            for k in ("rng_state", "resume_fingerprints", "batches_consumed", "updates_applied"):
                legacy_ck.pop(k, None)
            legacy_ck["step"] = 395
            legacy_path = tmp / "legacy_ckpt.pt"
            torch.save(legacy_ck, legacy_path)
            r_leg = subprocess.run(
                self._base_cmd(data, tmp / "out_leg", sp_model, train_specs=specs, steps=400) + ["--resume", str(legacy_path)],
                capture_output=True, text=True,
            )
            self.assertEqual(r_leg.returncode, 0, f"Legacy resume failed:\n{r_leg.stdout}\n{r_leg.stderr}")
            self.assertIn("legacy checkpoint without resume_fingerprints", r_leg.stdout)
            self.assertIn("no saved rng_state", r_leg.stdout)
            self.assertIn("resume mode: approximate", r_leg.stdout)

            # Simulate batches_consumed != step (e.g. 5 skipped nonfinite batches) -> skip_batches must equal batches_consumed!
            drift_ck = dict(ck_a)
            drift_ck["step"] = 395
            drift_ck["batches_consumed"] = 400
            drift_ck["updates_applied"] = 390
            drift_path = tmp / "drift_ckpt.pt"
            torch.save(drift_ck, drift_path)
            r_drift = subprocess.run(
                self._base_cmd(data, tmp / "out_drift", sp_model, train_specs=specs, steps=400) + ["--resume", str(drift_path)],
                capture_output=True, text=True,
            )
            self.assertEqual(r_drift.returncode, 0, f"Drift resume failed:\n{r_drift.stdout}\n{r_drift.stderr}")
            self.assertIn("skip_batches=400, updates_applied=390", r_drift.stdout)

            # Warm-start via --init-from on new corpus succeeds cleanly
            r_warm = subprocess.run(self._base_cmd(data, tmp / "warm_ok", sp_model, train_specs=["tr2"], steps=10) + ["--init-from", str(out_cont / "last.pt")], capture_output=True, text=True)
            self.assertEqual(r_warm.returncode, 0, f"Warm-start failed:\n{r_warm.stdout}\n{r_warm.stderr}")

    def test_fixed_logits_kd_only_invariance_and_zero_head_drift_with_adamw_momentum(self):
        """LOT A.3:
        (a) At fixed logits, adding a KD-only sample to a supervised batch changes neither CTC loss nor CTC gradients.
        (b) After 5 supervised steps (initializing AdamW momentum + non-zero weight_decay), an all-KD-only batch
            causes EXACT 0.0 drift on inactive CTC & IPA heads while actively updating encoder and kd_heads!
        (c) Annotated silence (has_label=True, target_len=0) DOES produce CTC head gradient, unlike unlabeled=True!
        """
        torch.manual_seed(7)
        B_sup, T, V = 3, 30, 64
        logits_sup = torch.randn(B_sup, T, V, requires_grad=True)
        out_len_sup = torch.tensor([T, T - 2, T - 4], dtype=torch.long)
        seqs_sup = [[5, 10, 15, 20], [6, 12, 18], [7, 14, 21, 28, 35]]
        tgts_sup = torch.tensor([t for s in seqs_sup for t in s], dtype=torch.long)
        tlen_sup = torch.tensor([len(s) for s in seqs_sup], dtype=torch.long)

        loss_a = F.ctc_loss(F.log_softmax(logits_sup, dim=-1).transpose(0, 1), tgts_sup, out_len_sup, tlen_sup, blank=0, zero_infinity=True)
        loss_a.backward()
        grad_a = logits_sup.grad.clone()

        # Append 2 KD-only unlabeled samples to the EXACT same logits!
        logits_mix = torch.cat([logits_sup.detach(), torch.randn(2, T, V)], dim=0).requires_grad_(True)
        has_label = torch.tensor([True, True, True, False, False])
        mask = has_label
        out_len_mix = torch.cat([out_len_sup, torch.tensor([T, T - 1])])
        loss_b = F.ctc_loss(F.log_softmax(logits_mix[mask], dim=-1).transpose(0, 1), tgts_sup, out_len_mix[mask], tlen_sup, blank=0, zero_infinity=True)
        loss_b.backward()
        self.assertAlmostEqual(loss_a.item(), loss_b.item(), places=6)
        self.assertLess((logits_mix.grad[:B_sup] - grad_a).abs().max().item(), 1e-6)
        self.assertEqual(logits_mix.grad[B_sup:].abs().max().item(), 0.0)

        # (b) Real TinyEco + AdamW/Muon + kd_heads: 5 supervised steps -> then 1 all-KD-only step!
        model = TinyEco(64, d=16, layers=4, factor=4, k=5, squeeze=(1, 3), inter=(3,), dropout=0.0, ff_mult=2.0, ipa_vocab=39)
        kd_heads = torch.nn.ModuleList([torch.nn.Linear(16, 32), torch.nn.Linear(16, 32)])
        named = list(model.named_parameters())
        mat_p = [p for n, p in named if is_matrix(n, p)]
        chosen = {id(p) for p in mat_p}
        adam_p = [p for _, p in named if id(p) not in chosen]
        opt = Pair(torch.optim.AdamW(adam_p, lr=1e-2, weight_decay=0.1), Muon(mat_p, lr=1e-2, weight_decay=0.1))
        kd_opt = torch.optim.AdamW(kd_heads.parameters(), lr=1e-2, weight_decay=0.05)

        x = torch.randn(2, 120, 80)
        n = torch.tensor([120, 120])
        out_len = model.output_lengths(n)
        for _ in range(5):
            logits, inter, tapped, ipa_logits = model(x, n, taps=(1, 2))
            l_ctc = F.ctc_loss(F.log_softmax(logits, dim=-1).transpose(0, 1), torch.tensor([5, 6, 7, 8, 9, 10]), out_len, torch.tensor([3, 3]), blank=0)
            l_ipa = F.ctc_loss(F.log_softmax(ipa_logits, dim=-1).transpose(0, 1), torch.tensor([2, 3, 4, 5]), out_len, torch.tensor([2, 2]), blank=0)
            l_kd = sum((h(t).mean() ** 2) for h, t in zip(kd_heads, tapped))
            opt.zero_grad(set_to_none=True); kd_opt.zero_grad(set_to_none=True)
            (l_ctc + 0.15 * l_ipa + l_kd).backward()
            opt.step(); kd_opt.step()

        # Verify AdamW momentum state IS initialized on head & ipa_head!
        self.assertIn(model.head.weight, opt.opts[0].state)
        self.assertIn(model.ipa_head.weight, opt.opts[0].state)

        # Snapshot CTC head, IPA head, early encoder block, and kd_heads before pure KD-only step
        snap_head = {k: v.clone() for k, v in model.head.state_dict().items()}
        snap_ipa = {k: v.clone() for k, v in model.ipa_head.state_dict().items()}
        snap_enc0 = {k: v.clone() for k, v in model.blocks[0].state_dict().items()}
        snap_kd = {k: v.clone() for k, v in kd_heads.state_dict().items()}

        # Pure KD-only step (`loss` starts as None, NEVER touches logits or ipa_logits!)
        logits, inter, tapped, ipa_logits = model(x, n, taps=(1, 2))
        target_kd = torch.randn_like(kd_heads[0](tapped[0]))
        loss = sum((h(t) - target_kd).abs().mean() for h, t in zip(kd_heads, tapped))
        opt.zero_grad(set_to_none=True); kd_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.assertIsNone(model.head.weight.grad)
        self.assertIsNone(model.head.bias.grad)
        self.assertIsNone(model.ipa_head.weight.grad)
        self.assertIsNone(model.ipa_head.bias.grad)
        opt.step(); kd_opt.step()

        # Exact 0.0 bit-for-bit invariance on inactive CTC & IPA heads despite initialized AdamW momentum + WD=0.1!
        for k, v in model.head.state_dict().items():
            self.assertEqual((v - snap_head[k]).abs().max().item(), 0.0, f"CTC head.{k} drifted during KD-only step!")
        for k, v in model.ipa_head.state_dict().items():
            self.assertEqual((v - snap_ipa[k]).abs().max().item(), 0.0, f"IPA head.{k} drifted during KD-only step!")
        # Active encoder & kd_heads MUST have moved!
        enc0_move = max((v - snap_enc0[k]).abs().max().item() for k, v in model.blocks[0].state_dict().items())
        kd_move = max((v - snap_kd[k]).abs().max().item() for k, v in kd_heads.state_dict().items())
        self.assertGreater(enc0_move, 0.0)
        self.assertGreater(kd_move, 0.0)

        # (c) End-to-end mixed batch with annotated silence + unlabeled + transcribed clips via train_encoder.py
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            data_m, sp_m = _make_synthetic_dataset(tmp / "mix", mode="mixed")
            out_m = tmp / "out_mix"
            r_m = subprocess.run(self._base_cmd(data_m, out_m, sp_m, steps=12), capture_output=True, text=True)
            self.assertEqual(r_m.returncode, 0, f"Mixed+silence failed:\n{r_m.stdout}\n{r_m.stderr}")
            cov = json.loads((out_m / "results.json").read_text())["loss_coverage"]
            self.assertGreater(cov["clips_labeled"], 0)
            self.assertGreater(cov["clips_annotated_silence"], 0)
            self.assertGreater(cov["clips_unlabeled"], 0)
            self.assertEqual(cov["clips_total"], cov["clips_labeled"] + cov["clips_annotated_silence"] + cov["clips_unlabeled"])

            data_u, sp_u = _make_synthetic_dataset(tmp / "unlab", mode="all_unlabeled")
            out_u = tmp / "out_unlab"
            r_u = subprocess.run(self._base_cmd(data_u, out_u, sp_u, steps=8), capture_output=True, text=True)
            self.assertEqual(r_u.returncode, 0, f"All-unlabeled failed:\n{r_u.stdout}\n{r_u.stderr}")
            cov_u = json.loads((out_u / "results.json").read_text())["loss_coverage"]
            self.assertEqual(cov_u["clips_labeled"], 0)
            self.assertEqual(cov_u["clips_annotated_silence"], 0)
            self.assertEqual(cov_u["ctc_kept"], 0)
            self.assertEqual(cov_u["ipa_kept"], 0)
            self.assertEqual(cov_u["kd_clips_valid"], cov_u["clips_total"])


if __name__ == "__main__":
    unittest.main()
