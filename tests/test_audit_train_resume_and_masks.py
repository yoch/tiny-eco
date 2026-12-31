import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = ROOT / "train" / "train_encoder.py"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))


def _make_synthetic_dataset(root: Path, *, include_unlabeled: bool = False, all_unlabeled: bool = False) -> tuple[Path, Path]:
    """Create a tiny valid prepared dataset (mel.u8 + teacher_pca.npz + t8/t16.u8 + bpe tokenizer + stats.json)."""
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)

    # Train a tiny SentencePiece BPE tokenizer (vocab=64)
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

    # Build train split (32 clips of 120..200 frames = 1.2..2.0s) and dev split (4 clips)
    def write_split(name: str, n_clips: int, unlabeled_mode: str = "none"):
        mels = []
        t8s = []
        t16s = []
        idx = []
        off = 0
        toff = 0
        for i in range(n_clips):
            n = int(rng.integers(120, 200))
            mel_u8 = rng.integers(30, 220, size=(n, 80), dtype=np.uint8)
            tn = n // 8
            t8 = rng.integers(20, 235, size=(tn, 256), dtype=np.uint8)
            t16 = rng.integers(20, 235, size=(tn, 256), dtype=np.uint8)
            mels.append(mel_u8)
            t8s.append(t8)
            t16s.append(t16)
            if unlabeled_mode == "all":
                txt = ""
                unlab = True
            elif unlabeled_mode == "mixed" and i % 3 == 0:
                txt = ""
                unlab = True
            else:
                txt = phrases[i % len(phrases)]
                unlab = False
            rec = {"id": f"{name}_{i}", "off": off, "n": n, "toff": toff, "tn": tn, "text": txt}
            if unlab:
                rec["unlabeled"] = True
            idx.append(rec)
            off += n
            toff += tn
        np.concatenate(mels, axis=0).tofile(data / f"{name}.mel.u8")
        np.concatenate(t8s, axis=0).tofile(data / f"{name}.t8.u8")
        np.concatenate(t16s, axis=0).tofile(data / f"{name}.t16.u8")
        (data / f"{name}.index.json").write_text(json.dumps(idx), encoding="utf-8")

    mode = "all" if all_unlabeled else ("mixed" if include_unlabeled else "none")
    write_split("tr", 32, unlabeled_mode=mode)
    write_split("dv", 4, unlabeled_mode="none")
    # Also write a second train split name for corpus-mismatch refusal test
    write_split("tr2", 16, unlabeled_mode="none")

    (data / "stats.json").write_text(json.dumps({"mean": [-4.0] * 80, "std": [2.0] * 80}), encoding="utf-8")
    np.savez(
        data / "teacher_pca.npz",
        scale8=np.ones(256, dtype=np.float32),
        scale16=np.ones(256, dtype=np.float32),
    )
    return data, sp_model


class TestTrainResumeAndMasks(unittest.TestCase):
    def _base_cmd(self, data: Path, out: Path, sp_model: Path, *, train_set: str = "tr", steps: int = 400) -> list[str]:
        return [
            sys.executable, str(TRAIN_SCRIPT),
            "--data", str(data),
            "--out", str(out),
            "--train", train_set,
            "--dev", "dv",
            "--tokenizer", str(sp_model),
            "--vocab", "64",
            "--arch", "classic",
            "--d", "16", "--layers", "4", "--factor", "4", "--squeeze", "1", "3",
            "--kernel", "5", "--inter", "3", "--ff-mult", "2.0",
            "--batch-frames", "500", "--loader-threads", "2", "--ordered-batches",
            "--muon", "--lr", "0.002", "--warmup", "20", "--dropout", "0.05",
            "--ema", "0.99",
            "--kd", "1.0", "--kd-format", "u8", "--kd-layers", "8", "16", "--kd-taps", "1", "2",
            "--ipa-weight", "0.15",
            "--augment", "--augment-strength", "0.4", "--tempo-prob", "0.4", "--band-limit", "0.2",
            "--edges", "0.3", "--time-masks", "2", "--freq-masks", "1",
            "--steps", str(steps), "--minutes", "60", "--eval-every", "500",
            "--seed", "42", "--device", "cpu",
        ]

    def test_exact_resume_400_vs_173_plus_227_with_prefetch(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            data, sp_model = _make_synthetic_dataset(tmp)
            out_cont = tmp / "run_400"
            out_split = tmp / "run_173_227"

            # 1. Continuous 400 steps (with prefetch=max(12, 2*2)=12)
            r_cont = subprocess.run(
                self._base_cmd(data, out_cont, sp_model, steps=400),
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_cont.returncode, 0, f"Continuous 400 failed:\n{r_cont.stdout}\n{r_cont.stderr}")

            # 2. Stop at 173 steps
            r_p1 = subprocess.run(
                self._base_cmd(data, out_split, sp_model, steps=400) + ["--stop-at", "173"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_p1.returncode, 0, f"Part 1 (173) failed:\n{r_p1.stdout}\n{r_p1.stderr}")

            # 3. Resume for the remaining 227 steps (174..400)
            r_p2 = subprocess.run(
                self._base_cmd(data, out_split, sp_model, steps=400) + ["--resume", str(out_split / "ckpt.pt")],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_p2.returncode, 0, f"Part 2 (+227) failed:\n{r_p2.stdout}\n{r_p2.stderr}")
            self.assertIn("resumed at step 173 of 400 (skip_batches=173)", r_p2.stdout)

            # Compare final model, EMA, running loss, kd_running, and loss_coverage bit-for-bit / exact tol
            ck_a = torch.load(out_cont / "ckpt.pt", map_location="cpu", weights_only=False)
            ck_b = torch.load(out_split / "ckpt.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ck_a["step"], 400)
            self.assertEqual(ck_b["step"], 400)
            self.assertAlmostEqual(ck_a["running"], ck_b["running"], places=5)
            self.assertAlmostEqual(ck_a["kd_running"], ck_b["kd_running"], places=5)
            self.assertEqual(ck_a["loss_cov"], ck_b["loss_cov"])

            max_model_diff = 0.0
            for k in ck_a["model"]:
                d = (ck_a["model"][k].float() - ck_b["model"][k].float()).abs().max().item()
                max_model_diff = max(max_model_diff, d)
            max_ema_diff = 0.0
            for k in ck_a["ema"]:
                d = (ck_a["ema"][k].float() - ck_b["ema"][k].float()).abs().max().item()
                max_ema_diff = max(max_ema_diff, d)
            self.assertLess(max_model_diff, 1e-5, f"model weights diverged: max_diff={max_model_diff}")
            self.assertLess(max_ema_diff, 1e-5, f"ema weights diverged: max_diff={max_ema_diff}")

            # 4. Guardrails: refuse silent schedule stretch (400 -> 1200 LR jump!) and corpus change on --resume
            r_stretch = subprocess.run(
                self._base_cmd(data, tmp / "bad_stretch", sp_model, steps=1200) + ["--resume", str(out_cont / "ckpt.pt")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_stretch.returncode, 0, "Should refuse stretching --steps on --resume without explicit flag")
            self.assertIn("Refusing to stretch --steps", r_stretch.stderr + r_stretch.stdout)

            r_corpus = subprocess.run(
                self._base_cmd(data, tmp / "bad_corpus", sp_model, train_set="tr2", steps=400)
                + ["--resume", str(out_cont / "ckpt.pt")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_corpus.returncode, 0, "Should refuse changing --train corpus on --resume")
            self.assertIn("Cannot --resume across a different --train corpus mix", r_corpus.stderr + r_corpus.stdout)

            # 5. Clean warm-start on new corpus via --init-from MUST succeed
            r_warm = subprocess.run(
                self._base_cmd(data, tmp / "warm_ok", sp_model, train_set="tr2", steps=10)
                + ["--init-from", str(out_cont / "last.pt")],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_warm.returncode, 0, f"Warm-start via --init-from failed:\n{r_warm.stdout}\n{r_warm.stderr}")

    def test_separate_masks_for_unlabeled_kd_only_and_mixed_batches(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Case A: Mixed labeled + unlabeled KD-only batch
            data_mix, sp_mix = _make_synthetic_dataset(tmp / "mix", include_unlabeled=True)
            out_mix = tmp / "out_mix"
            r_mix = subprocess.run(
                self._base_cmd(data_mix, out_mix, sp_mix, steps=15),
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_mix.returncode, 0, f"Mixed labeled+unlabeled failed:\n{r_mix.stdout}\n{r_mix.stderr}")
            res_mix = json.loads((out_mix / "results.json").read_text(encoding="utf-8"))
            cov = res_mix["loss_coverage"]
            self.assertGreater(cov["clips_unlabeled"], 0)
            self.assertGreater(cov["clips_labeled"], 0)
            self.assertEqual(cov["clips_total"], cov["clips_labeled"] + cov["clips_unlabeled"])
            self.assertLessEqual(cov["ctc_kept"], cov["clips_labeled"])
            self.assertLessEqual(cov["inter_kept"], cov["clips_labeled"])
            self.assertLessEqual(cov["ipa_kept"], cov["clips_labeled"])
            self.assertEqual(cov["kd_clips_valid"], cov["clips_total"])
            self.assertEqual(res_mix["nonfinite_skipped"], 0)

            # Case B: 100% unlabeled KD-only batch (0 text, 0 IPA, 100% KD)
            data_u, sp_u = _make_synthetic_dataset(tmp / "unlab", all_unlabeled=True)
            out_u = tmp / "out_unlab"
            r_u = subprocess.run(
                self._base_cmd(data_u, out_u, sp_u, steps=10),
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_u.returncode, 0, f"100% unlabeled KD-only failed:\n{r_u.stdout}\n{r_u.stderr}")
            res_u = json.loads((out_u / "results.json").read_text(encoding="utf-8"))
            cov_u = res_u["loss_coverage"]
            self.assertEqual(cov_u["clips_labeled"], 0)
            self.assertEqual(cov_u["ctc_kept"], 0)
            self.assertEqual(cov_u["inter_kept"], 0)
            self.assertEqual(cov_u["ipa_kept"], 0)
            self.assertEqual(cov_u["kd_clips_valid"], cov_u["clips_total"])
            self.assertEqual(res_u["nonfinite_skipped"], 0)


if __name__ == "__main__":
    unittest.main()
