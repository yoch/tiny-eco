"""Tests for S1 CPU-verifiable foundations: Head V=384, acoustic transfer, Granite PCA/KD contract, and eval_sealed."""
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from extract_granite_kd import (  # noqa: E402
    KD_DIMS,
    dequantize_layer,
    fit_layer_pca,
    quantize_layer,
    save_pca,
    verify_kd_shard,
    write_kd_shard,
)
from tiny_eco.head import Head  # noqa: E402
from tiny_eco.model import TinyEco  # noqa: E402
from tiny_eco.transfer import (  # noqa: E402
    apply_base_lr,
    build_optimizer_param_groups,
    transfer_acoustic_weights,
)


class TestHeadAndArchitecture(unittest.TestCase):
    def test_r0_reference_parameter_budget_and_head_384(self):
        # Reference R0: 16 blocks, d=160, factor=4, kernel=15, squeeze=(4,12), inter=12, BPE-256
        m256 = TinyEco(vocab=256, d=160, layers=16, factor=4, k=15, squeeze=(4, 12), inter=12, selfcond=False)
        params_256 = sum(p.numel() for p in m256.parameters())
        self.assertLessEqual(params_256, 11_000_000)
        self.assertGreater(params_256, 9_000_000)
        self.assertIsNone(m256.cond)

        # Head supports V=384 dynamically without V=256 hardcoding
        m384 = TinyEco(vocab=384, d=160, layers=16, factor=4, k=15, squeeze=(4, 12), inter=12, selfcond=False)
        head384 = Head((m384.head.weight.detach(), m384.head.bias.detach()), k=2, p=128, j=192, groups=32)
        self.assertEqual(head384.v, 384)
        self.assertEqual(head384.d, 160)
        self.assertEqual(head384.out.weight.shape, (384, 192))
        self.assertEqual(head384.emb.weight.shape, (384, 128))


class TestAcousticTransferS11(unittest.TestCase):
    def test_transfer_256_to_384_and_256_to_256_resets_head(self):
        torch.manual_seed(0)
        src = TinyEco(vocab=256, d=64, layers=4, factor=4, k=5, squeeze=(1, 3), inter=3, selfcond=False)
        src_state = {k: v.clone() for k, v in src.state_dict().items()}

        # Transfer EN (V=256) -> FR (V=384)
        dst384 = TinyEco(vocab=384, d=64, layers=4, factor=4, k=5, squeeze=(1, 3), inter=3, selfcond=False)
        rep384 = transfer_acoustic_weights(dst384, src_state, source_label="en-mock")
        self.assertGreater(rep384["transferred_ratio"], 0.9)
        self.assertEqual(rep384["unexpected_missing"], [])
        self.assertEqual(rep384["shape_mismatches"], [])
        self.assertIn("head.weight", rep384["reset_keys"])
        self.assertIn("head.bias", rep384["reset_keys"])
        self.assertTrue(torch.equal(dst384.blocks[0].att.qkv.weight, src.blocks[0].att.qkv.weight))
        self.assertIsNone(dst384.cond)

        # Transfer EN (V=256) -> FR (V=256): head MUST still be reset!
        dst256 = TinyEco(vocab=256, d=64, layers=4, factor=4, k=5, squeeze=(1, 3), inter=3, selfcond=False)
        rep256 = transfer_acoustic_weights(dst256, src_state, source_label="en-mock")
        self.assertFalse(torch.equal(dst256.head.weight, src.head.weight))
        self.assertTrue(torch.equal(dst256.sub.out.weight, src.sub.out.weight))

        # Selfcond explicitly enabled: cond weight & bias are zero -> initial forward output matches non-selfcond!
        dst_sc = TinyEco(vocab=384, d=64, layers=4, factor=4, k=5, squeeze=(1, 3), inter=3, selfcond=True)
        transfer_acoustic_weights(dst_sc, src_state, source_label="en-mock")
        self.assertEqual(int(torch.count_nonzero(dst_sc.cond.weight)), 0)
        self.assertEqual(int(torch.count_nonzero(dst_sc.cond.bias)), 0)
        # Copy head weights to compare forward output identically
        with torch.no_grad():
            dst_sc.head.weight.copy_(dst384.head.weight)
            dst_sc.head.bias.copy_(dst384.head.bias)
        dst384.eval()
        dst_sc.eval()
        mel = torch.randn(1, 32, 80)
        with torch.no_grad():
            self.assertTrue(torch.allclose(dst384(mel), dst_sc(mel), atol=1e-6))

        # Shape mismatch must fail loudly!
        wrong_d = TinyEco(vocab=256, d=96, layers=4, factor=4, k=5, squeeze=(1, 3), inter=3, selfcond=False)
        with self.assertRaises(ValueError):
            transfer_acoustic_weights(wrong_d, src_state)

    def test_differentiated_lr_preserves_ratios_across_schedule(self):
        model = TinyEco(vocab=256, d=64, layers=16, factor=4, k=5, squeeze=(4, 12), inter=12, selfcond=False)
        groups = build_optimizer_param_groups(model, base_lr=1e-3, weight_decay=1e-2, lr_mode="differentiated")
        opt = torch.optim.AdamW(groups)
        mults = sorted({g["lr_mult"] for g in opt.param_groups})
        self.assertEqual(mults, [0.1, 0.2, 0.5, 1.0, 3.0])
        apply_base_lr(opt, 5e-4)
        for g in opt.param_groups:
            self.assertAlmostEqual(g["lr"], 5e-4 * g["lr_mult"], places=12)


class TestGraniteKdContractS12(unittest.TestCase):
    def test_pca_quantization_disk_contract_and_kd_loss(self):
        rng = np.random.default_rng(12345)
        # Simulated unpadded Granite hidden states (dim 320 -> 256 PCA)
        h8_train = rng.standard_normal((1200, 320)).astype(np.float32) * 1.5 + 0.3
        h16_train = rng.standard_normal((1200, 320)).astype(np.float32) * 0.8 - 0.2

        mean8, comp8, scale8 = fit_layer_pca(h8_train)
        mean16, comp16, scale16 = fit_layer_pca(h16_train)
        self.assertEqual(comp8.shape, (KD_DIMS, 320))
        self.assertTrue((scale8 > 0).all())
        self.assertTrue((scale16 > 0).all())

        # Exact zero dequantisation of 128
        self.assertEqual(float(dequantize_layer(np.array([128], dtype=np.uint8))[0]), 0.0)

        # Saturation < 0.5% on Gaussian data
        q8, st8 = quantize_layer(h8_train[:200], mean8, comp8, scale8)
        self.assertEqual(q8.dtype, np.uint8)
        self.assertLess(st8["saturation_rate"], 0.005)
        self.assertFalse(st8["exceeds_threshold"])

        # Extreme outliers must trigger saturation warning / failure
        extreme = np.full((10, 320), 1e4, dtype=np.float32)
        _, st_bad = quantize_layer(extreme, mean8, comp8, scale8)
        self.assertTrue(st_bad["exceeds_threshold"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            pca_path = save_pca(
                tmp_path / "teacher_pca.npz",
                {8: (mean8, comp8, scale8), 16: (mean16, comp16, scale16)},
                metadata={"schema": "fr-kd-pca-v1", "seed": 12345},
            )
            # 3 clips with even/odd/short mel lengths; include trailing teacher frame over floor(n/8) to test masking
            index_items = [
                {"id": "c0", "speed": 1.0, "off": 0, "n": 80, "text": "ami"},     # floor(80/8)=10
                {"id": "c1", "speed": 1.0, "off": 80, "n": 85, "text": "cœur"},   # floor(85/8)=10
                {"id": "c2", "speed": 1.0, "off": 165, "n": 41, "text": "été"},   # floor(41/8)=5
            ]
            hidden = {
                8: [h8_train[:12], h8_train[12:23], h8_train[23:29]],   # deliberately longer than floor(n/8) -> truncated
                16: [h16_train[:12], h16_train[12:23], h16_train[23:29]],
            }
            rep = write_kd_shard(tmp_path, "frpilot", index_items, hidden, pca_path)
            self.assertEqual(rep["total_teacher_rows"], 10 + 10 + 5)

            vrep = verify_kd_shard(tmp_path, "frpilot", require_full_coverage=True)
            self.assertTrue(vrep["ok"])
            self.assertEqual(vrep["covered_clips"], 3)
            self.assertEqual(vrep["total_rows"], 25)
            self.assertTrue(vrep["saturation"]["8"]["within_threshold"])
            self.assertTrue(vrep["saturation"]["16"]["within_threshold"])

            # Verify KD loss (MAE + 1 - cos weighted by scale / RMS(scale)) produces finite non-zero grads
            pca = np.load(pca_path)
            sc8 = torch.from_numpy(pca["scale8"]).float()
            w8 = sc8 / sc8.pow(2).mean().sqrt()
            t8_raw = np.memmap(tmp_path / "frpilot.t8.u8", dtype=np.uint8, mode="r").reshape(-1, KD_DIMS)
            want = torch.from_numpy(dequantize_layer(t8_raw[:10])) * w8
            proj = torch.nn.Linear(160, KD_DIMS)
            student = torch.randn(10, 160, requires_grad=True)
            got = proj(student)
            loss = ((got - want).abs().mean(-1) + 1.0 - F.cosine_similarity(got, want, dim=-1)).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(proj.weight.grad.abs().max()), 0.0)

            # Removing a layer file MUST fail verification loudly
            (tmp_path / "frpilot.t16.u8").unlink()
            with self.assertRaises(FileNotFoundError):
                verify_kd_shard(tmp_path, "frpilot")


class TestAutonomousExportAndSealedEval(unittest.TestCase):
    def test_autonomous_fr_export_core_and_standard_and_sealed_eval(self):
        import gzip
        import subprocess
        from common import save_model
        from study_tokenizers import train_tokenizer

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tok_dir = tmp_path / "tok"
            texts = [
                "l' homme a un cœur",
                "été à noël déjà français",
                "qu' est ce qu' il a dit",
                "aujourd'hui les ornithorynques nagent",
                "je n' ai qu' un œuf",
            ] * 10
            sp_path, _ = train_tokenizer(texts, tok_dir, algo="bpe", vocab_size=64)
            import sentencepiece as spm

            sp = spm.SentencePieceProcessor(model_file=str(sp_path))
            vocab = sp.get_piece_size()

            arch = dict(
                vocab=vocab,
                d=32,
                layers=2,
                factor=4,
                kernel=5,
                squeeze=[0, 2],
                inter=[],
                streaming=False,
                share=None,
                ff_mult=2.0,
                selfcond=False,
                full_rate_middle=False,
            )
            enc = TinyEco(vocab, d=32, layers=2, factor=4, k=5, squeeze=(0, 2), inter=[], ff_mult=2.0)
            head = Head((enc.head.weight.detach(), enc.head.bias.detach()), k=2, p=32, j=32, groups=8)
            start = dict(
                architecture=arch,
                mean=torch.zeros(80),
                std=torch.ones(80),
                pieces=sp_path,
            )
            model_dir = tmp_path / "fr_model"
            save_model(model_dir, start, enc, head)

            # Autonomous FR Core export (no English --reader-from!)
            proc_exp = subprocess.run(
                [sys.executable, str(ROOT / "train" / "export.py"), str(model_dir), "--profile", "core", "--lang", "fr"],
                capture_output=True,
                text=True,
                check=True,
            )
            exp_out = json.loads(proc_exp.stdout.strip().splitlines()[-1])
            self.assertEqual(exp_out["profile"], "core")
            self.assertEqual(exp_out["vocab"], vocab)
            self.assertLessEqual(exp_out["graph_differs_from_pytorch_by"], 0.002)
            card = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
            self.assertEqual(card["lang"], "fr")
            self.assertEqual(card["tokenizer"], sp_path.name)
            self.assertIn("fp32", card["sha256"])

            # Sealed eval on isolated test directory + refuse overwrite on same round ID
            sealed_dir = tmp_path / "sealed_feats"
            sealed_dir.mkdir()
            mel = np.zeros((40, 80), dtype=np.float16)
            (sealed_dir / "fr-test.mel.f16").write_bytes(mel.tobytes())
            (sealed_dir / "fr-test.index.json").write_text(
                json.dumps([{"id": "s0", "speed": 1.0, "off": 0, "n": 40, "text": "l' homme"}]),
                encoding="utf-8",
            )
            # Refuses silent greedy-ctc on a checkpoint containing a trained head
            proc_ambig = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train" / "eval_sealed.py"),
                    "--round-id", "R0-smoke-ambig",
                    "--model", str(model_dir),
                    "--data", str(sealed_dir),
                    "--test", "fr-test",
                    "--out", str(tmp_path / "ambig.json"),
                    "--lang", "fr",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_ambig.returncode, 0)
            self.assertIn("head-greedy", proc_ambig.stderr + proc_ambig.stdout)

            # Drop an alphabetically earlier decoy .model file: eval_sealed must still use start["pieces"]
            (model_dir / "aaa_decoy.model").write_bytes(b"not-a-valid-spm")

            report_path = tmp_path / "sealed_round1.json"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train" / "eval_sealed.py"),
                    "--round-id", "R0-smoke-1",
                    "--model", str(model_dir),
                    "--data", str(sealed_dir),
                    "--test", "fr-test",
                    "--out", str(report_path),
                    "--decoder", "head-greedy",
                    "--lang", "fr",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(rep["sealed"])
            self.assertEqual(rep["round_id"], "R0-smoke-1")
            self.assertEqual(rep["decoder"], "head-greedy")
            self.assertTrue(rep["evaluated_components"]["head"])
            self.assertIn("weights", rep["hashes"])
            self.assertIn("tokenizer", rep["hashes"])
            self.assertIn("scorer", rep["hashes"])

            # Second run targeting same output file MUST refuse overwrite
            proc_dup = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train" / "eval_sealed.py"),
                    "--round-id", "R0-smoke-1",
                    "--model", str(model_dir),
                    "--data", str(sealed_dir),
                    "--test", "fr-test",
                    "--out", str(report_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_dup.returncode, 0)

            # train_encoder.py must refuse --test and refuse mutually exclusive start flags
            proc_bad_test = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train" / "train_encoder.py"),
                    "--data", str(sealed_dir),
                    "--out", str(tmp_path / "r1"),
                    "--minutes", "1",
                    "--test", "fr-test",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_bad_test.returncode, 0)
            self.assertIn("eval_sealed.py", proc_bad_test.stderr + proc_bad_test.stdout)

            proc_bad_excl = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train" / "train_encoder.py"),
                    "--data", str(sealed_dir),
                    "--out", str(tmp_path / "r2"),
                    "--minutes", "1",
                    "--init-from", str(model_dir),
                    "--transfer-from", str(model_dir),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_bad_excl.returncode, 0)
            self.assertIn("mutually exclusive", proc_bad_excl.stderr + proc_bad_excl.stdout)


if __name__ == "__main__":
    unittest.main()
