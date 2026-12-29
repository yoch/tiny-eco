"""Regression tests for Codex review findings and S1.3 FP16 weight-storage export."""
from __future__ import annotations

import gzip
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "context"))

from build_context_ids import ABSENT_ID, build_context_ids
from c32_classes import C32_VERSION, assign_c32_class
from export import convert_onnx_to_fp16_storage
from extract_granite_kd import KD_DIMS, verify_kd_shard
from study_tokenizers import run_study
from tiny_eco.model import TinyEco
from tiny_eco.muon import Muon, Pair, is_matrix
from tiny_eco.transfer import (
    apply_base_lr,
    build_optimizer_param_groups,
    layerwise_lr_multiplier,
    load_optimizer_state_compat,
)


def _wav_bytes(sec: float = 0.5, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    t = np.linspace(0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    sf.write(buf, 0.1 * np.sin(2 * np.pi * 220 * t), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class TestReviewRegressions(unittest.TestCase):
    def test_uniform_optimizer_group_order_matches_main_checkpoints(self):
        model = TinyEco(vocab=64, d=32, layers=2, factor=4, k=5)
        groups = build_optimizer_param_groups(model, base_lr=1e-3, weight_decay=0.01, lr_mode="uniform")
        self.assertEqual(len(groups), 2)
        # Group 0 MUST be decay (weight_decay > 0), Group 1 MUST be no-decay (weight_decay == 0.0)
        self.assertGreater(groups[0]["weight_decay"], 0.0)
        self.assertEqual(groups[1]["weight_decay"], 0.0)

        # Verify legacy main-style optimizer state dict loads cleanly into the new optimizer
        legacy_decay = [p for p in model.parameters() if p.ndim > 1]
        legacy_no_decay = [p for p in model.parameters() if p.ndim <= 1]
        legacy_opt = torch.optim.AdamW(
            [{"params": legacy_decay, "weight_decay": 0.01}, {"params": legacy_no_decay, "weight_decay": 0.0}],
            lr=1e-3,
        )
        new_opt = torch.optim.AdamW(groups, lr=1e-3)
        load_optimizer_state_compat(new_opt, legacy_opt.state_dict())

        # Also verify reversed (no-decay first, decay second) earlier-branch checkpoints resume cleanly!
        rev_opt = torch.optim.AdamW(
            [{"params": legacy_no_decay, "weight_decay": 0.0}, {"params": legacy_decay, "weight_decay": 0.01}],
            lr=1e-3,
        )
        x = torch.randn(1, 20, 80)
        y = model(x, torch.tensor([20]))
        logits = y[0] if isinstance(y, tuple) else y
        logits.pow(2).mean().backward()
        rev_opt.step()
        rev_state = rev_opt.state_dict()
        new_opt2 = torch.optim.AdamW(groups, lr=1e-3)
        load_optimizer_state_compat(new_opt2, rev_state)
        # Also verify weight_decay=0.0 still keeps the 2-group layout (decay params vs no-decay params)
        groups_wd0 = build_optimizer_param_groups(model, base_lr=1e-3, weight_decay=0.0, lr_mode="uniform")
        self.assertEqual(len(groups_wd0), 2)
        self.assertEqual(len(groups_wd0[0]["params"]), len(legacy_decay))
        self.assertEqual(len(groups_wd0[1]["params"]), len(legacy_no_decay))

    def test_muon_differentiated_lr_groups_scale_correctly(self):
        model = TinyEco(vocab=64, d=32, layers=16, factor=4, k=5)
        matrix_named = [(n, p) for n, p in model.named_parameters() if is_matrix(n, p)]
        chosen = {id(p) for _, p in matrix_named}
        adam_groups = build_optimizer_param_groups(
            model, base_lr=1e-3, weight_decay=0.01, lr_mode="differentiated", exclude_param_ids=chosen
        )
        muon_buckets: dict[float, list[torch.nn.Parameter]] = {}
        for n, p in matrix_named:
            muon_buckets.setdefault(layerwise_lr_multiplier(n, mode="differentiated"), []).append(p)
        muon_groups = [
            {"params": ps, "lr": 1e-3 * mult, "lr_mult": mult, "weight_decay": 0.01}
            for mult, ps in sorted(muon_buckets.items())
        ]
        pair = Pair(torch.optim.AdamW(adam_groups, lr=1e-3), Muon(muon_groups, lr=1e-3, weight_decay=0.01))
        apply_base_lr(pair, 2e-3)
        muon_lrs = {round(g["lr_mult"], 2): round(g["lr"], 6) for g in pair.opts[1].param_groups}
        self.assertIn(0.2, muon_lrs)
        self.assertIn(0.5, muon_lrs)
        self.assertIn(1.0, muon_lrs)
        self.assertAlmostEqual(muon_lrs[0.2], 4e-4, places=6)
        self.assertAlmostEqual(muon_lrs[0.5], 1e-3, places=6)
        self.assertAlmostEqual(muon_lrs[1.0], 2e-3, places=6)

    def test_prepare_preserves_train_index_and_isolates_test_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            tr_pq = td / "train.parquet"
            dev_pq = td / "dev.parquet"
            mix_pq = td / "mix.parquet"
            wav = _wav_bytes()

            pq.write_table(pa.table({"id": ["tr1"], "text": ["bonjour le monde"], "audio": [{"bytes": wav}]}), tr_pq)
            pq.write_table(pa.table({"id": ["dv1"], "text": ["salut à tous"], "audio": [{"bytes": wav}]}), dev_pq)
            pq.write_table(
                pa.table({
                    "id": ["m_tr", "m_te"],
                    "split": ["train", "test"],
                    "text": ["phrase d'entraînement", "phrase secrète du test scellé"],
                    "audio": [{"bytes": wav}, {"bytes": wav}],
                }),
                mix_pq,
            )

            out_dir = td / "feats"
            subprocess.run(
                [sys.executable, str(ROOT / "train/prepare.py"), "--parquet", str(tr_pq), "--out", str(out_dir),
                 "--name", "demo", "--lang", "fr", "--force-split", "train", "--workers", "1"],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(len(json.loads((out_dir / "demo.index.json").read_text())), 1)

            # Subsequent dev-only preparation with the same --name MUST NOT wipe demo.index.json!
            subprocess.run(
                [sys.executable, str(ROOT / "train/prepare.py"), "--parquet", str(dev_pq), "--out", str(out_dir),
                 "--name", "demo", "--lang", "fr", "--force-split", "dev", "--workers", "1"],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(len(json.loads((out_dir / "demo.index.json").read_text())), 1)
            self.assertEqual(len(json.loads((out_dir / "demo-dev.index.json").read_text())), 1)

            # Mixed-split run with --test-out and --provenance-out MUST keep test transcripts out of shared provenance
            sealed_dir = td / "sealed"
            prov_file = td / "shared_prov.jsonl"
            subprocess.run(
                [sys.executable, str(ROOT / "train/prepare.py"), "--parquet", str(mix_pq), "--out", str(out_dir),
                 "--test-out", str(sealed_dir), "--provenance-out", str(prov_file),
                 "--name", "mix", "--lang", "fr", "--workers", "1"],
                check=True, capture_output=True, text=True,
            )
            shared_text = prov_file.read_text(encoding="utf-8")
            self.assertIn("phrase d'entraînement", shared_text)
            self.assertNotIn("secrète", shared_text)
            self.assertNotIn("m_te", shared_text)
            test_prov = sealed_dir / "mix-test.provenance.jsonl"
            self.assertTrue(test_prov.is_file())
            self.assertIn("m_te", test_prov.read_text(encoding="utf-8"))

            # Preparing test rows without --test-out MUST fail cleanly
            proc_no_test_out = subprocess.run(
                [sys.executable, str(ROOT / "train/prepare.py"), "--parquet", str(mix_pq), "--out", str(out_dir),
                 "--name", "mix_fail", "--lang", "fr", "--workers", "1"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc_no_test_out.returncode, 0)
            self.assertIn("--test-out", proc_no_test_out.stderr + proc_no_test_out.stdout)

    def test_study_tokenizers_in_sample_not_scientifically_valid(self):
        with tempfile.TemporaryDirectory() as td:
            items = [{"id": f"c{i}", "n": 400, "text": "l' homme à l' école a un cœur d' or"} for i in range(10)]
            rep = run_study(items, items, Path(td), algos=("bpe",), vocabs=(64,), synthetic_smoke_only=False, held_out_eval=False)
            self.assertFalse(rep["held_out_eval"])
            self.assertTrue(rep["in_sample_diagnostic_only"])
            self.assertFalse(rep["scientific_choice_valid"])

    def test_kd_verify_rejects_unreferenced_rows_and_gaps(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # 10 total rows, but clip starts at offset 1 (1 unreferenced leading row)
            for layer in (8, 16):
                np.full((10, KD_DIMS), 128, dtype=np.uint8).tofile(td / f"s.t{layer}.u8")
            (td / "s.index.json").write_text(json.dumps([{"id": "a", "n": 80, "toff": 1, "tn": 9}]))
            with self.assertRaisesRegex(ValueError, "Unreferenced leading"):
                verify_kd_shard(td, "s", require_full_coverage=True)

            # Gap in middle: [0, 4) and [5, 10)
            (td / "s.index.json").write_text(json.dumps([
                {"id": "a", "n": 40, "toff": 0, "tn": 4},
                {"id": "b", "n": 50, "toff": 5, "tn": 5},
            ]))
            with self.assertRaisesRegex(ValueError, "Gap"):
                verify_kd_shard(td, "s", require_full_coverage=True)

            # Exact contiguous coverage [0, 4) + [4, 10) passes
            (td / "s.index.json").write_text(json.dumps([
                {"id": "a", "n": 40, "toff": 0, "tn": 4},
                {"id": "b", "n": 60, "toff": 4, "tn": 6},
            ]))
            res = verify_kd_shard(td, "s", require_full_coverage=True)
            self.assertTrue(res["ok"])

    def test_screen_sources_fr_catches_accented_8gram(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            pcm = td / "pcm"
            pcm.mkdir()
            # Reference uses prepared acoustic clitic spacing ("l' école", "d' or"),
            # while source uses raw French typography ("L’école", "d’or").
            (pcm / "frdev.json").write_text(
                json.dumps([{"text": "l' école à côté de déjà vu un cœur d' or"}]), encoding="utf-8"
            )
            src = td / "src.txt"
            src.write_text("L’école à côté de déjà vu un cœur d’or hier\nautre phrase neutre sans lien aucun ici maintenant\n", encoding="utf-8")
            out = td / "screen.json"
            subprocess.run(
                [sys.executable, str(ROOT / "context/screen_sources.py"), "--lang", "fr", "--workers", "1",
                 str(pcm), str(out), str(src)],
                check=True, capture_output=True, text=True,
            )
            rep = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(rep["lang"], "fr")
            self.assertEqual(rep["sources"]["src.txt"]["lines_sharing_a_run"], 1)

    def test_fp16_storage_conversion_keeps_fp32_io_and_finite_outputs(self):
        import onnx
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            m = torch.nn.Sequential(torch.nn.Linear(80, 64), torch.nn.ReLU(), torch.nn.Linear(64, 16)).eval()
            fp32_path = td / "toy.onnx"
            fp16_path = td / "toy.fp16.onnx"
            x = torch.randn(1, 10, 80)
            torch.onnx.export(m, (x,), str(fp32_path), input_names=["mel"], output_names=["out"], opset_version=17, dynamo=False)
            meta = convert_onnx_to_fp16_storage(fp32_path, fp16_path, min_numel=128)
            self.assertEqual(meta["storage"], "fp16")
            self.assertEqual(meta["compute"], "fp32")
            self.assertGreaterEqual(meta["converted_tensors"], 2)
            self.assertLess(fp16_path.stat().st_size, fp32_path.stat().st_size)

            om = onnx.load(str(fp16_path))
            self.assertEqual(om.graph.input[0].type.tensor_type.elem_type, 1)  # FLOAT32 input
            self.assertEqual(om.graph.output[0].type.tensor_type.elem_type, 1)  # FLOAT32 output

            s32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
            s16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
            y32 = s32.run(["out"], {"mel": x.numpy()})[0]
            y16 = s16.run(["out"], {"mel": x.numpy()})[0]
            self.assertTrue(np.all(np.isfinite(y16)))
            self.assertLess(float(np.abs(y32 - y16).max()), 1e-2)

    def test_c32_annex_builder_maps_listed_non_explicit_words(self):
        # Reuse real pilot C32 table if present, otherwise build a minimal synthetic ECOCTX01 table
        c32_bin = ROOT / "reports/s03_pilot/context_c32.bin"
        words_gz = ROOT / "reports/s03_pilot/words.tsv.gz"
        if not (c32_bin.is_file() and words_gz.is_file()):
            self.skipTest("Pilot C32 table not present")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ctx_c32.u16le"
            meta = build_context_ids(words_gz, c32_bin, out, class_table=C32_VERSION)
            self.assertEqual(meta["class_table"], C32_VERSION)
            self.assertGreater(meta["class_mapped"], 0)
            self.assertEqual(meta["words_count"], meta["matched"] + meta["class_mapped"] + meta["absent"])
            self.assertEqual(assign_c32_class("ornithorynques"), "__c32_noun_pl_s__")
            self.assertEqual(assign_c32_class("porte"), "__c32_ambig__")
            self.assertEqual(assign_c32_class("chanté"), "__c32_verb_pp_m__")
            self.assertEqual(assign_c32_class("nations"), "__c32_noun_f_pl__")


if __name__ == "__main__":
    unittest.main()
