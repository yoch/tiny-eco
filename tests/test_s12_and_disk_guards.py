"""Unit tests for OnlinePCA parity, compact uint8 mel preparation, corrupt-chapter filter, and disk guards."""
from __future__ import annotations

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
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from extract_granite_kd import OnlinePCA, check_free_disk_gb, fit_layer_pca
from train_encoder import Split


def _wav_bytes(sec: float = 0.5, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    t = np.linspace(0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    sf.write(buf, 0.1 * np.sin(2 * np.pi * 220 * t), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class TestS12AndDiskGuards(unittest.TestCase):
    def test_online_pca_matches_batch_fit_layer_pca(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((1200, 64)).astype(np.float32) * np.linspace(0.5, 3.0, 64, dtype=np.float32) + 1.5
        m_batch, c_batch, s_batch = fit_layer_pca(x, dims=16)

        acc = OnlinePCA(hidden_dim=64)
        for start in range(0, len(x), 137):
            acc.update(x[start : start + 137])
        m_on, c_on, s_on, evr = acc.finalize(dims=16)

        np.testing.assert_allclose(m_on, m_batch, atol=1e-5)
        np.testing.assert_allclose(s_on, s_batch, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(np.abs(c_on), np.abs(c_batch), atol=1e-4)
        self.assertGreater(evr, 0.2)
        self.assertLessEqual(evr, 1.0)

    def test_disk_safety_guard_aborts_when_threshold_unmet(self):
        with self.assertRaises(SystemExit) as ctx:
            check_free_disk_gb(ROOT, min_free_gb=999_999.0)
        self.assertIn("Disk safety guard", str(ctx.exception))

    def test_prepare_compact_u8_and_corrupt_chapter_filter(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            wav = _wav_bytes(0.4)
            # 6 rows in corrupt chapter (0% accented) + 6 rows in clean chapter (5 accented + 1 naturally accent-free!)
            rows_id = [f"bad_{i}" for i in range(6)] + [f"ok_{i}" for i in range(6)]
            rows_ch = ["9061"] * 6 + ["1001"] * 6
            rows_spk = ["7423"] * 6 + ["100"] * 6
            rows_txt = [
                "le chariot fut cribl en maint endroit",
                "peu de toitures eussent rsist la chute",
                "les glaons tombaient sur la c te",
                "il ne fallait pas abandonner lg rement",
                "l'ide tait bonne mais difficile",
                "ce volcan allait dvorer les arbres",
                # Clean chapter: 5 accented + 1 valid accent-free sentence
                "l'homme a un cœur d'or et écoute",
                "été à noël dans la forêt",
                "qu'est-ce qu'il a déjà dit",
                "elle parlait jusqu'à l'école",
                "un éléphant près du château",
                "bonjour un chat noir dans la cour",  # clean sentence with zero accents in a clean chapter -> MUST BE KEPT!
            ]
            pq_path = td / "mls_sample.parquet"
            pq.write_table(
                pa.table({
                    "id": rows_id,
                    "speaker_id": rows_spk,
                    "chapter_id": rows_ch,
                    "text": rows_txt,
                    "audio": [{"bytes": wav}] * len(rows_id),
                }),
                pq_path,
            )

            out_dir = td / "feats_u8"
            prov = td / "prov.jsonl"
            subprocess.run(
                [
                    sys.executable, str(ROOT / "train/prepare.py"),
                    "--parquet", str(pq_path),
                    "--out", str(out_dir),
                    "--name", "mls",
                    "--lang", "fr",
                    "--force-split", "train",
                    "--compact",
                    "--filter-corrupt-chapters",
                    "--provenance-out", str(prov),
                    "--min-free-gb", "1.0",
                    "--workers", "1",
                    "--stats",
                ],
                check=True, capture_output=True, text=True,
            )
            self.assertTrue((out_dir / "mls.mel.u8").is_file())
            self.assertFalse((out_dir / "mls.mel.f16").exists())

            rep = json.loads((out_dir / "mls.prepare_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["accepted"], 6)
            self.assertEqual(rep["rejected"], 6)
            self.assertEqual(rep["by_reason"].get("chapter_diacritic_corruption"), 6)
            self.assertEqual(rep["rejected_without_reason"], 0)

            # Verify Split loads compact .mel.u8 seamlessly and kept the clean accent-free sentence
            sp = Split(out_dir, "mls")
            self.assertEqual(len(sp.index), 6)
            self.assertTrue(any("chat noir" in it["text"] for it in sp.index))
            x, n = sp.batch(sp.index[:2])
            self.assertEqual(x.shape[-1], 80)
            self.assertTrue(np.isfinite(x.numpy()).all())

            # Re-running with conflicting non-compact format (.mel.f16 when .mel.u8 exists) MUST fail cleanly
            proc_conflict = subprocess.run(
                [
                    sys.executable, str(ROOT / "train/prepare.py"),
                    "--parquet", str(pq_path),
                    "--out", str(out_dir),
                    "--name", "mls",
                    "--lang", "fr",
                    "--force-split", "train",
                    "--workers", "1",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc_conflict.returncode, 0)
            self.assertIn("Ambiguous mel format", proc_conflict.stderr + proc_conflict.stdout)

    def test_nfd_french_chapter_is_not_falsely_flagged_corrupt(self):
        import unicodedata
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            wav = _wav_bytes(0.4)
            # NFD decomposed accents ("e\u0301te\u0301") across 6 rows in one chapter -> MUST be accepted!
            nfd_rows = [unicodedata.normalize("NFD", f"été à noël numéro {w}") for w in ("un", "deux", "trois", "quatre", "cinq", "six")]
            pq_path = td / "nfd.parquet"
            pq.write_table(
                pa.table({
                    "id": [f"n{i}" for i in range(6)],
                    "speaker_id": ["s1"] * 6,
                    "chapter_id": ["c1"] * 6,
                    "text": nfd_rows,
                    "audio": [{"bytes": wav}] * 6,
                }),
                pq_path,
            )
            out_dir = td / "out"
            subprocess.run(
                [
                    sys.executable, str(ROOT / "train/prepare.py"),
                    "--parquet", str(pq_path), "--out", str(out_dir), "--name", "nfd",
                    "--lang", "fr", "--force-split", "train", "--compact", "--filter-corrupt-chapters", "--workers", "1",
                ],
                check=True, capture_output=True, text=True,
            )
            rep = json.loads((out_dir / "nfd.prepare_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["accepted"], 6)
            self.assertEqual(rep["rejected"], 0)

    def test_granite_teacher_rejects_unverified_weights_and_runner_refuses_overwrite_and_missing_kd(self):
        from extract_granite_kd import GraniteTeacher
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "model.safetensors").write_bytes(b"fake-nc-weights")
            with self.assertRaisesRegex(ValueError, "does not match pinned Apache-2.0"):
                GraniteTeacher(td, device="cpu")

            # Runner refuses KD arm when teacher_pca.npz is missing
            proc_nokd = subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts/run_paired_e0_e3.py"),
                    "--data", str(td), "--train", "dummy", "--dev", "dummy",
                    "--tokenizer", str(td / "tok.model"), "--out-root", str(td / "out"),
                    "--report", str(td / "rep.json"), "--arms", "E2",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc_nokd.returncode, 0)
            self.assertIn("teacher_pca.npz", proc_nokd.stderr + proc_nokd.stdout)

            # Runner refuses to overwrite existing arm directory without --overwrite
            existing = td / "out" / "E0_s101"
            existing.mkdir(parents=True)
            proc_ow = subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts/run_paired_e0_e3.py"),
                    "--data", str(td), "--train", "dummy", "--dev", "dummy",
                    "--tokenizer", str(td / "tok.model"), "--out-root", str(td / "out"),
                    "--report", str(td / "rep.json"), "--arms", "E0", "--seed", "101",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc_ow.returncode, 0)
            self.assertIn("--overwrite", proc_ow.stderr + proc_ow.stdout)


if __name__ == "__main__":
    unittest.main()
