"""Unit tests for S2 streaming extensions (VibraVox audio-col, Common Voice tar.gz, KD compaction) and S2.2 bootstrap/rare-word analysis."""
import io
import json
import subprocess
import sys
import tarfile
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
sys.path.insert(0, str(ROOT / "scripts"))

from extract_granite_kd import (
    KD_DIMS,
    compact_kd_shard_after_filter,
    verify_kd_shard,
)
from eval_s2_bootstrap import paired_cluster_bootstrap, rare_and_next_word_stats


def _wav_bytes(seconds: float = 0.5, sr: int = 16000, freq: float = 220.0) -> bytes:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    wave = (0.15 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV")
    return buf.getvalue()


class TestS2PipelineAndAblations(unittest.TestCase):
    def test_prepare_custom_audio_col_sentence_id_and_short_clip_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pq_path = root / "vibravox_sample.parquet"
            table = pa.table({
                "speaker_id": ["spk1", "spk1", "spk2"],
                "sentence_id": ["s01", "s02", "s01"],
                "raw_text": ["bonjour le monde", "très court", "l'été arrive aujourd'hui"],
                "audio.headset_microphone": [
                    {"bytes": _wav_bytes(0.6)},
                    {"bytes": _wav_bytes(0.03)},  # < 80ms -> must be rejected cleanly
                    {"bytes": _wav_bytes(0.7)},
                ],
            })
            pq.write_table(table, pq_path)

            out = root / "feats"
            subprocess.run([
                sys.executable, str(ROOT / "train/prepare.py"),
                "--parquet", str(pq_path),
                "--out", str(out),
                "--name", "vv_test",
                "--lang", "fr",
                "--text-col", "raw_text",
                "--audio-col", "audio.headset_microphone",
                "--force-split", "train",
                "--compact",
                "--workers", "1",
            ], check=True)

            idx = json.loads((out / "vv_test.index.json").read_text(encoding="utf-8"))
            self.assertEqual([r["id"] for r in idx], ["spk1_s01", "spk2_s01"])
            rep = json.loads((out / "vv_test.prepare_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["accepted"], 2)
            self.assertEqual(rep["by_reason"].get("audio_too_short_lt_80ms"), 1)

    def test_compact_kd_shard_after_filter_preserves_full_coverage_contract(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            items = [
                {"id": "c0", "speed": 1.0, "off": 0, "n": 40, "text": "un", "toff": 0, "tn": 5},
                {"id": "c1", "speed": 1.0, "off": 40, "n": 32, "text": "deux", "toff": 5, "tn": 4},
                {"id": "c2", "speed": 1.0, "off": 72, "n": 48, "text": "trois", "toff": 9, "tn": 6},
            ]
            (d / "sh.index.json").write_text(json.dumps(items), encoding="utf-8")
            # Fill each clip's KD rows with distinct non-saturated values
            t8 = np.vstack([
                np.full((5, KD_DIMS), 120, dtype=np.uint8),
                np.full((4, KD_DIMS), 130, dtype=np.uint8),
                np.full((6, KD_DIMS), 140, dtype=np.uint8),
            ])
            t16 = np.vstack([
                np.full((5, KD_DIMS), 121, dtype=np.uint8),
                np.full((4, KD_DIMS), 131, dtype=np.uint8),
                np.full((6, KD_DIMS), 141, dtype=np.uint8),
            ])
            (d / "sh.t8.u8").write_bytes(t8.tobytes())
            (d / "sh.t16.u8").write_bytes(t16.tobytes())

            # Remove middle clip c1 -> verify compact_kd_shard_after_filter re-packs cleanly
            compact_kd_shard_after_filter(d, "sh", [items[0], items[2]])
            ver = verify_kd_shard(d, "sh", require_full_coverage=True)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["clips"], 2)
            self.assertEqual(ver["total_rows"], 11)
            new_t8 = np.frombuffer((d / "sh.t8.u8").read_bytes(), dtype=np.uint8).reshape(11, KD_DIMS)
            self.assertTrue(np.all(new_t8[:5] == 120))
            self.assertTrue(np.all(new_t8[5:] == 140))

    def test_stream_prepare_cv_tar_gz_streaming_isolation_and_no_test_touch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            archive = root / "cv-corpus-26.0-fr.tar.gz"
            with tarfile.open(archive, "w:gz") as tf:
                def add_bytes(rel: str, data: bytes):
                    info = tarfile.TarInfo(name=f"cv-corpus-26.0-fr/fr/{rel}")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))

                add_bytes("dev.tsv", (
                    "client_id\tpath\tsentence\taccents\n"
                    "spk_dev\td1.wav\tle petit chat noir court dans le grand jardin vert\tFrance\n"
                ).encode("utf-8"))
                add_bytes("train.tsv", (
                    "client_id\tpath\tsentence\taccents\n"
                    "spk_dev\tt_spk_leak.wav\tune autre phrase valide ici\tFrance\n"
                    "spk_ok1\tt_8gram_leak.wav\tle petit chat noir court dans le grand jardin vert demain\tQuébec\n"
                    "spk_ok2\tt_good.wav\tl'été est très agréable aujourd'hui à lyon\tSuisse\n"
                ).encode("utf-8"))
                add_bytes("test.tsv", (
                    "client_id\tpath\tsentence\taccents\n"
                    "spk_test\ttest_sealed.wav\tphrase scellée interdite\tFrance\n"
                ).encode("utf-8"))
                for fn in ("d1.wav", "t_spk_leak.wav", "t_8gram_leak.wav", "t_good.wav", "test_sealed.wav"):
                    add_bytes(f"clips/{fn}", _wav_bytes(0.6))

            out = root / "feats"
            subprocess.run([
                sys.executable, str(ROOT / "scripts/stream_prepare_cv.py"),
                "--archive", str(archive),
                "--out", str(out),
                "--train-hours", "1.0",
                "--dev-hours", "1.0",
                "--min-free-gb", "0.0",
                "--max-feats-gb", "5.0",
            ], check=True)

            # Verify sealed test never materialized, speaker leak and 8-gram leak excluded from train
            self.assertFalse(list(out.glob("*test*")))
            dev_idx = json.loads((out / "cv_fr_dev-dev.index.json").read_text(encoding="utf-8"))
            train_idx = json.loads((out / "cv_fr_s00.index.json").read_text(encoding="utf-8"))
            self.assertEqual([r["id"] for r in dev_idx], ["d1"])
            self.assertEqual([r["id"] for r in train_idx], ["t_good"])
            self.assertTrue((out / "stats.json").is_file())

    def test_paired_bootstrap_and_rare_word_analysis(self):
        records = [
            {
                "split": "dev1",
                "id": f"c{i}",
                "speaker_id": f"spk{i % 10}",
                "ref_lexical": "les ornithorynques nagent bien",
                "preds": {
                    "sys_a": "les ornito nagent bien",  # 1 err (rare word)
                    "sys_b": "les ornithorynques nagent bien",  # 0 err
                },
            }
            for i in range(40)
        ]
        bs = paired_cluster_bootstrap(records, "sys_a", "sys_b", n_resamples=500, seed=7)
        self.assertEqual(bs["wer_a_pct"], 25.0)
        self.assertEqual(bs["wer_b_pct"], 0.0)
        self.assertEqual(bs["delta_pp"], -25.0)
        self.assertTrue(bs["significant_95"])
        self.assertEqual(bs["clusters"], 10)

        common = {"les", "nagent", "bien"}  # "ornithorynques" is rare; "nagent" is next-after-rare
        ra = rare_and_next_word_stats(records, "sys_a", common)
        rb = rare_and_next_word_stats(records, "sys_b", common)
        self.assertEqual(ra["rare_word_wer_pct"], 100.0)
        self.assertEqual(ra["next_after_rare_wer_pct"], 0.0)
        self.assertEqual(rb["rare_word_wer_pct"], 0.0)

    def test_int8_dynamic_onnx_conversion_helper(self):
        from export import convert_onnx_to_int8_dynamic
        import onnxruntime as ort
        import torch

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fp32 = d / "tiny.onnx"
            i8 = d / "tiny.int8.onnx"
            lin = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 8)).eval()
            x = torch.randn(1, 5, 16)
            torch.onnx.export(lin, (x,), str(fp32), input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)
            meta = convert_onnx_to_int8_dynamic(fp32, i8)
            self.assertTrue(i8.is_file())
            self.assertEqual(meta["mode"], "dynamic_quint8_matmul")
            sess = ort.InferenceSession(str(i8), providers=["CPUExecutionProvider"])
            out = sess.run(["y"], {"x": x.numpy()})[0]
            self.assertEqual(out.shape, (1, 5, 8))
            self.assertTrue(np.all(np.isfinite(out)))

    def test_cleanup_project_data_dry_run_refuses_git_tracked_and_deletes_untracked(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            untracked_file = d / "temp_big.bin"
            untracked_file.write_bytes(b"x" * 1024)
            inv_path = d / "inv.json"
            inv_path.write_text(json.dumps({
                "entries": [
                    {"id": "ext_tmp", "path": str(untracked_file), "tier": "TEST_DELETE"},
                    {"id": "tracked_readme", "path": "README.md", "tier": "TEST_TRACKED"},
                ]
            }), encoding="utf-8")

            # Dry-run must NOT delete
            res_dry = subprocess.run(
                [sys.executable, str(ROOT / "scripts/cleanup_project_data.py"), "--inventory", str(inv_path)],
                capture_output=True, text=True, check=True,
            )
            self.assertTrue(untracked_file.exists())
            self.assertEqual(json.loads(res_dry.stdout)["mode"], "dry_run_audit")

            # Refuses to delete Git-tracked README.md even with --confirm
            res_refuse = subprocess.run(
                [sys.executable, str(ROOT / "scripts/cleanup_project_data.py"), "--inventory", str(inv_path), "--tier", "TEST_TRACKED", "--confirm"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(res_refuse.returncode, 0)
            self.assertIn("HARD REFUSAL", res_refuse.stderr)
            self.assertTrue((ROOT / "README.md").is_file())

            # P2 preflight guard: if tier mixes untracked + tracked, NEITHER may be deleted
            inv_mixed = d / "inv_mixed.json"
            inv_mixed.write_text(json.dumps({
                "entries": [
                    {"id": "ext_tmp", "path": str(untracked_file), "tier": "MIX"},
                    {"id": "tracked_readme", "path": "README.md", "tier": "MIX"},
                ]
            }), encoding="utf-8")
            res_mix = subprocess.run(
                [sys.executable, str(ROOT / "scripts/cleanup_project_data.py"), "--inventory", str(inv_mixed), "--tier", "MIX", "--confirm"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(res_mix.returncode, 0)
            self.assertTrue(untracked_file.exists(), "Preflight must prevent deleting earlier entry when a later entry is protected")

            # P1 ancestor guard: parent directory containing ROOT must be hard-refused
            inv_anc = d / "inv_anc.json"
            inv_anc.write_text(json.dumps({
                "entries": [{"id": "repo_parent", "path": str(ROOT.parent), "tier": "ANC"}]
            }), encoding="utf-8")
            res_anc = subprocess.run(
                [sys.executable, str(ROOT / "scripts/cleanup_project_data.py"), "--inventory", str(inv_anc), "--tier", "ANC", "--confirm"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(res_anc.returncode, 0)
            self.assertIn("HARD REFUSAL", res_anc.stderr)

    def test_codex4_bootstrap_missing_key_clitic_rare_empty_kd_and_cv_overwrite_guard(self):
        # 1. Missing system key raises KeyError instead of silently scoring empty string
        rec = [{"split": "d", "id": "c0", "ref_lexical": "l'été et l'ornithorynque", "preds": {"sys_a": "l'été et l'ornithorynque"}}]
        with self.assertRaises(KeyError):
            paired_cluster_bootstrap(rec, "sys_a", "typo_sys", n_resamples=50, seed=1)

        # 2. Acoustic clitic lexicon (`l'`, `été`) recognizes `l'été` as common while flagging `l'ornithorynque` as rare
        common_ac = {"l'", "été", "et"}
        r_stats = rare_and_next_word_stats(rec, "sys_a", common_ac)
        self.assertEqual(r_stats["rare_words"], 1)  # only l'ornithorynque, NOT l'été!
        self.assertEqual(r_stats["rare_errors"], 0)

        # 3. Empty retained list in compact_kd_shard_after_filter removes stale KD files cleanly
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "sh.index.json").write_text(json.dumps([{"id": "c0", "off": 0, "n": 40, "text": "x", "toff": 0, "tn": 5}]))
            (d / "sh.t8.u8").write_bytes(np.full((5, KD_DIMS), 128, dtype=np.uint8).tobytes())
            (d / "sh.t16.u8").write_bytes(np.full((5, KD_DIMS), 128, dtype=np.uint8).tobytes())
            comp = compact_kd_shard_after_filter(d, "sh", [])
            self.assertTrue(comp["emptied"])
            self.assertFalse((d / "sh.t8.u8").exists())
            self.assertEqual(json.loads((d / "sh.index.json").read_text()), [])

        # 4. stream_prepare_cv refuses overwriting existing shards unless --overwrite is passed,
        #    and extracts --sealed-test-out directly from .tar.gz without --tsv-dir.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            archive = root / "cv.tar.gz"
            with tarfile.open(archive, "w:gz") as tf:
                def add_b(rel: str, data: bytes):
                    info = tarfile.TarInfo(name=f"cv/fr/{rel}")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
                add_b("dev.tsv", b"client_id\tpath\tsentence\taccents\nsd\td1.wav\tbonjour ici\tFrance\n")
                add_b("train.tsv", b"client_id\tpath\tsentence\taccents\nst\tt1.wav\tle soleil brille\tSuisse\n")
                add_b("test.tsv", b"client_id\tpath\tsentence\taccents\nsx\tx1.wav\tphrase test\tCanada\n")
                for fn in ("d1.wav", "t1.wav", "x1.wav"):
                    add_b(f"clips/{fn}", _wav_bytes(0.5))
            out = root / "feats"
            sealed = root / "sealed"
            base_cmd = [
                sys.executable, str(ROOT / "scripts/stream_prepare_cv.py"),
                "--archive", str(archive), "--out", str(out), "--sealed-test-out", str(sealed),
                "--train-hours", "0.5", "--dev-hours", "0.5", "--test-hours", "0.5",
                "--min-free-gb", "0.0", "--max-feats-gb", "5.0",
            ]
            subprocess.run(base_cmd, check=True)
            self.assertTrue((sealed / "cv_fr_test-test.mel.u8").is_file())
            # Second run without --overwrite must fail cleanly
            res2 = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("Refusing to overwrite", res2.stderr)


if __name__ == "__main__":
    unittest.main()
