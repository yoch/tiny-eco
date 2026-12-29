import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from tiny_eco.partitions import (
    ALLOWED_SPLITS,
    build_ngram_fingerprints,
    detect_and_filter_leakage,
    route_split,
    validate_manifest_record,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST_EXAMPLE = pathlib.Path(__file__).resolve().parent / "fixtures" / "manifest.example.jsonl"


def make_wav_bytes(duration_s=0.5, freq=440.0, sr=16000):
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    wave = 0.1 * np.sin(2 * np.pi * freq * t)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class TestSplitRouting(unittest.TestCase):
    def test_official_split_mapping_and_unknown_rejection(self):
        self.assertEqual(route_split("train"), "train")
        self.assertEqual(route_split("dev"), "dev")
        self.assertEqual(route_split("validation"), "dev")
        self.assertEqual(route_split("valid"), "dev")
        self.assertEqual(route_split("test"), "test")
        self.assertEqual(ALLOWED_SPLITS, ("train", "dev", "test"))

        for bad in (None, "", "   ", "eval", "other", "train_dev"):
            with self.subTest(split=bad):
                with self.assertRaises(ValueError):
                    route_split(bad)

        # Explicit corpus-level declaration allowed ONLY for train-only corpus
        self.assertEqual(route_split(None, default_split="train"), "train")
        self.assertEqual(route_split("", default_split="train"), "train")
        self.assertEqual(route_split("dev", default_split="train"), "dev")
        with self.assertRaises(ValueError):
            route_split("mystery", default_split="train")
        with self.assertRaises(ValueError):
            route_split(None, default_split="dev")


class TestManifestAndLeakage(unittest.TestCase):
    def test_manifest_example_is_blocked_from_training(self):
        rec = json.loads(MANIFEST_EXAMPLE.read_text(encoding="utf-8").strip())
        issues = validate_manifest_record(rec)
        self.assertEqual(issues, [])
        self.assertFalse(rec["eligible"])
        self.assertEqual(rec["usage_review"], "BLOCKED")

    def test_leakage_audio_overlap_speaker_and_8gram_fingerprint(self):
        shared_8gram = "ceci est une phrase sentinelle tres longue et unique"
        test_fps = build_ngram_fingerprints([shared_8gram], n=8)

        records = [
            # Official dev & test records (must be preserved untouched)
            {
                "id": "dev-1", "corpus": "mls", "split": "dev", "source_recording_id": "rec-overlap",
                "speaker_id": "spk-leak", "audio_sha256": "sha-dup", "start_ms": 1000, "end_ms": 3000,
                "acoustic": "bonjour tout le monde", "eligible": True, "usage_review": "APPROVED",
            },
            {
                "id": "dev-anon", "corpus": "cv", "split": "dev", "source_recording_id": "rec-anon-1",
                "speaker_id": None, "audio_sha256": "sha-dev-anon", "start_ms": 0, "end_ms": 1500,
                "acoustic": "salut les amis", "eligible": True, "usage_review": "APPROVED",
            },
            {
                "id": "test-1", "corpus": "mls", "split": "test", "source_recording_id": "rec-test",
                "speaker_id": "spk-test", "audio_sha256": "sha-test", "start_ms": 0, "end_ms": 2000,
                "acoustic": shared_8gram, "eligible": True, "usage_review": "APPROVED",
            },
            # Train records: various leakage types + clean records
            {
                "id": "tr-dup-audio", "corpus": "mls", "split": "train", "source_recording_id": "rec-a",
                "speaker_id": "spk-1", "audio_sha256": "sha-dup", "start_ms": 0, "end_ms": 2000,
                "acoustic": "autre texte propre", "eligible": True, "usage_review": "APPROVED",
            },
            {
                "id": "tr-overlap-rec", "corpus": "mls", "split": "train", "source_recording_id": "rec-overlap",
                "speaker_id": "spk-2", "audio_sha256": "sha-2", "start_ms": 2500, "end_ms": 4000,
                "acoustic": "segment qui chevauche", "eligible": True, "usage_review": "APPROVED",
            },
            {
                "id": "tr-dup-spk", "corpus": "mls", "split": "train", "source_recording_id": "rec-3",
                "speaker_id": "spk-leak", "audio_sha256": "sha-3", "start_ms": 0, "end_ms": 1500,
                "acoustic": "locuteur partage avec dev", "eligible": True, "usage_review": "APPROVED",
            },
            {
                "id": "tr-8gram-test", "corpus": "cv", "split": "train", "source_recording_id": "rec-4",
                "speaker_id": "spk-4", "audio_sha256": "sha-4", "start_ms": 0, "end_ms": 2000,
                "acoustic": "debut " + shared_8gram + " fin", "eligible": True, "usage_review": "APPROVED",
            },
            {
                "id": "tr-anon-ok", "corpus": "cv", "split": "train", "source_recording_id": "rec-anon-2",
                "speaker_id": None, "audio_sha256": "sha-tr-anon", "start_ms": 0, "end_ms": 1500,
                "acoustic": "un locuteur inconnu distinct", "eligible": True, "usage_review": "APPROVED",
            },
            {
                "id": "tr-blocked", "corpus": "cv", "split": "train", "source_recording_id": "rec-5",
                "speaker_id": "spk-5", "audio_sha256": "sha-5", "start_ms": 0, "end_ms": 1500,
                "acoustic": "non autorise", "eligible": False, "usage_review": "BLOCKED",
            },
            {
                "id": "tr-clean", "corpus": "mls", "split": "train", "source_recording_id": "rec-6",
                "speaker_id": "spk-6", "audio_sha256": "sha-6", "start_ms": 0, "end_ms": 1500,
                "acoustic": "phrase parfaitement propre pour le train", "eligible": True, "usage_review": "APPROVED",
            },
        ]

        kept, exclusions, report = detect_and_filter_leakage(records, forbidden_fingerprints=test_fps, ngram_n=8)
        kept_ids = {r["id"] for r in kept}
        excl_by_id = {e["id"]: e["reasons"] for e in exclusions}

        # Official dev & test preserved; clean train & anonymous-speaker train preserved
        self.assertIn("dev-1", kept_ids)
        self.assertIn("dev-anon", kept_ids)
        self.assertIn("test-1", kept_ids)
        self.assertIn("tr-clean", kept_ids)
        self.assertIn("tr-anon-ok", kept_ids)  # Missing speaker_id must NOT be collapsed into one fake person!

        # All colliding/blocked train records removed and traced
        for bad_id, reason in [
            ("tr-dup-audio", "audio_sha256_collision"),
            ("tr-overlap-rec", "recording_segment_overlap"),
            ("tr-dup-spk", "speaker_split_collision"),
            ("tr-8gram-test", "ngram_fingerprint_overlap"),
            ("tr-blocked", "not_eligible"),
        ]:
            self.assertNotIn(bad_id, kept_ids)
            self.assertIn(reason, excl_by_id[bad_id])

        # Unknown speaker count reported explicitly
        self.assertEqual(report["unknown_speaker_records"], 2)


class TestPrepareAndTrainIsolation(unittest.TestCase):
    def test_prepare_fr_never_leaks_dev_or_test_into_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            pq_path = tmp_path / "synth.parquet"
            out_dir = tmp_path / "feats"
            test_dir = tmp_path / "sealed_test"
            prov_path = tmp_path / "provenance.jsonl"

            rows = [
                {"id": "t1", "text": "L’homme a un cœur.", "split": "train", "audio": {"bytes": make_wav_bytes(0.4, 220)}},
                {"id": "t2", "text": "En 1998", "split": "train", "audio": {"bytes": make_wav_bytes(0.4, 240)}},
                {"id": "d1", "text": "SENTINELLE DEV UN", "split": "dev", "audio": {"bytes": make_wav_bytes(0.4, 330)}},
                {"id": "d2", "text": "SENTINELLE VALIDATION DEUX", "split": "validation", "audio": {"bytes": make_wav_bytes(0.4, 350)}},
                {"id": "d3", "text": "SENTINELLE VALID TROIS", "split": "valid", "audio": {"bytes": make_wav_bytes(0.4, 370)}},
                {"id": "s1", "text": "SENTINELLE TEST SCELLE", "split": "test", "audio": {"bytes": make_wav_bytes(0.4, 440)}},
            ]
            table = pa.Table.from_pylist(rows)
            pq.write_table(table, pq_path)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train" / "prepare.py"),
                    "--parquet", str(pq_path),
                    "--out", str(out_dir),
                    "--test-out", str(test_dir),
                    "--name", "frsynth",
                    "--lang", "fr",
                    "--workers", "1",
                    "--stats",
                    "--provenance-out", str(prov_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )

            train_idx = json.loads((out_dir / "frsynth.index.json").read_text(encoding="utf-8"))
            dev_idx = json.loads((out_dir / "frsynth-dev.index.json").read_text(encoding="utf-8"))
            test_idx = json.loads((test_dir / "frsynth-test.index.json").read_text(encoding="utf-8"))

            self.assertEqual([r["id"] for r in train_idx], ["t1"])
            self.assertEqual(train_idx[0]["text"], "l' homme a un cœur")
            self.assertEqual(sorted(r["id"] for r in dev_idx), ["d1", "d2", "d3"])
            self.assertEqual([r["id"] for r in test_idx], ["s1"])

            # Verify ZERO sentinels in train
            train_blob = json.dumps(train_idx).lower()
            self.assertNotIn("sentinelle", train_blob)
            self.assertFalse((out_dir / "frsynth-test.index.json").exists())

            # Provenance JSONL is separate from trainer index and records rejection reason
            prov_rows = [json.loads(line) for line in prov_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            t2_prov = [r for r in prov_rows if r["id"] == "t2"][0]
            self.assertEqual(t2_prov["status"], "REVIEW")
            self.assertEqual(t2_prov["reason"], "digits")

            # Report file has rejection counters with zero unexplained rejections
            report = json.loads((out_dir / "frsynth.prepare_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["rejected_without_reason"], 0)
            self.assertEqual(report["by_reason"]["digits"], 1)

    def test_prepare_rejects_unknown_or_missing_split_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            pq_path = tmp_path / "bad_split.parquet"
            rows = [{"id": "x1", "text": "Bonjour", "split": None, "audio": {"bytes": make_wav_bytes(0.3)}}]
            pq.write_table(pa.Table.from_pylist(rows), pq_path)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train" / "prepare.py"),
                    "--parquet", str(pq_path),
                    "--out", str(tmp_path / "feats"),
                    "--name", "bad",
                    "--lang", "fr",
                    "--workers", "1",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("split", (proc.stdout + proc.stderr).lower())

    def test_train_encoder_does_not_default_to_test_eval(self):
        # Verify CLI parser defaults --test to empty and eval_sealed.py exists
        src = (ROOT / "train" / "train_encoder.py").read_text(encoding="utf-8")
        self.assertNotIn('default=["test-clean", "test-other"]', src)
        self.assertTrue((ROOT / "train" / "eval_sealed.py").is_file())


if __name__ == "__main__":
    unittest.main()
