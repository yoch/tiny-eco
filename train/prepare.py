"""Turn a Parquet speech dataset (columns: text, audio bytes, optional id and split) into log-mel features.

  python train/prepare.py --parquet my_data/ --out feats --name mine [--stats] [--lang fr]

Partitions are routed strictly before processing text:
  - "train" -> NAME
  - "dev", "validation", "valid" -> NAME-dev (never sent to train)
  - "test" -> NAME-test (in --test-out if provided, else --out; never sent to train)
  - Missing or unknown splits raise an error unless --default-split train is explicitly
    declared for a train-only corpus.

With --lang en (default), upstream English text normalisation is preserved.
With --lang fr, fr-v1 normalisation is applied, acoustic targets are stored in the index,
every rejection is accounted for with an explicit reason, and provenance can be written
to a separate JSONL file (--provenance-out).
"""
import argparse
import hashlib
import io
import json
import shutil
import sys
import unicodedata
from math import gcd
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_eco.features import SAMPLE_RATE, log_mel, mel_to_u8
from tiny_eco.partitions import route_split
from tiny_eco.text import normalise_text
from tiny_eco.text_fr import CONTRACT_VERSION, normalise_fr

_FR_DIACRITICS = frozenset("éèêëàâæçîïôœùûüÿ")


def extract_row_id(row: dict) -> str:
    """Shared deterministic row ID extraction across MLS, VoxPopuli, VibraVox, and custom Parquets."""
    if row.get("id") is not None:
        return str(row["id"])
    if row.get("audio_id") is not None:
        return str(row["audio_id"])
    if row.get("sentence_id") is not None:
        spk = row.get("speaker_id")
        return f"{spk}_{row['sentence_id']}" if spk is not None else str(row["sentence_id"])
    return ""


def _find_corrupt_chapters(files, text_col="text", min_rows=5, min_accent_ratio=0.5):
    """Detect LibriVox/MLS chapters whose UTF-8 French diacritics were stripped (<50% accented rows)."""
    from collections import defaultdict
    stats = defaultdict(lambda: [0, 0])
    for path in files:
        pf = pq.ParquetFile(path)
        names = set(pf.schema_arrow.names)
        if text_col not in names or "chapter_id" not in names:
            continue
        cols = [text_col, "chapter_id"] + (["speaker_id"] if "speaker_id" in names else [])
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            for row in batch.to_pylist():
                key = (str(row.get("speaker_id", "")), str(row.get("chapter_id", "")))
                txt = unicodedata.normalize("NFC", row.get(text_col) or "").lower()
                stats[key][0] += 1
                if any(ch in _FR_DIACRITICS for ch in txt):
                    stats[key][1] += 1
    return {k for k, (tot, acc) in stats.items() if tot >= min_rows and (acc / tot) < min_accent_ratio}


def rows(files, default_split=None, force_split=None, corpus_name="default", text_col="text", audio_col="audio"):
    for path in files:
        pf = pq.ParquetFile(path)
        names = set(pf.schema_arrow.names)
        if text_col not in names:
            raise ValueError(f"Column {text_col!r} not found in {path}; available: {sorted(names)}")
        if audio_col not in names:
            raise ValueError(f"Audio column {audio_col!r} not found in {path}; available: {sorted(names)}")
        wanted = [text_col, audio_col]
        for opt in ("id", "audio_id", "sentence_id", "split", "corpus", "speaker_id", "chapter_id", "original_path", "begin_time", "end_time"):
            if opt in names and opt not in wanted:
                wanted.append(opt)
        for batch in pf.iter_batches(batch_size=64, columns=wanted):
            for row in batch.to_pylist():
                # Route partitions strictly before reading/normalising text content.
                raw_split = row.get("split")
                if force_split is not None:
                    if raw_split is not None and str(raw_split).strip():
                        existing = route_split(raw_split)
                        if existing != force_split:
                            raise ValueError(f"Row {extract_row_id(row)!r} has split={raw_split!r} conflicting with --force-split {force_split!r}")
                    routed = force_split
                else:
                    routed = route_split(raw_split, default_split=default_split)
                rec_id = row.get("original_path") or row.get("chapter_id")
                chap_id = str(row["chapter_id"]) if row.get("chapter_id") is not None else None
                start_ms = int(round(row["begin_time"] * 1000)) if row.get("begin_time") is not None else None
                end_ms = int(round(row["end_time"] * 1000)) if row.get("end_time") is not None else None
                uid = extract_row_id(row)
                audio_val = row[audio_col]
                blob = audio_val["bytes"] if isinstance(audio_val, dict) else audio_val
                yield (
                    uid,
                    row[text_col],
                    routed,
                    blob,
                    row.get("corpus") or corpus_name,
                    str(row["speaker_id"]) if row.get("speaker_id") is not None else None,
                    str(rec_id) if rec_id is not None else None,
                    chap_id,
                    start_ms,
                    end_ms,
                )


def work(job):
    uid, text, split, blob, corpus, speaker_id, source_recording_id, chapter_id, start_ms, end_ms, lang, allow_extended_latin, verbalize_numbers = job
    audio_sha256 = hashlib.sha256(blob).hexdigest()
    base_prov = {
        "id": uid,
        "corpus": corpus,
        "split": split,
        "speaker_id": speaker_id,
        "source_recording_id": source_recording_id,
        "chapter_id": chapter_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "audio_sha256": audio_sha256,
    }
    if lang == "fr":
        res = normalise_fr(text or "", allow_extended_latin=allow_extended_latin, verbalize_numbers=verbalize_numbers)
        if res.status != "OK":
            return {
                **base_prov,
                "status": res.status,
                "reason": res.reason or "unknown_rejection",
                "normalizer": res.normalizer,
                "raw": text,
                "orth": None,
                "acoustic": None,
                "lexical": None,
                "transformations": list(res.transformations),
                "mel": None,
            }
        target = res.acoustic
        meta = {
            "status": "OK",
            "reason": None,
            "normalizer": res.normalizer,
            "raw": text,
            "orth": res.orth,
            "acoustic": res.acoustic,
            "lexical": res.lexical,
            "transformations": list(res.transformations),
        }
    else:
        target = normalise_text(text or "")
        if target is None:
            return {
                **base_prov,
                "status": "REJECTED",
                "reason": "en_unnormalisable",
                "normalizer": "en-upstream",
                "raw": text,
                "orth": None,
                "acoustic": None,
                "lexical": None,
                "transformations": [],
                "mel": None,
            }
        meta = {
            "status": "OK",
            "reason": None,
            "normalizer": "en-upstream",
            "raw": text,
            "orth": target,
            "acoustic": target,
            "lexical": target,
            "transformations": [],
        }

    wave, sr = sf.read(io.BytesIO(blob), dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        wave = resample_poly(wave, SAMPLE_RATE // g, sr // g).astype(np.float32)
    mel = log_mel(wave).astype(np.float16)
    if len(mel) < 8:
        return {
            **base_prov,
            **meta,
            "status": "REJECTED",
            "reason": "audio_too_short_lt_80ms",
            "mel": None,
        }
    return {
        **base_prov,
        "target": target,
        "sample_rate_hz": SAMPLE_RATE,
        "duration_ms": int(round(1000.0 * len(wave) / SAMPLE_RATE)),
        "mel": mel,
        **meta,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", nargs="+", required=True, help="files or directories")
    ap.add_argument("--out", required=True, help="output directory for train and dev features")
    ap.add_argument("--test-out", help="optional isolated directory for test features (recommended)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--corpus", help="corpus label for reporting (default: --name)")
    ap.add_argument("--lang", choices=["en", "fr"], default="en")
    ap.add_argument("--text-col", default="text", help="Parquet text column name (e.g. 'text', 'transcript', 'raw_transcription')")
    ap.add_argument("--audio-col", default="audio", help="Parquet audio column name (e.g. 'audio', 'audio.headset_microphone')")
    ap.add_argument("--allow-extended-latin", action="store_true", help="with --lang fr, permit documented proper-noun Latin extensions")
    ap.add_argument("--verbalize-numbers", action="store_true", help="with --lang fr, deterministically verbalise numbers/dates/times/currencies/ordinals (fr-v1+num)")
    ap.add_argument("--default-split", choices=["train"], default=None, help="explicit train-only declaration when input has no split column")
    ap.add_argument("--force-split", choices=["train", "dev", "test"], default=None, help="explicit split for pre-split Hugging Face Parquet files lacking a split column")
    ap.add_argument("--provenance-out", help="optional separate JSONL file recording provenance and rejection reasons")
    ap.add_argument("--compact", action="store_true", help="store log-mel as uint8 (.mel.u8, 50% smaller than float16)")
    ap.add_argument("--filter-corrupt-chapters", action="store_true", help="reject MLS/LibriVox chapters with <50% accented rows (logged as chapter_diacritic_corruption)")
    ap.add_argument("--min-free-gb", type=float, default=0.0, help="optional disk safety floor in GiB (0 disables check)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stats", action="store_true", help="write stats.json from the training rows only")
    args = ap.parse_args()

    files = []
    for p in map(Path, args.parquet):
        files += sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.min_free_gb > 0:
        free_gb = shutil.disk_usage(out).free / (1024**3)
        if free_gb < args.min_free_gb:
            raise SystemExit(f"Disk safety guard triggered: {free_gb:.2f} GiB free < --min-free-gb {args.min_free_gb:.2f} GiB")
    corrupt_chapters = _find_corrupt_chapters(files, text_col=args.text_col) if (args.lang == "fr" and args.filter_corrupt_chapters) else set()
    test_out = Path(args.test_out) if args.test_out else None
    if test_out is not None:
        if test_out.resolve() == out.resolve():
            raise SystemExit("--test-out must be a separate directory from --out to keep sealed test splits isolated")
        test_out.mkdir(parents=True, exist_ok=True)

    dirs = {"train": out, "dev": out, "test": test_out}
    names = {"train": args.name, "dev": f"{args.name}-dev", "test": f"{args.name}-test"}
    mel_ext = ".mel.u8" if args.compact else ".mel.f16"
    other_ext = ".mel.f16" if args.compact else ".mel.u8"
    handles = {}
    index = {"train": [], "dev": [], "test": []}
    offset = {"train": 0, "dev": 0, "test": 0}

    def get_handle(key):
        if key == "test" and dirs["test"] is None:
            raise SystemExit("Encountered sealed test split rows without --test-out; pass an isolated --test-out directory.")
        if key not in handles:
            conflict = dirs[key] / f"{names[key]}{other_ext}"
            if conflict.exists():
                raise SystemExit(
                    f"Ambiguous mel format for shard {names[key]!r}: {conflict.name} already exists "
                    f"while writing {mel_ext}. Remove the old shard or choose a new --name."
                )
            handles[key] = open(dirs[key] / f"{names[key]}{mel_ext}", "wb")
        return handles[key]

    prov_handle = None
    test_prov_handle = None
    test_prov_path = (test_out / f"{args.name}-test.provenance.jsonl") if test_out is not None else None
    if args.provenance_out:
        prov_path = Path(args.provenance_out)
        if test_prov_path is not None and prov_path.resolve() == test_prov_path.resolve():
            raise SystemExit(
                f"--provenance-out ({prov_path}) overlaps sealed test provenance path ({test_prov_path}); "
                "use a separate path outside --test-out."
            )
        prov_path.parent.mkdir(parents=True, exist_ok=True)
        prov_handle = prov_path.open("w", encoding="utf-8")

    def get_test_prov_handle():
        nonlocal test_prov_handle
        if test_prov_handle is None and args.provenance_out:
            if test_prov_path is None:
                raise SystemExit("Encountered sealed test split rows without --test-out; pass an isolated --test-out directory.")
            test_prov_path.parent.mkdir(parents=True, exist_ok=True)
            test_prov_handle = test_prov_path.open("w", encoding="utf-8")
        return test_prov_handle

    by_reason = {}
    by_split = {k: {"total": 0, "accepted": 0, "rejected": 0} for k in ("train", "dev", "test")}
    by_corpus = {}
    rejected_without_reason = 0
    total_rows = 0
    skipped = 0
    total, total_sq, count = np.zeros(80), np.zeros(80), 0
    corpus_default = args.corpus or args.name

    jobs = (
        (uid, text, split, blob, corpus, spk, rec_id, chap_id, s_ms, e_ms, args.lang, args.allow_extended_latin, args.verbalize_numbers)
        for uid, text, split, blob, corpus, spk, rec_id, chap_id, s_ms, e_ms in rows(
            files,
            default_split=args.default_split,
            force_split=args.force_split,
            corpus_name=corpus_default,
            text_col=args.text_col,
            audio_col=args.audio_col,
        )
    )

    def handle_result(item):
        nonlocal skipped, rejected_without_reason, total_rows, total, total_sq, count
        total_rows += 1
        key = item["split"]
        if key == "test" and test_out is None:
            raise SystemExit("Encountered sealed test split rows without --test-out; pass an isolated --test-out directory.")
        corpus = item["corpus"]
        by_split[key]["total"] += 1
        c_bucket = by_corpus.setdefault(corpus, {"total": 0, "accepted": 0, "rejected": 0})
        c_bucket["total"] += 1

        if key == "train" and corrupt_chapters and (str(item.get("speaker_id") or ""), str(item.get("chapter_id") or "")) in corrupt_chapters:
            item = {**item, "status": "REVIEW", "reason": "chapter_diacritic_corruption", "mel": None}

        if prov_handle is not None:
            prov_rec = {k: v for k, v in item.items() if k not in ("mel", "target")}
            # Keep sealed test transcripts strictly isolated from shared train/dev provenance.
            if key == "test":
                tp_h = get_test_prov_handle()
                if tp_h is not None:
                    tp_h.write(json.dumps(prov_rec, ensure_ascii=False) + "\n")
            else:
                prov_handle.write(json.dumps(prov_rec, ensure_ascii=False) + "\n")

        mel = item["mel"]
        if mel is None:
            skipped += 1
            by_split[key]["rejected"] += 1
            c_bucket["rejected"] += 1
            reason = item.get("reason")
            if not reason:
                rejected_without_reason += 1
                reason = "MISSING_REASON"
            by_reason[reason] = by_reason.get(reason, 0) + 1
            return

        by_split[key]["accepted"] += 1
        c_bucket["accepted"] += 1
        stored = mel_to_u8(mel) if args.compact else mel
        get_handle(key).write(stored.tobytes())
        if args.stats and key == "train":
            m = mel.astype(np.float64)
            total, total_sq, count = total + m.sum(0), total_sq + (m**2).sum(0), count + len(m)
        index[key].append({"id": item["id"], "speed": 1.0, "off": offset[key], "n": len(mel), "text": item["target"]})
        offset[key] += len(mel)

    try:
        if args.workers <= 1:
            for job in jobs:
                handle_result(work(job))
        else:
            with Pool(args.workers) as pool:
                for item in pool.imap(work, jobs, chunksize=8):
                    handle_result(item)
    finally:
        for h in handles.values():
            h.close()
        if prov_handle is not None:
            prov_handle.close()
        if test_prov_handle is not None:
            test_prov_handle.close()

    for key, name in names.items():
        if index[key] or by_split[key]["total"] > 0:
            (dirs[key] / f"{name}.index.json").write_text(json.dumps(index[key], ensure_ascii=False), encoding="utf-8")
            print(name, "utterances", len(index[key]), "hours", round(offset[key] / 360000, 2), flush=True)
    if args.stats and count:
        mean = total / count
        (out / "stats.json").write_text(json.dumps({"mean": mean.tolist(), "std": np.sqrt(total_sq / count - mean**2).tolist()}))

    report = {
        "name": args.name,
        "lang": args.lang,
        "normalizer": CONTRACT_VERSION if args.lang == "fr" else "en-upstream",
        "total": total_rows,
        "accepted": total_rows - skipped,
        "rejected": skipped,
        "rejected_without_reason": rejected_without_reason,
        "by_reason": by_reason,
        "by_split": by_split,
        "by_corpus": by_corpus,
    }
    (out / f"{args.name}.prepare_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("skipped", skipped, "rows whose text could not be normalised", json.dumps(by_reason, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
