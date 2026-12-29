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
import sys
from math import gcd
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_eco.features import SAMPLE_RATE, log_mel
from tiny_eco.partitions import route_split
from tiny_eco.text import normalise_text
from tiny_eco.text_fr import CONTRACT_VERSION, normalise_fr


def rows(files, default_split=None, corpus_name="default"):
    for path in files:
        pf = pq.ParquetFile(path)
        cols = [c for c in ("id", "text", "split", "audio", "corpus") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            for row in batch.to_pylist():
                # Route partitions strictly before reading/normalising text content.
                routed = route_split(row.get("split"), default_split=default_split)
                yield (
                    row.get("id", ""),
                    row["text"],
                    routed,
                    row["audio"]["bytes"],
                    row.get("corpus") or corpus_name,
                )


def work(job):
    uid, text, split, blob, corpus, lang, allow_extended_latin = job
    audio_sha256 = hashlib.sha256(blob).hexdigest()
    if lang == "fr":
        res = normalise_fr(text or "", allow_extended_latin=allow_extended_latin)
        if res.status != "OK":
            return {
                "id": uid,
                "corpus": corpus,
                "split": split,
                "status": res.status,
                "reason": res.reason or "unknown_rejection",
                "normalizer": CONTRACT_VERSION,
                "raw": text,
                "orth": None,
                "acoustic": None,
                "lexical": None,
                "transformations": list(res.transformations),
                "audio_sha256": audio_sha256,
                "mel": None,
            }
        target = res.acoustic
        meta = {
            "status": "OK",
            "reason": None,
            "normalizer": CONTRACT_VERSION,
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
                "id": uid,
                "corpus": corpus,
                "split": split,
                "status": "REJECTED",
                "reason": "en_unnormalisable",
                "normalizer": "en-upstream",
                "raw": text,
                "orth": None,
                "acoustic": None,
                "lexical": None,
                "transformations": [],
                "audio_sha256": audio_sha256,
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
    return {
        "id": uid,
        "corpus": corpus,
        "split": split,
        "target": target,
        "audio_sha256": audio_sha256,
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
    ap.add_argument("--allow-extended-latin", action="store_true", help="with --lang fr, permit documented proper-noun Latin extensions")
    ap.add_argument("--default-split", choices=["train"], default=None, help="explicit train-only declaration when input has no split column")
    ap.add_argument("--provenance-out", help="optional separate JSONL file recording provenance and rejection reasons")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stats", action="store_true", help="write stats.json from the training rows only")
    args = ap.parse_args()

    files = []
    for p in map(Path, args.parquet):
        files += sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test_out = Path(args.test_out) if args.test_out else out
    test_out.mkdir(parents=True, exist_ok=True)

    dirs = {"train": out, "dev": out, "test": test_out}
    names = {"train": args.name, "dev": f"{args.name}-dev", "test": f"{args.name}-test"}
    handles = {}
    index = {"train": [], "dev": [], "test": []}
    offset = {"train": 0, "dev": 0, "test": 0}

    def get_handle(key):
        if key not in handles:
            handles[key] = open(dirs[key] / f"{names[key]}.mel.f16", "wb")
        return handles[key]

    prov_handle = None
    if args.provenance_out:
        prov_path = Path(args.provenance_out)
        prov_path.parent.mkdir(parents=True, exist_ok=True)
        prov_handle = prov_path.open("w", encoding="utf-8")

    by_reason = {}
    by_split = {k: {"total": 0, "accepted": 0, "rejected": 0} for k in ("train", "dev", "test")}
    by_corpus = {}
    rejected_without_reason = 0
    total_rows = 0
    skipped = 0
    total, total_sq, count = np.zeros(80), np.zeros(80), 0
    corpus_default = args.corpus or args.name

    jobs = (
        (uid, text, split, blob, corpus, args.lang, args.allow_extended_latin)
        for uid, text, split, blob, corpus in rows(files, default_split=args.default_split, corpus_name=corpus_default)
    )

    def handle_result(item):
        nonlocal skipped, rejected_without_reason, total_rows, total, total_sq, count
        total_rows += 1
        key = item["split"]
        corpus = item["corpus"]
        by_split[key]["total"] += 1
        c_bucket = by_corpus.setdefault(corpus, {"total": 0, "accepted": 0, "rejected": 0})
        c_bucket["total"] += 1

        if prov_handle is not None:
            prov_rec = {k: v for k, v in item.items() if k not in ("mel", "target")}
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
        get_handle(key).write(mel.tobytes())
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

    for key, name in names.items():
        if index[key] or key == "train":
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
