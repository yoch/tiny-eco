#!/usr/bin/env python3
"""Stream ~100M clean, 8-gram dev-screened French words for Phase 2 Bi-GRU homophone resolver training.

Disk-safe streaming: downloads open HuggingFace Parquets one at a time into a temp directory and deletes
each Parquet immediately after extracting normalized French sentences (`fr-v1+num` optional / `fr-v1`).
Sources (100% open & auditable):
  1. Local S2 + S3 spoken train transcripts (feats/s2_fr + feats/s3_cv_fr) + CV28 CC0 train text
  2. Helsinki-NLP/europarl (en-fr, Public Domain / EU open reuse) — up to ~45M words
  3. wikimedia/wikipedia (20231101.fr, CC BY-SA 4.0) — first 2 shards, ~45M words of encyclopedic FR
Strictly screens every sentence against ALL dev splits (`feats/s2_fr/*-dev.index.json`) via 8-gram
fingerprints so ZERO dev sentences leak into the text training set. Also writes a clean held-out
2,000-sentence validation file for Bi-GRU early stopping / calibration (never touching dev!).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from tiny_eco.partitions import build_ngram_fingerprints
from tiny_eco.text_fr import normalise_fr
from extract_granite_kd import check_free_disk_gb

SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")


def list_hf_parquets(dataset: str, config: str) -> list[dict]:
    url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset}&config={config}"
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-eco-fr/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    files = [f for f in payload.get("parquet_files", []) if f.get("config") == config and f.get("split") == "train"]
    files.sort(key=lambda f: f.get("filename", ""))
    return files


def download_file(url: str, dst: Path) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-eco-fr/1.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
        os.replace(tmp, dst)
        return written
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("feats/s2_fr"))
    ap.add_argument("--extra-feats", nargs="*", type=Path, default=[Path("feats/s3_cv_fr")])
    ap.add_argument("--cv-text", type=Path, default=Path("data/text_fr/cv28_train_text.txt.gz"))
    ap.add_argument("--out", type=Path, default=Path("data/text_fr/p2_fr_100m.txt.gz"))
    ap.add_argument("--val-out", type=Path, default=Path("data/text_fr/p2_fr_val.txt.gz"))
    ap.add_argument("--europarl-max-words", type=int, default=45_000_000)
    ap.add_argument("--wiki-max-words", type=int, default=45_000_000)
    ap.add_argument("--spoken-repeat", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=150.0)
    args = ap.parse_args()

    t0 = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    check_free_disk_gb(args.out.parent, args.min_free_gb)

    # 1. Build dev 8-gram fingerprints across ALL dev splits
    dev_lines: list[str] = []
    for p in sorted(args.data.glob("*-dev.index.json")):
        rows = json.loads(p.read_text(encoding="utf-8"))
        dev_lines.extend(r["text"] for r in rows if r.get("text"))
    dev_fps = build_ngram_fingerprints(dev_lines)
    print(f"[screen] loaded {len(dev_lines)} dev lines ({len(dev_fps)} 8-gram fps)", flush=True)

    stats = {"spoken": {"lines": 0, "words": 0, "leaked": 0},
             "europarl": {"lines": 0, "words": 0, "leaked": 0, "bytes_streamed": 0},
             "wikipedia": {"lines": 0, "words": 0, "leaked": 0, "bytes_streamed": 0}}
    val_lines: list[str] = []

    def accept_line(lexical_text: str, bucket: dict, *, allow_val: bool = True) -> str | None:
        w = lexical_text.split()
        if len(w) < 4 or len(w) > 80:
            return None
        if dev_fps and (build_ngram_fingerprints([lexical_text]) & dev_fps):
            bucket["leaked"] += 1
            return None
        if allow_val and len(val_lines) < 2500 and (bucket["lines"] % 500 == 17):
            val_lines.append(lexical_text)
            return None
        bucket["lines"] += 1
        bucket["words"] += len(w)
        return lexical_text

    tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp_p2_txt_", dir=str(args.out.parent)))
    try:
        with gzip.open(args.out, "wt", encoding="utf-8", compresslevel=5) as out_f:
            # A. Local spoken transcripts + CV28 train text
            spoken_buf: list[str] = []
            for feats_dir in [args.data, *args.extra_feats]:
                if not feats_dir.exists():
                    continue
                for idx_p in sorted(feats_dir.glob("*.index.json")):
                    if idx_p.name.endswith(("-dev.index.json", "-test.index.json")):
                        continue
                    for r in json.loads(idx_p.read_text(encoding="utf-8")):
                        t = r.get("text")
                        if not t:
                            continue
                        res = normalise_fr(t)
                        if res.status == "OK" and res.lexical:
                            ok = accept_line(res.lexical, stats["spoken"])
                            if ok:
                                spoken_buf.append(ok)
            if args.cv_text.is_file():
                with gzip.open(args.cv_text, "rt", encoding="utf-8") as cf:
                    for raw_ln in cf:
                        res = normalise_fr(raw_ln.strip())
                        if res.status == "OK" and res.lexical:
                            ok = accept_line(res.lexical, stats["spoken"])
                            if ok:
                                spoken_buf.append(ok)
            for _ in range(args.spoken_repeat):
                for ln in spoken_buf:
                    out_f.write(ln + "\n")
            stats["spoken"]["written_words"] = stats["spoken"]["words"] * args.spoken_repeat
            print(f"[spoken] {stats['spoken']}", flush=True)

            # B. Stream Helsinki-NLP/europarl (en-fr)
            ep_files = list_hf_parquets("Helsinki-NLP/europarl", "en-fr")
            for idx, f in enumerate(ep_files):
                if stats["europarl"]["words"] >= args.europarl_max_words:
                    break
                check_free_disk_gb(tmp_dir, args.min_free_gb)
                pq_path = tmp_dir / f"ep_{idx:02d}.parquet"
                try:
                    nb = download_file(f["url"], pq_path)
                    stats["europarl"]["bytes_streamed"] += nb
                    pf = pq.ParquetFile(pq_path)
                    for rg in range(pf.num_row_groups):
                        if stats["europarl"]["words"] >= args.europarl_max_words:
                            break
                        col = pf.read_row_group(rg, columns=["translation"]).column(0)
                        for item in col.to_pylist():
                            fr = item.get("fr") if isinstance(item, dict) else None
                            if not fr:
                                continue
                            res = normalise_fr(fr, verbalize_numbers=True)
                            if res.status == "OK" and res.lexical:
                                ok = accept_line(res.lexical, stats["europarl"])
                                if ok:
                                    out_f.write(ok + "\n")
                                    if stats["europarl"]["words"] >= args.europarl_max_words:
                                        break
                finally:
                    pq_path.unlink(missing_ok=True)
            print(f"[europarl] {stats['europarl']}", flush=True)

            # C. Stream wikimedia/wikipedia (20231101.fr)
            wiki_files = list_hf_parquets("wikimedia/wikipedia", "20231101.fr")
            for idx, f in enumerate(wiki_files):
                if stats["wikipedia"]["words"] >= args.wiki_max_words:
                    break
                check_free_disk_gb(tmp_dir, args.min_free_gb)
                pq_path = tmp_dir / f"wiki_{idx:02d}.parquet"
                try:
                    nb = download_file(f["url"], pq_path)
                    stats["wikipedia"]["bytes_streamed"] += nb
                    pf = pq.ParquetFile(pq_path)
                    for rg in range(pf.num_row_groups):
                        if stats["wikipedia"]["words"] >= args.wiki_max_words:
                            break
                        col = pf.read_row_group(rg, columns=["text"]).column(0)
                        for doc in col.to_pylist():
                            if not doc:
                                continue
                            for sent in SENT_SPLIT_RE.split(doc):
                                sent = sent.strip()
                                if len(sent) < 20 or len(sent) > 450:
                                    continue
                                res = normalise_fr(sent, verbalize_numbers=True)
                                if res.status == "OK" and res.lexical:
                                    ok = accept_line(res.lexical, stats["wikipedia"])
                                    if ok:
                                        out_f.write(ok + "\n")
                                        if stats["wikipedia"]["words"] >= args.wiki_max_words:
                                            break
                            if stats["wikipedia"]["words"] >= args.wiki_max_words:
                                break
                finally:
                    pq_path.unlink(missing_ok=True)
            print(f"[wikipedia] {stats['wikipedia']}", flush=True)
    finally:
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()

    with gzip.open(args.val_out, "wt", encoding="utf-8", compresslevel=5) as vf:
        for ln in val_lines:
            vf.write(ln + "\n")

    total_words = stats["spoken"].get("written_words", 0) + stats["europarl"]["words"] + stats["wikipedia"]["words"]
    report = {
        "schema": "tiny-eco-fr-p2-text-corpus-v1",
        "out": str(args.out),
        "out_bytes": args.out.stat().st_size,
        "val_out": str(args.val_out),
        "val_lines": len(val_lines),
        "total_words": total_words,
        "stats": stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out.parent / "p2_fr_100m_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
