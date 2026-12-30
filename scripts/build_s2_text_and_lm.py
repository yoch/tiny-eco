#!/usr/bin/env python3
"""Disk-safe S2 French lexicon & KenLM 3-gram context table builder (C0, C0-reduced, C32).

Guarantees:
  - Builds exclusively from authorized Apache-2.0-compatible sources (train shard transcripts in --data
    plus optional streamed `Helsinki-NLP/europarl` `en-fr` French public-domain/EU text).
  - Streams Europarl Parquets one at a time into a temp folder and DELETES each Parquet immediately.
  - Strictly screens ALL external text lines against ALL dev splits (`*-dev.index.json` + `--dev-indexes`)
    via 8-gram fingerprints so ZERO European Parliament / dev sentences leak into LM or lexicon.
  - Produces apples-to-apples tables at identical byte ceiling (`--bytes`, default 10,000,000):
      * `words.tsv.gz` (up to 150,000 observed forms, strictly 2 columns WORD<tab>COUNT, NO pseudo-symbols)
      * `context_c0.bin` + `context_c0_ids.u16le`           (<= 65,534 explicit words)
      * `context_c0_reduced.bin` + `context_c0_reduced_ids.u16le` (<= 65,502 explicit words control)
      * `context_c32.bin` + `context_c32_ids.u16le`         (<= 65,502 explicit words + <=32 C32 classes)
  - Verifies `"les ornithorynques nagent"` lookup & zero pseudo-symbol emission, and deletes all temporary
    ARPA / WORK files before exit so persistent disk footprint stays <= 35 MB total.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "context"))
sys.path.insert(0, str(ROOT / "train"))

from tiny_eco.partitions import build_ngram_fingerprints
from tiny_eco.text_fr import normalise_fr
from build_fr_lexicon import build_lexicon
from build_context_ids import build_context_ids
from c32_classes import C0_CAP, C32_CLASSES, C32_EXPLICIT_CAP, C32_VERSION, transform_corpus_for_c32
from extract_granite_kd import check_free_disk_gb
from table import WordContext

EUROPARL_DATASET = "Helsinki-NLP/europarl"
EUROPARL_CONFIG = "en-fr"


def list_europarl_parquets() -> list[dict]:
    url = f"https://datasets-server.huggingface.co/parquet?dataset={EUROPARL_DATASET}&config={EUROPARL_CONFIG}"
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-eco-fr/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    files = [f for f in payload.get("parquet_files", []) if f.get("config") == EUROPARL_CONFIG and f.get("split") == "train"]
    files.sort(key=lambda f: f.get("filename", ""))
    return files


def download_file(url: str, dst: Path) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-eco-fr/1.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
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


def stream_europarl_fr_lines(
    dev_fps: set[str],
    *,
    max_lines: int,
    tmp_dir: Path,
    min_free_gb: float,
) -> tuple[list[str], dict]:
    files = list_europarl_parquets()
    kept: list[str] = []
    total_seen = 0
    rejected_norm = 0
    rejected_leak = 0
    bytes_streamed = 0

    for idx, f in enumerate(files):
        if max_lines > 0 and len(kept) >= max_lines:
            break
        check_free_disk_gb(tmp_dir, min_free_gb)
        pq_path = tmp_dir / f"europarl_{idx:02d}.parquet"
        try:
            print(f"[europarl] streaming shard {idx} ({f.get('size', 0)/1e6:.1f} MB)...", flush=True)
            bytes_streamed += download_file(f["url"], pq_path)
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=2048, columns=["translation"]):
                for row in batch.to_pylist():
                    if max_lines > 0 and len(kept) >= max_lines:
                        break
                    total_seen += 1
                    tr = row.get("translation") or {}
                    fr = tr.get("fr") if isinstance(tr, dict) else None
                    if not fr:
                        rejected_norm += 1
                        continue
                    res = normalise_fr(fr)
                    if res.status != "OK" or not res.acoustic:
                        rejected_norm += 1
                        continue
                    if dev_fps and (build_ngram_fingerprints([res.acoustic]) & dev_fps):
                        rejected_leak += 1
                        continue
                    kept.append(res.acoustic)
                if max_lines > 0 and len(kept) >= max_lines:
                    break
        finally:
            pq_path.unlink(missing_ok=True)

    return kept, {
        "source": f"{EUROPARL_DATASET} ({EUROPARL_CONFIG})",
        "license": "Public Domain / EU open reuse (Europarl v7)",
        "raw_parquet_bytes_streamed_and_deleted": bytes_streamed,
        "total_seen": total_seen,
        "accepted": len(kept),
        "rejected_norm": rejected_norm,
        "rejected_dev_8gram_overlap": rejected_leak,
    }


def _find_lmplz() -> Path:
    for cand in (ROOT / ".venv/bin/lmplz", ROOT / "tools/kenlm/build/bin/lmplz"):
        if cand.is_file():
            return cand
    found = shutil.which("lmplz")
    if found:
        return Path(found)
    raise SystemExit("KenLM lmplz binary not found (expected .venv/bin/lmplz or tools/kenlm/build/bin/lmplz)")


def build_one_table(
    *,
    lmplz: Path,
    corpus_path: Path,
    wordlist_for_parse: Path,
    counts: dict[str, int],
    out_bin: Path,
    cap: int,
    max_bytes: int,
    tmp_dir: Path,
    memory: str = "2G",
) -> dict:
    arpa = tmp_dir / f"{out_bin.stem}.arpa"
    counts_json = tmp_dir / f"{out_bin.stem}.counts.json"
    work = tmp_dir / f"{out_bin.stem}.work"
    counts_json.write_text(json.dumps(counts, ensure_ascii=False), encoding="utf-8")

    try:
        with corpus_path.open("rb") as fin, arpa.open("wb") as fout:
            subprocess.run(
                [str(lmplz), "-o", "3", "-S", memory, "--discount_fallback", "--prune", "0", "1", "2"],
                stdin=fin, stdout=fout, check=True,
            )
        subprocess.run(
            [sys.executable, str(ROOT / "context/build_table.py"), "parse", str(arpa), str(wordlist_for_parse), str(counts_json), str(work), "--cap", str(cap)],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "context/build_table.py"), "count", str(work), str(corpus_path)],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "context/build_table.py"), "make", str(work), str(out_bin), str(max_bytes), "--power", "2"],
            check=True,
        )
        return json.loads(Path(str(out_bin) + ".json").read_text(encoding="utf-8"))
    finally:
        arpa.unlink(missing_ok=True)
        counts_json.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Build authorized French lexicon and C0/C0-reduced/C32 KenLM tables.")
    ap.add_argument("--data", required=True, type=Path, help="Prepared features directory (e.g. feats/s2_fr)")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for words.tsv.gz and context_*.bin")
    ap.add_argument("--dev-indexes", nargs="*", type=Path, default=[], help="Additional dev .index.json files for 8-gram screening")
    ap.add_argument("--extra-text-gz", nargs="*", type=Path, default=[], help="Additional authorized .txt.gz lines (e.g. CC0 CV28 train text), 8-gram screened against dev")
    ap.add_argument("--include-europarl", action="store_true", help="Stream Public Domain Europarl FR text (deleted immediately)")
    ap.add_argument("--europarl-max-lines", type=int, default=600_000, help="Cap Europarl sentences (default 600k ~= 18M words)")
    ap.add_argument("--spoken-weight", type=int, default=4, help="Repeat weight for spoken train transcripts relative to Europarl")
    ap.add_argument("--max-words", type=int, default=150_000)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--explicit-cap-c0", type=int, default=C0_CAP, help="Explicit word cap for C0 (default 65,534)")
    ap.add_argument("--explicit-cap-c32", type=int, default=C32_EXPLICIT_CAP, help="Explicit word cap for C0-reduced & C32 (default 65,502)")
    ap.add_argument("--bytes", type=int, default=10_000_000, help="Exact byte ceiling per table (default 10 MB)")
    ap.add_argument("--c0-only", action="store_true", help="Build only words.tsv.gz + context_c0.bin + context_c0_ids.u16le (skip C0-reduced/C32)")
    ap.add_argument("--min-free-gb", type=float, default=150.0)
    args = ap.parse_args()

    lmplz = _find_lmplz()
    args.out.mkdir(parents=True, exist_ok=True)
    check_free_disk_gb(args.out, args.min_free_gb)
    t0 = time.time()

    # Collect ALL dev texts (both in --data/*-dev.index.json and --dev-indexes) for 8-gram screening & coverage
    dev_paths: list[Path] = sorted(args.data.glob("*-dev.index.json"))
    for p in args.dev_indexes:
        if p.resolve() not in {x.resolve() for x in dev_paths}:
            dev_paths.append(p)
    dev_lines: list[str] = []
    for p in dev_paths:
        rows = json.loads(p.read_text(encoding="utf-8"))
        dev_lines.extend(r["text"] for r in rows if r.get("text"))
    dev_fps = build_ngram_fingerprints(dev_lines)

    # Collect ALL spoken train shard transcripts from --data, strictly 8-gram screened against ALL dev_fps!
    spoken_lines: list[str] = []
    spoken_leaked_removed = 0
    train_shards: list[str] = []
    for idx_p in sorted(args.data.glob("*.index.json")):
        name = idx_p.name[: -len(".index.json")]
        if name.endswith(("-dev", "-test")):
            continue
        rows = json.loads(idx_p.read_text(encoding="utf-8"))
        train_shards.append(name)
        for r in rows:
            txt = r.get("text")
            if not txt:
                continue
            if dev_fps and (build_ngram_fingerprints([txt]) & dev_fps):
                spoken_leaked_removed += 1
                continue
            spoken_lines.append(txt)
    if not spoken_lines:
        raise SystemExit(f"No train shard transcripts found in {args.data}")

    tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp_lm_", dir=str(args.out)))
    try:
        euro_lines: list[str] = []
        euro_meta = None
        if args.include_europarl:
            euro_lines, euro_meta = stream_europarl_fr_lines(
                dev_fps, max_lines=args.europarl_max_lines, tmp_dir=tmp_dir, min_free_gb=args.min_free_gb
            )

        extra_lines: list[str] = []
        extra_meta = []
        for ep in args.extra_text_gz:
            if not ep.is_file():
                raise FileNotFoundError(f"Extra text gz not found: {ep}")
            kept_e = leaked_e = 0
            with gzip.open(ep, "rt", encoding="utf-8") as ef:
                for raw_ln in ef:
                    ln = raw_ln.strip()
                    if not ln:
                        continue
                    if dev_fps and (build_ngram_fingerprints([ln]) & dev_fps):
                        leaked_e += 1
                        continue
                    extra_lines.append(ln)
                    kept_e += 1
            extra_meta.append({"path": str(ep), "accepted": kept_e, "rejected_dev_8gram_overlap": leaked_e})

        # Combine weighted spoken transcripts + extra authorized spoken text (e.g. CV28 CC0) + Europarl lines
        combined_lines = spoken_lines * args.spoken_weight + extra_lines + euro_lines

        # 1. Build clean 2-column words.tsv.gz (NEVER includes __c32_*__ pseudo-symbols!)
        words_gz = args.out / "words.tsv.gz"
        lex_rep = build_lexicon(
            combined_lines, words_gz, max_words=args.max_words, min_count=args.min_count, dev_lines=dev_lines
        )
        print(f"[lexicon] kept={lex_rep['kept_words']} words, dev_tok_cov={lex_rep['dev_coverage']['token_coverage']:.4%}", flush=True)

        # Read ranked lexicon words & counts
        lex_ranked: list[tuple[str, int]] = []
        with gzip.open(words_gz, "rt", encoding="utf-8") as f:
            for line in f:
                w, c = line.rstrip("\n").split("\t")
                lex_ranked.append((w, int(c)))
        lex_set = {w for w, _ in lex_ranked}
        counts_c0 = {w: c for w, c in lex_ranked}

        corpus_c0 = tmp_dir / "corpus_c0.txt"
        corpus_c0.write_text("\n".join(combined_lines) + "\n", encoding="utf-8")

        # 2. C0 reference (<= explicit_cap_c0 explicit words)
        c0_bin = args.out / "context_c0.bin"
        c0_rep = build_one_table(
            lmplz=lmplz, corpus_path=corpus_c0, wordlist_for_parse=words_gz,
            counts=counts_c0, out_bin=c0_bin, cap=args.explicit_cap_c0, max_bytes=args.bytes, tmp_dir=tmp_dir,
        )
        c0_ids_rep = build_context_ids(words_gz, c0_bin, args.out / "context_c0_ids.u16le", class_table=None)

        if args.c0_only:
            report = {
                "schema": "s2-lm-c0-only-v1",
                "train_shards": train_shards,
                "spoken_lines": len(spoken_lines),
                "spoken_weight": args.spoken_weight,
                "extra_text_sources": extra_meta,
                "europarl": euro_meta,
                "lexicon": lex_rep,
                "c0": {"table": c0_rep, "annex": c0_ids_rep},
                "elapsed_s": round(time.time() - t0, 1),
            }
            (args.out / "lm_suite_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return

        # 3. C0-reduced control (<= explicit_cap_c32 explicit words, NO classes)
        c0r_bin = args.out / "context_c0_reduced.bin"
        c0r_rep = build_one_table(
            lmplz=lmplz, corpus_path=corpus_c0, wordlist_for_parse=words_gz,
            counts=counts_c0, out_bin=c0r_bin, cap=args.explicit_cap_c32, max_bytes=args.bytes, tmp_dir=tmp_dir,
        )
        c0r_ids_rep = build_context_ids(words_gz, c0r_bin, args.out / "context_c0_reduced_ids.u16le", class_table=None)

        # 4. C32 experiment (<= explicit_cap_c32 explicit words + <=32 deterministic classes)
        explicit_c32 = {w for w, _ in lex_ranked[: args.explicit_cap_c32]}
        c32_lines = transform_corpus_for_c32(combined_lines, explicit_words=explicit_c32, lexicon_words=lex_set)
        corpus_c32 = tmp_dir / "corpus_c32.txt"
        corpus_c32.write_text("\n".join(c32_lines) + "\n", encoding="utf-8")

        # Count C32 symbols in transformed corpus & build temporary parse wordlist including __c32_*__ symbols
        c32_counts = Counter()
        for ln in c32_lines:
            c32_counts.update(ln.split())
        max_cnt = max(c32_counts.values(), default=1)
        counts_c32 = dict(c32_counts)
        for cls in C32_CLASSES:
            if cls in c32_counts:
                counts_c32[cls] = max(counts_c32[cls], max_cnt + 1)

        parse_words_c32 = tmp_dir / "words_parse_c32.tsv.gz"
        with gzip.open(parse_words_c32, "wt", encoding="utf-8") as f:
            for w, c in lex_ranked[: args.explicit_cap_c32]:
                f.write(f"{w}\t{c}\n")
            for cls in C32_CLASSES:
                if cls in c32_counts:
                    f.write(f"{cls}\t{counts_c32[cls]}\n")

        c32_bin = args.out / "context_c32.bin"
        c32_cap = args.explicit_cap_c32 + len(C32_CLASSES)
        c32_rep = build_one_table(
            lmplz=lmplz, corpus_path=corpus_c32, wordlist_for_parse=parse_words_c32,
            counts=counts_c32, out_bin=c32_bin, cap=c32_cap, max_bytes=args.bytes, tmp_dir=tmp_dir,
        )
        c32_ids_rep = build_context_ids(words_gz, c32_bin, args.out / "context_c32_ids.u16le", class_table=C32_VERSION)

        # Manual sanity verification (Cahier Section 5: "les ornithorynques nagent")
        tbl_c32 = WordContext(c32_bin)
        surviving_classes = [cls for cls in C32_CLASSES if tbl_c32.id(cls) >= 0]
        w_st, p_st = tbl_c32.bos, -1
        orn_trace = []
        for tok in ("les", "ornithorynques", "nagent"):
            tid = tbl_c32.id(tok)
            via_class = None
            if tid < 0:
                from c32_classes import assign_c32_class
                via_class = assign_c32_class(tok)
                tid = tbl_c32.id(via_class)
            sc, w_st, p_st = tbl_c32.score(w_st, p_st, tid)
            orn_trace.append({"token": tok, "resolved_class": via_class, "id": tid, "units": sc})

        summary = {
            "schema": "s2-lm-suite-v1",
            "train_shards": train_shards,
            "spoken_lines": len(spoken_lines),
            "spoken_dev_8gram_removed": spoken_leaked_removed,
            "spoken_weight": args.spoken_weight,
            "extra_text_sources": extra_meta,
            "europarl": euro_meta,
            "dev_indexes_screened": [p.name for p in dev_paths],
            "lexicon": lex_rep,
            "c0": {"table": c0_rep, "annex": c0_ids_rep},
            "c0_reduced": {"table": c0r_rep, "annex": c0r_ids_rep},
            "c32": {
                "table": c32_rep,
                "annex": c32_ids_rep,
                "surviving_classes_count": len(surviving_classes),
                "ornithorynques_manual_check": orn_trace,
            },
            "elapsed_s": round(time.time() - t0, 1),
        }
        (args.out / "lm_suite_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "kept_words": lex_rep["kept_words"],
            "dev_token_coverage": lex_rep["dev_coverage"]["token_coverage"],
            "c0_bytes": c0_rep["bytes"], "c0_words": c0_rep["words"],
            "c0_reduced_bytes": c0r_rep["bytes"], "c0_reduced_words": c0r_rep["words"],
            "c32_bytes": c32_rep["bytes"], "c32_words": c32_rep["words"],
            "c32_class_mapped_words": c32_ids_rep["class_mapped"],
            "c32_surviving_classes": len(surviving_classes),
            "ornithorynques_check": orn_trace,
            "elapsed_s": summary["elapsed_s"],
        }, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
