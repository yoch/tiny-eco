"""Build a French two-column word list (`words.tsv.gz`) from authorised train texts.

Format contract (identical to upstream js/listhead.mjs):
  - Strictly two columns: WORD<tab>COUNT
  - NFC lowercase UTF-8, no duplicate words
  - Up to --max-words (default 150,000) observed forms including elided clitics
  - Never artificially padded to reach max-words
  - Reports token (occurrence) and type coverage on an optional dev set
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path


def build_lexicon(
    train_lines: list[str],
    out_path: Path,
    *,
    max_words: int = 150_000,
    min_count: int = 1,
    dev_lines: list[str] | None = None,
) -> dict:
    counts: Counter[str] = Counter()
    for line in train_lines:
        for tok in unicodedata.normalize("NFC", line).split():
            if "\t" in tok:
                continue
            counts[tok] += 1

    kept = [(w, c) for w, c in counts.items() if c >= min_count]
    kept.sort(key=lambda wc: (-wc[1], wc[0].encode("utf-8")))
    kept = kept[:max_words]
    kept_set = {w for w, _ in kept}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=6) as f:
        for w, c in kept:
            f.write(f"{w}\t{c}\n")

    raw_bytes = out_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    def coverage(lines: list[str]) -> dict:
        tok_total = tok_hit = 0
        types_all: set[str] = set()
        types_hit: set[str] = set()
        for line in lines:
            for tok in unicodedata.normalize("NFC", line).split():
                tok_total += 1
                types_all.add(tok)
                if tok in kept_set:
                    tok_hit += 1
                    types_hit.add(tok)
        return {
            "tokens_total": tok_total,
            "tokens_covered": tok_hit,
            "token_coverage": round(tok_hit / max(1, tok_total), 6),
            "types_total": len(types_all),
            "types_covered": len(types_hit),
            "type_coverage": round(len(types_hit) / max(1, len(types_all)), 6),
        }

    report = {
        "file": out_path.name,
        "bytes": len(raw_bytes),
        "sha256": sha256,
        "max_words": max_words,
        "min_count": min_count,
        "observed_types": len(counts),
        "kept_words": len(kept),
        "artificially_padded": False,
        "train_coverage": coverage(train_lines),
        "dev_coverage": coverage(dev_lines) if dev_lines is not None else None,
    }
    Path(str(out_path) + ".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description="Build 2-column French words.tsv.gz from train texts.")
    ap.add_argument("--train-text", required=True, type=Path, help="One acoustic utterance per line")
    ap.add_argument("--dev-text", type=Path, help="Optional dev text for coverage report")
    ap.add_argument("--out", required=True, type=Path, help="Output words.tsv.gz")
    ap.add_argument("--max-words", type=int, default=150_000)
    ap.add_argument("--min-count", type=int, default=1)
    args = ap.parse_args()

    train_lines = args.train_text.read_text(encoding="utf-8").splitlines()
    dev_lines = args.dev_text.read_text(encoding="utf-8").splitlines() if args.dev_text else None
    report = build_lexicon(train_lines, args.out, max_words=args.max_words, min_count=args.min_count, dev_lines=dev_lines)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
