#!/usr/bin/env python3
"""Candidate LEXICAL unigram lists for the homophone Bi-GRU (audit 41c1b01, lot B).

The reader's words.tsv.gz is an ACOUSTIC list (`c'` + `est`), while the Bi-GRU scores LEXICAL words (`c'est`). Given the
acoustic list, `c'est`, `d'un`, `qu'il`, `l'a`... have no count: they score as out-of-vocabulary and never enter a
homophone class. This writes `word<TAB>count` lists from the vocabulary the Bi-GRU was trained with:
  full, ge<N> (count >= N), elided_ge<N> (elided forms only, meant to be merged into the acoustic list).
"""
import argparse
import gzip
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--vocab", type=Path, required=True, help="homophone_vocab.json.gz")
ap.add_argument("--out", type=Path, required=True, help="output directory")
args = ap.parse_args()

counts = json.load(gzip.open(args.vocab))["lex_counts"]
elided = {w: c for w, c in counts.items() if "'" in w and not w.endswith("'")}
lists = {"full": counts}
lists |= {f"ge{m}": {w: c for w, c in counts.items() if c >= m} for m in (5, 10, 25, 40)}
lists |= {f"elided_ge{m}": {w: c for w, c in elided.items() if c >= m} for m in (5, 25, 40)}
args.out.mkdir(parents=True, exist_ok=True)
for name, d in lists.items():
    text = "".join(f"{w}\t{c}\n" for w, c in sorted(d.items(), key=lambda x: (-x[1], x[0])))
    data = gzip.compress(text.encode(), 9, mtime=0)
    (args.out / f"{name}.tsv.gz").write_bytes(data)
    print(f"{name}: {len(d)} words, {len(data)} bytes")
