#!/usr/bin/env python3
"""C0 tables of several sizes from ONE trigram model, so that only the pruning differs between them.

Same corpus, order and weights as scripts/build_s2_text_and_lm.py (spoken train x4 + CV28 CC0 text + 600k Europarl
lines, every line screened against the 8-grams of all dev references). `--check-sha` proves it: the 10 MB table must
come out byte for byte as the one already in use, or nothing else is built.

  python scripts/build_c0_sizes.py --data feats/s2_fr --words runs/s2_200h_lm/words.tsv.gz \\
      --extra-text-gz data/text_fr/cv28_train_text.txt.gz --bytes 10000000 12000000 14000000 \\
      --check-sha 10000000=bea0f639... --out ~/data/runs/tiny-eco-fr/c0_sizes
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tiny_eco.text_fr import normalise_fr  # noqa: E402
from build_s2_text_and_lm import _find_lmplz, build_context_ids, build_ngram_fingerprints, stream_europarl_fr_lines  # noqa: E402


_FPS: set = set()


def _init(fps) -> None:
    global _FPS
    _FPS = fps


def _acoustic(lines: list[str]) -> list[str]:
    """Lexical lines (`c'est`) as the reader's words (`c' est`), screened again against the dev references."""
    out = []
    for line in lines:
        r = normalise_fr(line)
        if r.status == "OK" and r.acoustic and not (build_ngram_fingerprints([r.acoustic]) & _FPS):
            out.append(r.acoustic)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--words", required=True, type=Path)
    ap.add_argument("--extra-text-gz", nargs="*", type=Path, default=[])
    ap.add_argument("--lexical-text-gz", nargs="*", type=Path, default=[], help="more text, lexical spelling, one sentence a line")
    ap.add_argument("--europarl-max-lines", type=int, default=600_000)
    ap.add_argument("--spoken-weight", type=int, default=4)
    ap.add_argument("--cap", type=int, default=65_534)
    ap.add_argument("--bytes", nargs="+", type=int, required=True)
    ap.add_argument("--check-sha", default="", help="BYTES=SHA256 of a table already in use; built first")
    ap.add_argument("--min-free-gb", type=float, default=150.0)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)

    dev, spoken = [], []
    for p in sorted(args.data.glob("*-dev.index.json")):
        dev += [r["text"] for r in json.loads(p.read_text(encoding="utf-8")) if r.get("text")]
    fps = build_ngram_fingerprints(dev)
    clean = lambda line: not (build_ngram_fingerprints([line]) & fps)
    for p in sorted(args.data.glob("*.index.json")):
        if p.name[: -len(".index.json")].endswith(("-dev", "-test")):
            continue
        spoken += [r["text"] for r in json.loads(p.read_text(encoding="utf-8")) if r.get("text") and clean(r["text"])]
    say(f"{len(dev)} dev references screened, {len(spoken)} spoken lines")
    tmp = Path(tempfile.mkdtemp(prefix=".tmp_c0_", dir=str(args.out)))
    try:
        extra = []
        for p in args.extra_text_gz:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                extra += [line for line in (raw.strip() for raw in f) if line and clean(line)]
        euro, meta = stream_europarl_fr_lines(fps, max_lines=args.europarl_max_lines, tmp_dir=tmp, min_free_gb=args.min_free_gb)
        say(f"{len(extra)} extra lines, {len(euro)} Europarl lines")
        more = []
        for p in args.lexical_text_gz:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                lines = f.read().split("\n")
            with ProcessPoolExecutor(8, initializer=_init, initargs=(fps,)) as pool:
                for part in pool.map(_acoustic, (lines[i:i + 50_000] for i in range(0, len(lines), 50_000))):
                    more += part
            say(f"{len(more)} of {len(lines)} further lines kept")
        corpus, arpa, counts, work = tmp / "corpus.txt", tmp / "c0.arpa", tmp / "counts.json", tmp / "work"
        corpus.write_text("\n".join(spoken * args.spoken_weight + extra + euro + more) + "\n", encoding="utf-8")
        with gzip.open(args.words, "rt", encoding="utf-8") as f:
            counts.write_text(json.dumps({w: int(c) for w, c in (line.rstrip("\n").split("\t") for line in f)}, ensure_ascii=False), encoding="utf-8")
        with corpus.open("rb") as fin, arpa.open("wb") as fout:
            subprocess.run([str(_find_lmplz()), "-o", "3", "-S", "2G", "--discount_fallback", "--prune", "0", "1", "2"], stdin=fin, stdout=fout, check=True, stderr=subprocess.DEVNULL)
        say("trigram model ready")
        table = [sys.executable, str(ROOT / "context/build_table.py")]
        subprocess.run([*table, "parse", str(arpa), str(args.words), str(counts), str(work), "--cap", str(args.cap)], check=True, stdout=subprocess.DEVNULL)
        arpa.unlink()
        subprocess.run([*table, "count", str(work), str(corpus)], check=True, stdout=subprocess.DEVNULL)
        say("pairs and triples counted")
        check_bytes, _, check_sha = args.check_sha.partition("=")
        sizes = sorted(args.bytes, key=lambda b: (str(b) != check_bytes, b))
        report = {"schema": "tiny-eco-fr-c0-sizes-v1", "europarl": meta, "spoken_lines": len(spoken), "extra_lines": len(extra), "further_lines": len(more), "tables": {}}
        for size in sizes:
            folder = args.out / f"c0_{size / 1e6:g}m"
            folder.mkdir(exist_ok=True)
            out = folder / "context_c0.bin"
            subprocess.run([*table, "make", str(work), str(out), str(size), "--power", "2"], check=True, stdout=subprocess.DEVNULL)
            sha = hashlib.sha256(out.read_bytes()).hexdigest()
            if str(size) == check_bytes and sha != check_sha:
                raise SystemExit(f"the {size} byte table is not the one in use ({sha}): corpus or order differ, nothing else built")
            ids = build_context_ids(args.words, out, folder / "context_c0_ids.u16le", class_table=None)
            report["tables"][folder.name] = {"sha256": sha, **json.loads(Path(f"{out}.json").read_text()), "ids_sha256": ids["sha256"]["context_ids_u16le"]}
            say(f"{folder.name}: {out.stat().st_size} bytes {sha[:12]}{' = table in use' if str(size) == check_bytes else ''}")
        (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
