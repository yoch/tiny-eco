"""Does the text behind the word-context table share word runs with the public test sets?  Counts only.

  .venv/bin/python screen_sources.py [--lang en|fr] PCM_FOLDER OUT.json TEXT [TEXT ...]

PCM_FOLDER holds the test manifests (TAG.json, rows with "text"). Each TEXT is one source of the table's n-gram, one
utterance per line. A line is flagged when it shares a run of 8 words with a reference of a set.
Nothing but counts is printed or saved."""
import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tiny_eco.text_fr import acoustic_to_lexical

N = 8
KEEP_EN = re.compile(r"[^a-z' ]+")
KEEP_FR = re.compile(r"[^a-zàâæçéèêëîïôœùûüÿ' ]+")
RUNS = {}
SETS = []
LANG = "en"


def clean(text, lang="en"):
    t = unicodedata.normalize("NFC", text).lower()
    if lang == "fr":
        t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")
        cleaned = " ".join(KEEP_FR.sub(" ", t).split())
        # Canonicalize French clitics so prepared acoustic ("l' école") and raw ("l’école") match identically.
        return acoustic_to_lexical(cleaned).upper().split()
    return KEEP_EN.sub(" ", t).upper().split()


def _init_worker(runs, sets, lang):
    global RUNS, SETS, LANG
    RUNS = runs
    SETS = sets
    LANG = lang


def scan(job):
    path, start, end = job
    lines = flagged_any = 0
    per_set, found = Counter(), set()
    with open(path, "rb") as f:
        f.seek(start)
        if start:
            f.readline()
        while f.tell() < end:
            raw = f.readline()
            if not raw:
                break
            lines += 1
            w = clean(raw.decode("utf8", "replace"), lang=LANG)
            hit = 0
            for i in range(len(w) - N + 1):
                key = " ".join(w[i:i + N])
                m = RUNS.get(key)
                if m:
                    hit |= m
                    found.add(key)
            if hit:
                flagged_any += 1
                for b in range(len(SETS)):
                    if hit >> b & 1:
                        per_set[SETS[b]] += 1
    return lines, flagged_any, dict(per_set), found


def main():
    global RUNS, SETS, LANG
    ap = argparse.ArgumentParser(description="Screen text sources for 8-word overlaps against reference manifests.")
    ap.add_argument("--lang", choices=["en", "fr"], default="en")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("pcm", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("texts", nargs="+", type=Path)
    args = ap.parse_args()

    LANG = args.lang
    SETS = sorted({p.stem.split("--")[0] for p in args.pcm.glob("*.json")})
    RUNS = {}
    ref_runs = Counter()
    for p in sorted(args.pcm.glob("*.json")):
        bit = 1 << SETS.index(p.stem.split("--")[0])
        for row in json.loads(p.read_bytes()):
            w = clean(row.get("text") or "", lang=LANG)
            for i in range(len(w) - N + 1):
                key = " ".join(w[i:i + N])
                RUNS[key] = RUNS.get(key, 0) | bit
    for key, m in RUNS.items():
        for b in range(len(SETS)):
            if m >> b & 1:
                ref_runs[SETS[b]] += 1
    report = dict(lang=LANG, run_length=N, sets=SETS, distinct_reference_runs=dict(ref_runs), sources={})
    print("reference runs", dict(ref_runs), flush=True)
    for text in args.texts:
        size = os.path.getsize(text)
        parts = 16 if size > 65536 else 1
        jobs = [(str(text), size * k // parts, size * (k + 1) // parts) for k in range(parts)]
        if args.workers <= 1 or len(jobs) == 1:
            got = [scan(j) for j in jobs]
        else:
            with Pool(args.workers, initializer=_init_worker, initargs=(RUNS, SETS, LANG)) as pool:
                got = pool.map(scan, jobs)
        lines = sum(g[0] for g in got)
        per = Counter()
        found = set()
        for g in got:
            per.update(g[2])
            found |= g[3]
        matched = Counter()
        for key in found:
            for b in range(len(SETS)):
                if RUNS[key] >> b & 1:
                    matched[SETS[b]] += 1
        report["sources"][text.name] = dict(
            lines=lines,
            lines_sharing_a_run=sum(g[1] for g in got),
            lines_by_set=dict(per),
            reference_runs_found=dict(matched),
        )
        print(text.name, report["sources"][text.name], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print("SCREENDONE")


if __name__ == "__main__":
    main()
