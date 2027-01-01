#!/usr/bin/env python3
"""Checks of the training data that need no model: duplicates, leaks towards dev, speaking rate, label characters.

  python scripts/audit_train_data.py --feats feats/s2_fr feats/s3_cv_fr --dev feats/s2_fr --out report.json
Only reads train and dev indexes; refuses any folder whose name contains "sealed" or "test".
"""
import argparse
import collections
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--feats", nargs="+", type=Path, required=True)
ap.add_argument("--dev", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
for d in [*a.feats, a.dev]:
    if re.search("sealed|test", d.name):
        raise SystemExit(f"{d}: evaluation data, not opened")

corpus = lambda name: re.sub(r"_(dev_?)?s?\d*$", "", name.replace("-dev", "")).removesuffix("_dev")
squash = lambda t: re.sub(r"[^a-zàâäçéèêëîïôöùûüÿœæ]", "", t)


def read(folder: Path, dev: bool) -> list[dict]:
    out = []
    for p in sorted(folder.glob("*.index.json")):
        name = p.name[: -len(".index.json")]
        if name.endswith("-test") or name.endswith("-dev") != dev:
            continue
        prov = folder / f"{name}.provenance.jsonl"
        extra = {r["id"]: r for r in map(json.loads, prov.read_text(encoding="utf-8").splitlines())} if prov.is_file() else {}
        for it in json.loads(p.read_text(encoding="utf-8")):
            e = extra.get(it["id"], {})
            out.append({"corpus": corpus(name), "id": str(it["id"]), "text": it["text"], "s": it["n"] / 100, "speed": it.get("speed", 1.0),
                        "spk": e.get("speaker_id"), "sha": e.get("audio_sha256"), "accent": e.get("accent")})
    return out


train = [r for f in a.feats for r in read(f, False)]
dev = read(a.dev, True)
groups = collections.defaultdict(list)
for r in train:
    groups[r["corpus"]].append(r)
texts = collections.Counter(squash(r["text"]) for r in train)
dev_texts, dev_ids = {squash(r["text"]) for r in dev if len(r["text"].split()) >= 5}, {(r["corpus"], r["id"]) for r in dev}
dev_spk, dev_sha = {r["spk"] for r in dev if r["spk"]}, {r["sha"] for r in dev if r["sha"]}
shas = collections.Counter(r["sha"] for r in train if r["sha"])
pct = lambda n, d: round(100 * n / max(1, d), 3)


def study(rows: list[dict]) -> dict:
    rate = sorted(len(squash(r["text"])) / r["s"] for r in rows)
    q = lambda p: round(rate[min(len(rate) - 1, int(p * len(rate)))], 2)
    spk = collections.Counter(r["spk"] for r in rows if r["spk"])
    seconds = collections.Counter()
    for r in rows:
        if r["spk"]:
            seconds[r["spk"]] += r["s"]
    hours = sum(r["s"] for r in rows) / 3600
    rep = [r for r in rows if texts[squash(r["text"])] > 1]
    return {
        "clips": len(rows), "hours": round(hours, 1), "empty_text": sum(not r["text"].strip() for r in rows),
        "duration_s": {k: round(sorted(r["s"] for r in rows)[int(p * (len(rows) - 1))], 1) for k, p in (("p1", .01), ("p50", .5), ("p99", .99), ("max", 1))},
        "letters_per_s": {"p0.1": q(.001), "p1": q(.01), "p50": q(.5), "p99": q(.99), "p99.9": q(.999)},
        "too_fast_over_24": sum(x > 24 for x in rate), "too_slow_under_4": sum(x < 4 for x in rate),
        "distinct_texts_pct": pct(len({squash(r["text"]) for r in rows}), len(rows)),
        "clips_whose_text_is_repeated_pct": pct(len(rep), len(rows)), "same_audio_twice": sum(shas[r["sha"]] > 1 for r in rows if r["sha"]),
        "speakers": len(spk), "share_of_10_largest_speakers_pct": pct(sum(x for _, x in seconds.most_common(10)), hours * 3600) if spk else None,
        "accents_known_pct": pct(sum(r["accent"] not in (None, "", "unknown") for r in rows), len(rows)) if spk else None,
        "digits_or_symbols": sum(bool(re.search(r"[^a-zàâäçéèêëîïôöùûüÿœæñáíóúãõåøß' \-]", r["text"])) for r in rows),
        "same_text_as_dev": sum(squash(r["text"]) in dev_texts for r in rows), "same_id_as_dev": sum((r["corpus"], r["id"]) in dev_ids for r in rows),
        "same_speaker_as_dev": sum(r["spk"] in dev_spk for r in rows if r["spk"]), "same_audio_as_dev": sum(r["sha"] in dev_sha for r in rows if r["sha"]),
    }


report = {"schema": "tiny-eco-fr-train-data-audit-v1", "folders": [f.name for f in a.feats], "clips": len(train), "hours": round(sum(r["s"] for r in train) / 3600, 1),
          "same_id_twice": sum(n - 1 for n in collections.Counter((r["corpus"], r["id"]) for r in train).values()),
          "most_repeated_texts": [n for _, n in texts.most_common(5)], "corpora": {k: study(v) for k, v in sorted(groups.items())}}
a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(report, indent=1, ensure_ascii=False))
