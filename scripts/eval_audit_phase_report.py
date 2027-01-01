#!/usr/bin/env python3
"""LOT E report: paired analysis of the 0..150 ms leading-shift study produced by eval_audit_phase.mjs.

For every (graph, fill, decoder) and shift: WER macro/micro, paired delta vs 0 ms, word churn, words fixed/broken,
errors on the first/last two reference words vs the interior. Canonical-cluster bootstrap with ONE shared set of
resamples, so the 95% bands below are also simultaneous over the 15 shifts (max-|t|). The phase question itself is a
single contrast per class: mean WER of the shifts with a given (shift mod 40 ms) minus the mean over all phases,
computed inside complete 40 ms blocks so that the amount of added lead-in does not confound it.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_s2_bootstrap import align_words, canonical_cluster_key  # noqa: E402

EDGE = 2


def zone_errors(ref: list[str], hyp: list[str]) -> tuple[np.ndarray, list[bool]]:
    """Errors [start, interior, end] and a per-reference-word correct flag. An insertion counts where it occurs."""
    n = len(ref)
    zone = lambda i: 0 if i < EDGE else (2 if i >= n - EDGE else 1)
    err = np.zeros(3)
    ok: list[bool] = []
    for rw, hw in align_words(ref, hyp):
        if rw is None:
            err[zone(min(len(ok), n - 1))] += 1
            continue
        ok.append(rw == hw)
        err[zone(len(ok) - 1)] += rw != hw
    return err, ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--resamples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = [json.loads(ln) for p in args.inputs for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in rows:
        r["i"] = f"{r['split']}|{r['id']}|{r['row_offset']}"  # stable across runs on different clip subsets
    clips = {r["i"]: r for r in rows}
    ids = sorted(clips)
    splits = sorted({r["split"] for r in clips.values()})
    ref = {i: clips[i]["ref_lexical"].split() for i in ids}
    words = np.array([len(ref[i]) for i in ids], float)
    sp = np.array([splits.index(clips[i]["split"]) for i in ids])
    ckeys = [canonical_cluster_key(clips[i]["split"], clips[i]["speaker_id"], str(clips[i]["id"]), clips[i]["row_offset"]) for i in ids]
    cnames = sorted(set(ckeys))
    cl = np.array([cnames.index(k) for k in ckeys])
    C, S = len(cnames), len(splits)

    def by_cluster(v: np.ndarray) -> np.ndarray:
        m = np.zeros((C, S))
        np.add.at(m, (cl, sp), v)
        return m

    rng = np.random.default_rng(args.seed)
    weights = rng.multinomial(C, np.full(C, 1 / C), size=args.resamples).astype(float)
    W = by_cluster(words)
    Wb = weights @ W

    def macro(v: np.ndarray) -> float:
        return float(np.mean(100 * by_cluster(v).sum(0) / W.sum(0)))

    def macro_boot(v: np.ndarray) -> np.ndarray:
        valid = Wb > 0
        return np.where(valid, 100 * (weights @ by_cluster(v)) / np.maximum(Wb, 1), 0).sum(1) / valid.sum(1)

    hyps: dict[tuple, dict[str, str]] = defaultdict(dict)
    all_fills = sorted({r["fill"] for r in rows if r["shift_ms"]})
    for r in rows:
        for dec in ("greedy", "stack"):
            fills = all_fills if r["shift_ms"] == 0 else (r["fill"],)  # 0 ms has no lead-in: shared baseline
            for fill in fills:
                hyps[(r["domain"], r["graph"], fill, dec, r["shift_ms"])][r["i"]] = r[dec]

    memo: dict[tuple[str, str], tuple] = {}
    def scored(i: str, h: str):
        if (i, h) not in memo:
            memo[(i, h)] = zone_errors(ref[i], h.split())
        return memo[(i, h)]

    zone_words = np.array([[min(EDGE, len(ref[i])), max(0, len(ref[i]) - 2 * EDGE), max(0, min(EDGE, len(ref[i]) - EDGE))] for i in ids], float)
    series = {}
    for cond in sorted({k[:4] for k in hyps}):
        shifts = sorted(k[4] for k in hyps if k[:4] == cond)
        if shifts[0] != 0:
            raise SystemExit(f"{cond}: no 0 ms baseline")
        for s in shifts:
            if sorted(hyps[cond + (s,)]) != ids:
                raise SystemExit(f"{cond} {s} ms: incomplete clips")
        E = {s: np.stack([scored(i, hyps[cond + (s,)][i])[0] for i in ids]) for s in shifts}  # clips x zones
        tot = {s: E[s].sum(1) for s in shifts}
        boot = {s: macro_boot(tot[s]) for s in shifts}
        points, devs = [], []
        for s in shifts:
            diff = tot[s] - tot[0]
            fixed = broken = churn = 0
            for i in ids:
                h0, hs = hyps[cond + (0,)][i], hyps[cond + (s,)][i]
                if h0 == hs:
                    continue
                ok0, oks = scored(i, h0)[1], scored(i, hs)[1]
                fixed += sum(b and not a for a, b in zip(ok0, oks))
                broken += sum(a and not b for a, b in zip(ok0, oks))
                churn += sum(a != b for a, b in align_words(h0.split(), hs.split()))
            db = boot[s] - boot[0]
            d = macro(tot[s]) - macro(tot[0])
            if s:
                devs.append(np.abs(db - d) / max(db.std(), 1e-9))
            zw = zone_words.sum(0)
            zd = (E[s] - E[0]).sum(0)
            points.append({
                "shift_ms": s, "macro_wer_pct": round(macro(tot[s]), 3), "micro_wer_pct": round(100 * tot[s].sum() / words.sum(), 3),
                "delta_macro_pp": round(d, 3), "delta_micro_pp": round(100 * diff.sum() / words.sum(), 3),
                "ci95_macro_pp": [round(float(x), 3) for x in np.percentile(db, [2.5, 97.5])], "_sd": float(db.std()),
                "churn_pct": round(100 * churn / max(1, sum(len(hyps[cond + (0,)][i].split()) for i in ids)), 2),
                "ref_words_fixed": int(fixed), "ref_words_broken": int(broken),
                "clips_better": int((diff < 0).sum()), "clips_worse": int((diff > 0).sum()),
                "wer_by_zone_pct": {k: round(float(100 * E[s][:, j].sum() / zw[j]), 3) for j, k in enumerate(("first2", "interior", "last2"))},
                "delta_errors_by_zone": {k: int(zd[j]) for j, k in enumerate(("first2", "interior", "last2"))},
            })
        crit = float(np.percentile(np.max(np.stack(devs), 0), 95)) if devs else None
        for p in points:
            sd = p.pop("_sd")
            if p["shift_ms"]:
                p["simultaneous_ci95_macro_pp"] = [round(p["delta_macro_pp"] - crit * sd, 3), round(p["delta_macro_pp"] + crit * sd, 3)]
                p["significant_simultaneous"] = abs(p["delta_macro_pp"]) > crit * sd
        entry = {"points": points, "simultaneous_critical_t": round(crit, 3) if crit else None,
                 "macro_range_pp": round(max(p["macro_wer_pct"] for p in points) - min(p["macro_wer_pct"] for p in points), 3)}
        for period in (40, 80):
            n = period // 10
            blocks = [b for b in range(0, 160, period) if all(b + 10 * q in tot for q in range(n))]
            if not blocks:
                continue
            level = np.mean([macro(tot[b + 10 * q]) for b in blocks for q in range(n)])
            level_b = np.mean([boot[b + 10 * q] for b in blocks for q in range(n)], axis=0)
            classes, cdev = [], []
            for q in range(n):
                est = float(np.mean([macro(tot[b + 10 * q]) for b in blocks]) - level)
                bt = np.mean([boot[b + 10 * q] for b in blocks], axis=0) - level_b
                cdev.append(np.abs(bt - est) / max(bt.std(), 1e-9))
                classes.append({"phase_ms": 10 * q, "effect_macro_pp": round(est, 3),
                                "ci95_pp": [round(float(x), 3) for x in np.percentile(bt, [2.5, 97.5])], "_sd": float(bt.std()),
                                "per_block_pp": [round(macro(tot[b + 10 * q]) - float(np.mean([macro(tot[b + 10 * r]) for r in range(n)])), 3) for b in blocks]})
            c = float(np.percentile(np.max(np.stack(cdev), 0), 95))
            for k in classes:
                k["significant_simultaneous"] = abs(k["effect_macro_pp"]) > c * k.pop("_sd")
            entry[f"phase_mod_{period}ms"] = classes
        series["/".join(cond)] = entry

    def contrast(a: tuple, b: tuple) -> list[dict]:
        """Does the shift cost more in `a` than in `b`? (difference of paired deltas)"""
        out = []
        for s in sorted(k[4] for k in hyps if k[:4] == a):
            if not s or b + (s,) not in hyps:
                continue
            e = lambda c, t: np.array([scored(i, hyps[c + (t,)][i])[0].sum() for i in ids])
            v = (e(a, s) - e(a, 0)) - (e(b, s) - e(b, 0))
            lo, hi = np.percentile(macro_boot(v), [2.5, 97.5])
            out.append({"shift_ms": s, "extra_delta_macro_pp": round(macro(v), 3), "ci95_pp": [round(float(lo), 3), round(float(hi), 3)]})
        return out

    conds = {k[:4] for k in hyps}
    pairs = {
        "int8_minus_fp16": [((d, "int8", f, x), (d, "fp16", f, x)) for d, g, f, x in conds if g == "int8"],
        "stack_minus_greedy": [((d, g, f, "stack"), (d, g, f, "greedy")) for d, g, f, x in conds if x == "stack"],
        "zero_minus_background": [((d, g, "zero", x), (d, g, "bg", x)) for d, g, f, x in conds if f == "zero"],
        "wave_minus_mel": [(("wave", g, f, x), ("mel", g, f, x)) for d, g, f, x in conds if d == "wave"],
    }
    interactions = {}
    for name, prs in pairs.items():
        for x, y in sorted(prs):
            if x in conds and y in conds:
                c = contrast(x, y)
                interactions[f"{name}: {'/'.join(x)}"] = {
                    "mean_extra_delta_pp": round(float(np.mean([p["extra_delta_macro_pp"] for p in c])), 3),
                    "shifts_with_ci_excluding_0": sum(p["ci95_pp"][0] > 0 or p["ci95_pp"][1] < 0 for p in c), "by_shift": c}

    report = {"schema": "tiny-eco-fr-audit-lot-e-phase-v1", "clips": len(ids), "clusters": C, "words": int(words.sum()),
              "splits": {s: int((sp == j).sum()) for j, s in enumerate(splits)}, "resamples": args.resamples, "edge_words": EDGE,
              "series": series, "interactions": interactions}
    wave = [r for r in rows if r["domain"] == "wave"]
    if wave:
        mel = {(r["graph"], r["fill"], r["shift_ms"], r["i"]): r for r in rows if r["domain"] == "mel"}
        pair = [(r, mel[(r["graph"], r["fill"], r["shift_ms"], r["i"])]) for r in wave if r["shift_ms"]]
        report["wave_vs_mel"] = {
            "pairs": len(pair), "same_frame_count": sum(r["same_frames"] for r, _ in pair),
            "max_original_frames_changed": max(r["frames_changed"] for r, _ in pair),
            "max_mel_diff_beyond_junction": max(r["max_inner_mel_diff"] for r, _ in pair),
            "identical_greedy": sum(r["greedy"] == m["greedy"] for r, m in pair), "identical_stack": sum(r["stack"] == m["stack"] for r, m in pair)}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for k, v in series.items():
        print(f"{k:28s} range={v['macro_range_pp']:.3f}  " + " ".join(f"{p['shift_ms']}:{p['delta_macro_pp']:+.2f}{'*' if p.get('significant_simultaneous') else ''}" for p in v["points"][1:]))


if __name__ == "__main__":
    main()
