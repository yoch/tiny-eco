#!/usr/bin/env python3
"""Compare decoding configurations produced by eval_decode_sweep.mjs, on every development clip.

A variant is (configuration, lexicon, N-best size, calibration). Calibrations:
  none    the beam's reading alone            fixed   the weights in the model card today
  cv3     three weights (homophone score, sentence score, agreement with the beam's reading) + homophone threshold
  cv6     cv3 + corrections of the beam's own balance (acoustic, word count, unlisted words)
cv weights are chosen on the other speakers (5 folds by independent cluster) and every clip is scored with weights
that never saw its speaker or sentence, so a richer calibration is not favoured by construction.
Domains: VibraVox parts are merged into clean and noisy. Decisions use exact values; rounding is for display.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_common import StratifiedBootstrap, row_cluster, rounded  # noqa: E402
from eval_s2_bootstrap import align_words  # noqa: E402
from eval_fr_error_diag import fr_phonetic_key  # noqa: E402

FIXED = {"w": [0.0, 0.5, 0.3, 0.0, 0.0, 0.0], "tau": 2.5}
GRID = {0: [0, .1, .2, .3, .5], 1: [0, .1, .2, .3, .4, .5, .6, .8, 1.0], 2: [0, .15, .3, .5, .8, 1.2, 2.0],
        3: [-.3, -.2, -.1, 0, .1, .2, .4], 4: [-.6, -.3, -.15, 0, .15, .3, .6, 1.0], 5: [-2, -1, -.5, 0, .5, 1, 2]}


def domain(split: str) -> str:
    for d in ("vibravox_clean", "vibravox_noisy", "voxpopuli", "cv_fr", "mls", "fleurs"):
        if split.startswith(d):
            return d
    return split


def load(folder: str, name: str):
    rows = []
    for p in sorted(x for x in Path(folder).iterdir() if re.fullmatch(re.escape(name) + r"\.\d+\.jsonl\.gz", x.name)):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    rows.sort(key=lambda r: (r["split"], r["row_offset"]))
    return rows


class Table:
    """Candidates of one configuration and lexicon as padded arrays [clip, candidate]."""

    def __init__(self, rows, lexicon: str, k: int, taus: list[float]):
        # The beam's list cut at k, plus its own reading when it is not in it (as applyHomophoneStack does).
        cands = []
        for r in rows:
            c = [x for x in r["cands"] if not x.get("added")]
            kept = c[:k]
            if not any(x["f"] for x in kept):
                fin = next(x for x in r["cands"] if x["f"])
                kept = kept + [{**fin, "s": c[0]["s"] if c else 0.0, "p": c[0]["p"] if c else fin["p"]}]
            cands.append(kept)
        n, m = len(rows), max(map(len, cands))
        self.valid = np.zeros((n, m), bool)
        self.beam, self.x = np.zeros((n, m)), np.zeros((n, m, 6))
        self.err = np.zeros((n, m, 4), np.int32)
        self.fix = np.zeros((len(taus), n, m, 4), np.int32)
        for i, cs in enumerate(cands):
            for j, c in enumerate(cs):
                hom, gen, fixed = c["lex"][lexicon]
                self.valid[i, j], self.beam[i, j] = True, c["s"]
                self.x[i, j] = (hom, gen, c["f"], c["p"][0], c["p"][3], c["p"][4])
                self.err[i, j] = (*c["e"], c["c"])
                for t, v in enumerate(fixed):
                    self.fix[t, i, j] = v[1:] if v else self.err[i, j]
        self.beam[~self.valid] = -np.inf
        self.cands, self.taus, self.lexicon, self.rows = cands, taus, lexicon, rows
        self.edits = self.err[..., :3].sum(-1)
        self.fix_edits = self.fix[..., :3].sum(-1)
        self.idx = np.arange(n)

    def pick(self, w) -> np.ndarray:
        return (self.beam + self.x @ np.asarray(w, float)).argmax(1)

    def text(self, i: int, j: int, t: int | None) -> str:
        c = self.cands[i][j]
        v = c["lex"][self.lexicon][2][t] if t is not None else 0
        return v[0] if v else c["t"]


def objective(e: np.ndarray, words, dom) -> float:
    """Mean of macro and micro WER: neither the small nor the large domains decide alone."""
    per = np.bincount(dom, e) / np.bincount(dom, words)
    return 50 * per.mean() + 50 * e.sum() / words.sum()


def tune(tab: Table, sel, words, dom, free: list[int]):
    w, t, t0 = list(FIXED["w"]), tab.taus.index(FIXED["tau"]), None
    sub_b, sub_x, sub_e = tab.beam[sel], tab.x[sel], tab.fix_edits[:, sel]
    idx, wo, do = np.arange(len(sel)), words[sel], dom[sel]

    def value(w, t):
        return objective(sub_e[t, idx, (sub_b + sub_x @ np.asarray(w, float)).argmax(1)], wo, do)
    best = value(w, t)
    while t0 != (tuple(w), t):  # coordinate search until nothing improves
        t0 = (tuple(w), t)
        for i in free:
            base = sub_b + sub_x @ np.asarray([0 if j == i else v for j, v in enumerate(w)], float)
            for v in GRID[i]:
                got = objective(sub_e[t, idx, (base + sub_x[..., i] * v).argmax(1)], wo, do)
                if got < best - 1e-9:
                    best, w[i] = got, v
        for k in range(len(tab.taus)):
            got = value(w, k)
            if got < best - 1e-9:
                best, t = got, k
    return w, t, best


def run_config(job):
    folder, name, lexicons, ks, modes, taus = job
    rows = load(folder, name)
    words = np.array([len(r["ref_lexical"].split()) for r in rows])
    doms = [domain(r["split"]) for r in rows]
    names = sorted(set(doms))
    dom = np.array([names.index(d) for d in doms])
    clusters = [row_cluster(r) for r in rows]
    order = {c: i for i, c in enumerate(np.random.default_rng(7).permutation(sorted(set(clusters))))}
    fold = np.array([order[c] % 5 for c in clusters])
    out = []
    for lex in lexicons:
        for k in ks:
            if k > max(sum(not c.get("added") for c in r["cands"]) for r in rows):
                continue
            tab = Table(rows, lex, k, taus)
            oracle = np.where(tab.valid, tab.edits, 10**6).min(1)
            for mode in modes:
                chosen, weights = np.zeros(len(rows), int), []
                e = np.zeros((len(rows), 4), np.int32)
                tau = np.full(len(rows), -1)
                if mode == "none":
                    chosen = tab.x[..., 2].argmax(1)
                    e = tab.err[tab.idx, chosen]
                elif mode == "fixed":
                    chosen, tau[:] = tab.pick(FIXED["w"]), taus.index(FIXED["tau"])
                    e = tab.fix[tau[0], tab.idx, chosen]
                else:
                    free = [0, 1, 2] if mode == "cv3" else [0, 1, 2, 3, 4, 5]
                    for f in range(5):
                        w, t, _ = tune(tab, np.flatnonzero(fold != f), words, dom, free)
                        te = np.flatnonzero(fold == f)
                        chosen[te], tau[te] = tab.pick(w)[te], t
                        e[te] = tab.fix[t, te, chosen[te]]
                        weights.append([*w, taus[t]])
                    w, t, _ = tune(tab, tab.idx, words, dom, free)
                    weights.append([*w, taus[t]])  # last line: on all clips, the weights that would ship
                out.append({"key": f"{name}|{lex}|K{k}|{mode}", "e": e, "oracle": oracle, "weights": weights,
                            "texts": [tab.text(i, int(chosen[i]), int(tau[i]) if tau[i] >= 0 else None) for i in range(len(rows))],
                            "candidates": float(np.mean([len(c) for c in tab.cands]))})
    meta = [{k: r[k] for k in ("split", "id", "row_offset", "speaker_id", "ref_lexical")} for r in rows]
    return name, meta, out


def word_detail(job):
    key, meta, texts, counts = job
    hom = rare = rare_n = 0
    unseen = unseen_n = 0
    for r, t in zip(meta, texts):
        for rw, hw in align_words(r["ref_lexical"].split(), t.split()):
            if rw is None:
                continue
            bad = rw != hw
            hom += bool(bad and hw and fr_phonetic_key(rw) == fr_phonetic_key(hw))
            c = counts.get(rw, 0)
            if c < 200:
                rare, rare_n = rare + bad, rare_n + 1
            if c < 5:
                unseen, unseen_n = unseen + bad, unseen_n + 1
    return key, {"homophone_errors": hom, "rare_errors": rare, "rare_words": rare_n, "very_rare_errors": unseen, "very_rare_words": unseen_n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--configs", nargs="*", help="default: all")
    ap.add_argument("--lexicons", nargs="*", help="default: all")
    ap.add_argument("--k", nargs="*", type=int, default=[8, 16, 32])
    ap.add_argument("--modes", nargs="*", default=["none", "fixed", "cv3", "cv6"])
    ap.add_argument("--reference", required=True, help="variant key the others are compared with, e.g. 'c0_10m|ge25|K8|fixed'")
    ap.add_argument("--detail", nargs="*", default=[], help="variant keys whose words are studied (homophones, rare words)")
    ap.add_argument("--counts", type=Path, help="word<TAB>count list for the rare words (the full lexical list)")
    ap.add_argument("--resamples", type=int, default=5000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    plan = json.loads((a.folder / "configs.json").read_text())
    configs = a.configs or list(plan["configs"])
    jobs = [(str(a.folder), c, a.lexicons or list(plan["lexicons"]), a.k, a.modes, plan["taus"]) for c in configs]
    with ProcessPoolExecutor(min(6, len(jobs))) as pool:
        done = list(pool.map(run_config, jobs))
    meta = done[0][1]
    if any(m != meta for _, m, _ in done):
        raise SystemExit("the configurations do not cover the same clips")
    variants = {v["key"]: v for _, _, vs in done for v in vs}
    recs = [{**r, "split": domain(r["split"])} for r in meta]
    words = np.array([len(r["ref_lexical"].split()) for r in meta])
    chars = np.array([len(r["ref_lexical"]) for r in meta])
    boot = StratifiedBootstrap(recs, words.tolist(), n_resamples=a.resamples)
    ref = variants[a.reference]["e"][:, :3].sum(1)
    result = {}
    for key, v in variants.items():
        c = boot.compare(ref, v["e"][:, :3].sum(1))
        orc = boot.compare(ref, v["oracle"])
        result[key] = {"macro_wer": c["macro"]["wer_b_pct"], "micro_wer": c["micro"]["wer_b_pct"], "cer": float(100 * v["e"][:, 3].sum() / chars.sum()),
                       "errors": c["errors_b"], "sub_del_ins": v["e"][:, :3].sum(0).tolist(),
                       "d_macro": c["macro"]["delta_pp"], "d_macro_ci": c["macro"]["ci95_pp"], "d_micro": c["micro"]["delta_pp"], "d_micro_ci": c["micro"]["ci95_pp"],
                       "by_domain": {s: x["wer_b_pct"] for s, x in c["by_split"].items()}, "oracle_macro": orc["macro"]["wer_b_pct"], "oracle_micro": orc["micro"]["wer_b_pct"],
                       "candidates": v["candidates"], "weights": v["weights"]}
    if a.detail:
        with gzip.open(a.counts, "rt", encoding="utf-8") as f:
            counts = {w: int(c) for w, c in (line.rstrip("\n").split("\t") for line in f)}
        with ProcessPoolExecutor(6) as pool:
            for key, d in pool.map(word_detail, [(k, meta, variants[k]["texts"], counts) for k in a.detail]):
                result[key] |= d
    a.out.write_text(json.dumps(rounded({"schema": "tiny-eco-fr-decode-sweep-v1", "clips": len(meta), "words": int(words.sum()), "reference": a.reference,
                                         "weight_order": ["homophone", "sentence", "beam_reading", "acoustic", "words", "unlisted", "tau"],
                                         "bootstrap": boot.describe(), "variants": result}), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(meta)} clips, {words.sum()} words, reference {a.reference}, {time.time() - t0:.0f} s")
    for key, r in sorted(result.items(), key=lambda x: x[1]["macro_wer"] + x[1]["micro_wer"]):
        extra = f" hom {r['homophone_errors']} rare {r['rare_errors']}/{r['rare_words']} <5 {r['very_rare_errors']}/{r['very_rare_words']}" if "rare_errors" in r else ""
        print(f"{key:44s} {r['macro_wer']:.3f} {r['micro_wer']:.3f} cer {r['cer']:.3f} | dM {r['d_macro']:+.3f} ({r['d_macro_ci'][0]:+.3f};{r['d_macro_ci'][1]:+.3f}) dm {r['d_micro']:+.3f} ({r['d_micro_ci'][0]:+.3f};{r['d_micro_ci'][1]:+.3f}) | SDI {r['sub_del_ins']} | oracle {r['oracle_macro']:.2f}{extra}")


if __name__ == "__main__":
    main()
