#!/usr/bin/env python3
"""LOT G.3: metrics of the configuration that ships (lexical list ge25, frozen weights), from archived predictions.

  1. paired stratified bootstraps at an identical lexicon: FP16 vs INT8, then each smaller C0 vs 10 MB (former
     unstratified bootstrap shown next to it);
  2. per-domain and rare-word regressions;
  3. the same Bi-GRU stack recomputed in Python from the archived N-best, compared with JavaScript clip by clip.
No model inference. Gates are decided on unrounded values.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_common import attach_row_offsets, pair_by_clip, read_jsonl, rounded  # noqa: E402
from eval_p2_homophone_stack import BiGRUScorer  # noqa: E402
from eval_s2_bootstrap import align_words, paired_bootstrap, rare_and_next_word_stats, unstratified_macro_bootstrap  # noqa: E402
from tiny_eco.homophone_fr import HomophoneVocab, load_int8_binary  # noqa: E402
from tiny_eco.text_fr import acoustic_to_lexical  # noqa: E402

LEX = "_stack_lex_ge25"
WEIGHTS = {"w_hom": 0.0, "w_gen": 0.5, "w_fin": 0.3, "tau": 2.5, "min_word_count": 25}
ARMS = {"fp16_c0_10m": "fp16_js_c0_10m", "int8_c0_10m": "int8_js_c0_10m", "int8_c0_8m8": "int8_js_c0_8m8", "int8_c0_7m0": "int8_js_c0_7m0"}
# name: (A, B, limit on the upper 95% bound of the macro delta, or None, limit on the macro point value, or None)
PAIRS = {
    "int8_vs_fp16_c0_10m": ("fp16_c0_10m", "int8_c0_10m", None, 0.30),
    "c0_8m8_vs_10m_int8": ("int8_c0_10m", "int8_c0_8m8", 0.20, None),
    "c0_7m0_vs_10m_int8": ("int8_c0_10m", "int8_c0_7m0", 0.20, None),
}
DOMAIN_LIMIT = 0.50
RARE_COUNT = 200


def python_stack(scorer: BiGRUScorer, sys_data: dict, memo: dict) -> tuple[str, float]:
    """`applyHomophoneStack` (js/homophone_bigru.mjs) in Python: chosen text and margin over the second candidate."""
    entries, fin = [], sys_data["final_text"]
    for c in sys_data["candidates"]:
        if c["text"] not in [e[0] for e in entries]:
            entries.append((c["text"], float(c["score"]), c["text"] == fin))
    if not any(e[2] for e in entries):
        entries.append((fin, float(sys_data["candidates"][0]["score"]) if sys_data["candidates"] else 0.0, True))
    scores = []
    for text, beam, is_fin in entries:
        if text not in memo:
            memo[text] = scorer.score_sentence_features(text.split())
        hom, gen = memo[text]
        scores.append(beam + WEIGHTS["w_hom"] * hom + WEIGHTS["w_gen"] * gen + WEIGHTS["w_fin"] * is_fin)
    best = max(range(len(entries)), key=lambda i: (scores[i], -i))
    rest = [s for i, s in enumerate(scores) if i != best]
    words, _ = scorer.guarded_homophone_pass(entries[best][0].split(), tau=WEIGHTS["tau"], min_word_count=WEIGHTS["min_word_count"])
    return " ".join(words), scores[best] - max(rest) if rest else float("inf")


def word_changes(rows: list[dict], a: str, b: str, counts: dict[str, int]) -> dict:
    """Reference words right with A and wrong with B (lost), and the reverse (won)."""
    lost, won = [], []
    for r in rows:
        ref = r["ref_lexical"].split()
        ok = [[rw == hw for rw, hw in align_words(ref, r["preds"][s].split()) if rw is not None] for s in (a, b)]
        for w, x, y in zip(ref, *ok):
            if x != y:
                (lost if x else won).append((counts.get(w, 0), w))
    return {"lost": len(lost), "won": len(won), f"lost_under_{RARE_COUNT}": [w for c, w in sorted(lost) if c < RARE_COUNT],
            f"won_under_{RARE_COUNT}": [w for c, w in sorted(won) if c < RARE_COUNT]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="folder of lots_bc_per_clip.jsonl, audit_*_nbest.jsonl and lex/ge25.tsv.gz")
    ap.add_argument("--bigru", type=Path, required=True)
    ap.add_argument("--feats", type=Path, required=True, help="folder of the split indexes and mels")
    ap.add_argument("--lexicon", type=Path, help="default: WORK/lex/ge25.tsv.gz")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    lexicon = args.lexicon or args.work / "lex" / "ge25.tsv.gz"

    rows = attach_row_offsets(read_jsonl(args.work / "lots_bc_per_clip.jsonl"), args.feats, to_lexical=acoustic_to_lexical)
    for r in rows:
        r["preds"] = {k: r["preds"][v + LEX] for k, v in ARMS.items()}
    with gzip.open(lexicon, "rt", encoding="utf-8") as f:
        counts = {w: int(c) for w, _, c in (ln.rstrip("\n").partition("\t") for ln in f)}

    comparisons = {}
    for name, (a, b, bound, point) in PAIRS.items():
        full = paired_bootstrap(rows, a, b, n_resamples=args.resamples, seed=args.seed)
        worst = max(full["by_split"], key=lambda s: full["by_split"][s]["delta_pp"])
        macro = full["macro"]
        ok = full["by_split"][worst]["delta_pp"] <= DOMAIN_LIMIT
        ok &= macro["ci95_pp"][1] <= bound if bound is not None else macro["delta_pp"] <= point
        comparisons[name] = {
            **rounded(full, 4), "former_unstratified_macro": unstratified_macro_bootstrap(rows, a, b, n_resamples=args.resamples, seed=args.seed),
            "worst_domain": worst, "gate": {"macro_ci95_high_max_pp": bound, "macro_delta_max_pp": point, "domain_delta_max_pp": DOMAIN_LIMIT, "pass": bool(ok)},
            "word_changes": word_changes(rows, a, b, counts),
        }
    splits = sorted({r["split"] for r in rows})
    common = {w for w, c in counts.items() if c >= RARE_COUNT}
    rare = {k: {"all": rare_and_next_word_stats(rows, k, common),
                **{s: rare_and_next_word_stats([r for r in rows if r["split"] == s], k, common) for s in splits}} for k in ARMS}

    model, words, suffixes, _ = load_int8_binary(args.bigru)
    scorer = BiGRUScorer(model, HomophoneVocab.from_deployed(words, suffixes, lexicon), torch.device("cpu"))
    memo: dict[str, tuple[float, float]] = {}
    parity = {}
    for k, key in ARMS.items():
        nb = attach_row_offsets(read_jsonl(args.work / f"audit_{key if k.startswith('fp16') else key.replace('_js', '')}_nbest.jsonl"), args.feats, to_lexical=acoustic_to_lexical)
        diffs, margins = [], []
        for js, n in pair_by_clip(rows, nb):
            text, margin = python_stack(scorer, n["systems"][key], memo)
            margins.append(margin)
            if text != js["preds"][k]:
                diffs.append({"split": js["split"], "id": js["id"], "row_offset": js["row_offset"], "js": js["preds"][k], "python": text, "rerank_margin": margin})
        parity[k] = {"clips": len(rows), "identical": len(rows) - len(diffs), "smallest_rerank_margin": min(margins), "differences": diffs}

    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report = {
        "schema": "tiny-eco-fr-lot-g-product-metrics-v1",
        "configuration": {"bigru": sha(args.bigru), "lexicon": {"sha256": sha(lexicon), "words": len(counts)}, "weights": WEIGHTS, "nbest": 8},
        "clips": len(rows), "comparisons": comparisons,
        "rare_words": {"definition": f"fewer than {RARE_COUNT} occurrences in the shipped lexical list", "systems": rare},
        "python_js_identity": parity,
        "limits": ["weights were chosen on these clips; the unbiased figure is the out-of-fold one",
                   "MLS has 3 speakers: its interval, and its share of the macro interval, are not reliable"],
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, c in comparisons.items():
        m, o = c["macro"], c["former_unstratified_macro"]
        print(f"{name:22s} {m['wer_a_pct']:.4f} -> {m['wer_b_pct']:.4f}  d={m['delta_pp']:+.4f} CI {m['ci95_pp']}  (former {o['ci95_low_pp']}, {o['ci95_high_pp']})  micro {c['micro']['delta_pp']:+.4f} {c['micro']['ci95_pp']}"
              f"  err {c['errors_a']}->{c['errors_b']}  worst {c['worst_domain']} {c['by_split'][c['worst_domain']]['delta_pp']:+.3f}  pass={c['gate']['pass']}  lost/won {c['word_changes']['lost']}/{c['word_changes']['won']}")
    for k, p in parity.items():
        print(k, "rare", rare[k]["all"]["rare_word_wer_pct"], rare[k]["all"]["rare_errors"], "/", rare[k]["all"]["rare_words"], " python=js", p["identical"], "/", p["clips"], "min margin", p["smallest_rerank_margin"])


if __name__ == "__main__":
    main()
