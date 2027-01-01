#!/usr/bin/env python3
"""S2 paired cluster bootstrap (95% CI), rare-word & next-word-after-rare WER analysis.

Implements Cahier des charges Section 5 & Section 7 evaluation rigor:
  - Paired cluster bootstrap (clustered by speaker_id / recording_id if present, else clip_id)
    with B=2000 seeded resamples reporting exact delta_pp, 95% CI [low, high], and two-sided p-value.
  - Global micro & macro lexical WER + CER across splits.
  - Rare-word WER and next-word-after-rare WER using optimal Levenshtein word alignment
    (tagging rare reference words as words outside the top `--rare-rank-cutoff` or with count <= `--rare-max-count`
    in the training lexicon `words.tsv.gz`, or outside an explicit table list).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tiny_eco.scoring_fr import edit_counts


def align_words(ref: list[str], hyp: list[str]) -> list[tuple[str | None, str | None]]:
    """Optimal Levenshtein alignment returning (ref_word_or_None, hyp_word_or_None) pairs."""
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    bt = [[0] * (n + 1) for _ in range(m + 1)]  # 0=diag, 1=del(ref), 2=ins(hyp)
    for i in range(1, m + 1):
        dp[i][0] = i
        bt[i][0] = 1
    for j in range(1, n + 1):
        dp[0][j] = j
        bt[0][j] = 2
    for i in range(1, m + 1):
        ri = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            d_sub = dp[i - 1][j - 1] + cost
            d_del = dp[i - 1][j] + 1
            d_ins = dp[i][j - 1] + 1
            best = d_sub
            op = 0
            if d_del < best:
                best, op = d_del, 1
            if d_ins < best:
                best, op = d_ins, 2
            dp[i][j] = best
            bt[i][j] = op

    aligned: list[tuple[str | None, str | None]] = []
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i][j]
        if i > 0 and j > 0 and op == 0:
            aligned.append((ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or op == 1):
            aligned.append((ref[i - 1], None))
            i -= 1
        else:
            aligned.append((None, hyp[j - 1]))
            j -= 1
    aligned.reverse()
    return aligned


def _is_word_common(lexical_word: str, common_words: set[str]) -> bool:
    """Check if a lexical French word (e.g. `l'été`, `qu'il`, `aujourd'hui`) is common against an acoustic lexicon.

    Handles French elided clitics (`l'été` -> `l'` + `été`) so frequent cliticized words are not falsely tagged rare,
    while clitic + rare stem (`l'ornithorynque` -> `l'` + `ornithorynque`) IS accurately tagged rare.
    """
    if lexical_word in common_words:
        return True
    if "'" in lexical_word:
        parts = lexical_word.split("'")
        # Split all leading clitics (`c'`, `qu'`, `l'`, `d'`, `s'`, `n'`, `m'`, `t'`, `j'`) + final stem
        if len(parts) >= 2 and all(parts):
            acoustic_parts = [p + "'" for p in parts[:-1]] + [parts[-1]]
            return all(ap in common_words for ap in acoustic_parts)
    return False


def rare_and_next_word_stats(
    records: list[dict],
    system_name: str,
    common_words: set[str],
) -> dict:
    """Measure WER on rare reference words (not in `common_words`) and on the immediately following reference word."""
    rare_err = rare_tot = 0
    next_err = next_tot = 0
    for idx, rec in enumerate(records):
        preds = rec.get("preds")
        if not isinstance(preds, dict) or system_name not in preds:
            raise KeyError(f"Record {idx} (id={rec.get('id')!r}) missing required prediction key {system_name!r}")
        ref = (rec.get("ref_lexical") or "").split()
        hyp = (preds[system_name] or "").split()
        if not ref:
            continue
        aligned = align_words(ref, hyp)
        prev_was_rare = False
        for rw, hw in aligned:
            if rw is None:
                continue  # insertion does not advance ref position
            is_err = 0 if rw == hw else 1
            is_rare = not _is_word_common(rw, common_words)
            if is_rare:
                rare_tot += 1
                rare_err += is_err
            if prev_was_rare:
                next_tot += 1
                next_err += is_err
            prev_was_rare = is_rare
    return {
        "rare_word_wer_pct": round(100.0 * rare_err / max(1, rare_tot), 3),
        "rare_errors": rare_err,
        "rare_words": rare_tot,
        "next_after_rare_wer_pct": round(100.0 * next_err / max(1, next_tot), 3),
        "next_errors": next_err,
        "next_words": next_tot,
    }


def canonical_cluster_key(split: str, speaker_id: str | None, clip_id: str, row_offset: int | None = None) -> str:
    """Canonical speaker/document cluster key aligning clean/noisy VibraVox speakers across splits."""
    cid = str(clip_id)
    if speaker_id:
        return f"{split}:spk:{speaker_id}"
    if split.startswith("vibravox_"):
        spk = cid.rsplit("_", 1)[0] if "_" in cid else cid
        return f"vibravox_shared_spk:{spk}"
    if split.startswith("mls"):
        spk = cid.split("_", 1)[0] if "_" in cid else cid
        return f"mls_spk:{spk}"
    if split.startswith("voxpopuli"):
        sess = cid.split("_", 1)[0] if "_" in cid else cid
        return f"vox_sess:{sess}"
    if split.startswith("fleurs"):
        return f"fleurs_sent:{cid}"
    return f"{split}:off_{row_offset}" if row_offset is not None else f"{split}:clip:{cid}"


def paired_cluster_bootstrap(
    records: list[dict],
    sys_a: str,
    sys_b: str,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Compute paired cluster bootstrap 95% CI for micro WER(sys_b) - WER(sys_a) in percentage points.

    Negative delta_pp means `sys_b` improves (reduces WER) over `sys_a`.
    Groups clips by canonical speaker/session/sentence cluster (merging VibraVox clean & noisy speakers).
    """
    clusters: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # [err_a, err_b, words]
    for idx, rec in enumerate(records):
        preds = rec.get("preds")
        if not isinstance(preds, dict) or sys_a not in preds or sys_b not in preds:
            raise KeyError(
                f"Record {idx} (id={rec.get('id')!r}) missing required comparison key(s): "
                f"need {sys_a!r} and {sys_b!r}, got {sorted(preds) if isinstance(preds, dict) else type(preds).__name__}"
            )
        ref = (rec.get("ref_lexical") or "").split()
        if not ref:
            continue
        ha = (preds[sys_a] or "").split()
        hb = (preds[sys_b] or "").split()
        ea = edit_counts(ref, ha).errors
        eb = edit_counts(ref, hb).errors
        key = canonical_cluster_key(str(rec.get("split", "")), rec.get("speaker_id"), str(rec.get("id", "")), rec.get("row_offset"))
        c = clusters[key]
        c[0] += ea
        c[1] += eb
        c[2] += len(ref)

    if not clusters:
        raise ValueError("No valid records for paired bootstrap")

    arr = np.array(list(clusters.values()), dtype=np.float64)  # (C, 3)
    tot_a, tot_b, tot_w = arr.sum(axis=0)
    wer_a = 100.0 * tot_a / tot_w
    wer_b = 100.0 * tot_b / tot_w
    obs_delta = wer_b - wer_a

    rng = np.random.default_rng(seed)
    c_count = len(arr)
    idx = rng.integers(0, c_count, size=(n_resamples, c_count))
    sampled = arr[idx].sum(axis=1)  # (B, 3)
    deltas = 100.0 * (sampled[:, 1] - sampled[:, 0]) / np.maximum(sampled[:, 2], 1.0)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # Two-sided sign-flip / percentile p-value against H0: delta == 0
    p_le = float(np.mean(deltas <= 0.0))
    p_ge = float(np.mean(deltas >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "sys_a": sys_a,
        "sys_b": sys_b,
        "wer_a_pct": round(float(wer_a), 3),
        "wer_b_pct": round(float(wer_b), 3),
        "delta_pp": round(float(obs_delta), 3),
        "ci95_low_pp": round(float(lo), 3),
        "ci95_high_pp": round(float(hi), 3),
        "two_sided_p": round(float(p_two_sided), 4),
        "significant_95": bool(lo > 0.0 or hi < 0.0),
        "clusters": c_count,
        "clips": len(records),
        "words": int(tot_w),
        "resamples": n_resamples,
        "seed": seed,
    }


def paired_macro_cluster_bootstrap(
    records: list[dict],
    sys_a: str,
    sys_b: str,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired cluster bootstrap 95% CI for MACRO WER(sys_b) - MACRO WER(sys_a) across all splits.

    Each canonical cluster (e.g. a shared VibraVox clean+noisy speaker) carries its per-split
    (err_a, err_b, words) vector so clean & noisy recordings of the same speaker are ALWAYS
    resampled together.
    """
    splits = sorted({str(r["split"]) for r in records})
    sp_idx = {s: i for i, s in enumerate(splits)}
    S = len(splits)
    clusters: dict[str, np.ndarray] = {}
    for rec in records:
        ref = (rec.get("ref_lexical") or "").split()
        if not ref:
            continue
        ea = edit_counts(ref, (rec["preds"][sys_a] or "").split()).errors
        eb = edit_counts(ref, (rec["preds"][sys_b] or "").split()).errors
        key = canonical_cluster_key(str(rec.get("split", "")), rec.get("speaker_id"), str(rec.get("id", "")), rec.get("row_offset"))
        if key not in clusters:
            clusters[key] = np.zeros((S, 3), dtype=np.float64)
        si = sp_idx[str(rec["split"])]
        clusters[key][si, 0] += ea
        clusters[key][si, 1] += eb
        clusters[key][si, 2] += len(ref)

    arr = np.stack(list(clusters.values()), axis=0)  # (C, S, 3)
    tot = arr.sum(axis=0)  # (S, 3)
    obs_a = float(np.mean(100.0 * tot[:, 0] / np.maximum(tot[:, 2], 1.0)))
    obs_b = float(np.mean(100.0 * tot[:, 1] / np.maximum(tot[:, 2], 1.0)))
    obs_delta = obs_b - obs_a

    rng = np.random.default_rng(seed)
    c_count = len(arr)
    deltas = np.empty(n_resamples, dtype=np.float64)
    # Chunked resampling to keep peak RAM tiny
    chunk = 250
    for start in range(0, n_resamples, chunk):
        end = min(n_resamples, start + chunk)
        idx = rng.integers(0, c_count, size=(end - start, c_count))
        sampled = arr[idx].sum(axis=1)  # (B, S, 3)
        w = np.maximum(sampled[:, :, 2], 1.0)
        da = 100.0 * sampled[:, :, 0] / w
        db = 100.0 * sampled[:, :, 1] / w
        # If a small split (e.g. 3 MLS clusters) got 0 weight in a draw, skip those empty entries via mask
        valid = sampled[:, :, 2] > 0
        diff = np.where(valid, db - da, 0.0)
        deltas[start:end] = diff.sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_le = float(np.mean(deltas <= 0.0))
    p_ge = float(np.mean(deltas >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "sys_a": sys_a,
        "sys_b": sys_b,
        "macro_wer_a_pct": round(obs_a, 3),
        "macro_wer_b_pct": round(obs_b, 3),
        "delta_macro_pp": round(obs_delta, 3),
        "ci95_low_pp": round(float(lo), 3),
        "ci95_high_pp": round(float(hi), 3),
        "two_sided_p": round(float(p_two_sided), 4),
        "significant_95": bool(lo > 0.0 or hi < 0.0),
        "clusters": c_count,
        "splits": S,
        "resamples": n_resamples,
        "seed": seed,
    }


def load_common_words(words_path: Path, *, max_rank: int | None = None, min_count: int = 5) -> set[str]:
    raw = gzip.open(words_path, "rt", encoding="utf-8").read() if words_path.suffix == ".gz" else words_path.read_text(encoding="utf-8")
    common: set[str] = set()
    for rank, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split("\t")
        w = parts[0].strip()
        cnt = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
        if max_rank is not None and rank > max_rank:
            break
        if cnt >= min_count:
            common.add(w)
    return common


def main():
    ap = argparse.ArgumentParser(description="Paired cluster bootstrap 95% CI and rare-word WER analyzer for S2.")
    ap.add_argument("--per-clip", required=True, type=Path, help="JSONL produced by eval_s2_decoder_ablation.mjs")
    ap.add_argument("--compare", nargs="*", default=[], help="Pairs A:B to compare with paired bootstrap (e.g. head2_beam_w16_nolm:head2_c0)")
    ap.add_argument("--words", type=Path, default=None, help="Training words.tsv.gz for rare-word & next-word WER")
    ap.add_argument("--rare-min-count", type=int, default=5, help="Words with train count < this are tagged rare")
    ap.add_argument("--rare-max-rank", type=int, default=None, help="Optional rank cutoff (e.g. 65502) for rare-word tagging")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    records = [json.loads(line) for line in args.per_clip.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise SystemExit("Empty per-clip JSONL")

    systems = list(records[0].get("preds", {}).keys())
    splits = sorted({r["split"] for r in records})

    comparisons = {}
    for pair in args.compare:
        a, _, b = pair.partition(":")
        if not a or not b:
            raise SystemExit(f"Invalid --compare pair {pair!r}; expected SYS_A:SYS_B")
        comparisons[pair] = {
            "overall_macro": paired_macro_cluster_bootstrap(records, a, b, n_resamples=args.resamples, seed=args.seed),
            "overall_micro": paired_cluster_bootstrap(records, a, b, n_resamples=args.resamples, seed=args.seed),
            "by_split": {
                sp: paired_cluster_bootstrap([r for r in records if r["split"] == sp], a, b, n_resamples=args.resamples, seed=args.seed)
                for sp in splits
            },
        }

    rare_report = None
    if args.words is not None:
        common = load_common_words(args.words, max_rank=args.rare_max_rank, min_count=args.rare_min_count)
        rare_report = {
            "common_vocab_size": len(common),
            "rare_min_count": args.rare_min_count,
            "rare_max_rank": args.rare_max_rank,
            "overall": {s: rare_and_next_word_stats(records, s, common) for s in systems},
            "by_split": {
                sp: {s: rare_and_next_word_stats([r for r in records if r["split"] == sp], s, common) for s in systems}
                for sp in splits
            },
        }

    report = {
        "per_clip": str(args.per_clip),
        "clips": len(records),
        "splits": splits,
        "systems": systems,
        "paired_bootstrap": comparisons,
        "rare_word_analysis": rare_report,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
