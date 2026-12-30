#!/usr/bin/env python3
"""Evaluate Phase 2 French Homophone Bi-GRU stack on frozen S2 200h (972 clips, 6 domains).

Strictly separates three modes (per docs/ACTION_PLAN_V2.md Phase 2 Go Gate):
  1. `nbest8_bigru`     : Frozen N-best (k=8) reranking combining beam score + Cloze Bi-GRU PLL
                          (log-linear weights tuned strictly via out-of-fold 5-fold speaker-grouped CV!)
  2. `guarded_hom_top1` : Guarded homophone substitution on top-1 ONLY within H_strict(w)
                          (never rewrites non-homophones, rare words < min_count, or protected domain terms;
                           confidence threshold tau tuned strictly out-of-fold!)
  3. `full_stack`       : N-best reranking + guarded homophone substitution (both out-of-fold!)

Also runs a custom-domain-term protection check and writes per-clip JSONL compatible with
`eval_s2_bootstrap.py` and `eval_fr_error_diag.py`, plus full Phase 2 Go Gate summary JSON!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_fr_error_diag import align_words, fr_phonetic_key
from tiny_eco.homophone_fr import (
    BOS_ID,
    EOS_ID,
    NUM_MORPH_FEATS,
    PAD_ID,
    ClozeHomophoneBiGRU,
    HomophoneVocab,
    load_int8_binary,
)


def word_edits(ref: list[str], hyp: list[str]) -> int:
    m, n = len(ref), len(hyp)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        ri = ref[i - 1]
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ri == hyp[j - 1] else 1))
        prev = cur
    return prev[n]


class BiGRUScorer:
    """Fast batched & single-sentence inference wrapper for the INT8 Cloze Homophone Bi-GRU."""

    def __init__(self, model: ClozeHomophoneBiGRU, vocab: HomophoneVocab, device: torch.device):
        self.model = model.eval().to(device)
        self.vocab = vocab
        self.dev = device
        self._feat_cache: dict[str, tuple[int, int, np.ndarray, float]] = {}
        self._class_tensors: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]] = {}
        # Precompute top-128 common words as a fixed normalization anchor for general cloze scoring
        anchor_words = vocab.words_table[4:132]
        aw, as_, am, al = self._pack_words(anchor_words)
        self.anchor_w = aw.to(device)
        self.anchor_s = as_.to(device)
        self.anchor_m = am.to(device)
        self.anchor_l = al.to(device)

    def _feat(self, w: str) -> tuple[int, int, np.ndarray, float]:
        got = self._feat_cache.get(w)
        if got is not None:
            return got
        wi, si, mf, lu = self.vocab.encode_word(w)
        res = (wi, si, np.asarray(mf, dtype=np.float32), float(lu))
        self._feat_cache[w] = res
        return res

    def _pack_words(self, words: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wids, sids, morphs, lunis = [], [], [], []
        for w in words:
            wi, si, mf, lu = self._feat(w)
            wids.append(wi); sids.append(si); morphs.append(mf); lunis.append(lu)
        return (
            torch.tensor(wids, dtype=torch.long),
            torch.tensor(sids, dtype=torch.long),
            torch.from_numpy(np.stack(morphs, axis=0)),
            torch.tensor(lunis, dtype=torch.float32),
        )

    def _class_t(self, key: str):
        got = self._class_tensors.get(key)
        if got is not None:
            return got
        cands = self.vocab.classes[key]
        cw, cs, cm, cl = self._pack_words(cands)
        res = (cw.to(self.dev), cs.to(self.dev), cm.to(self.dev), cl.to(self.dev), cands)
        self._class_tensors[key] = res
        return res

    @torch.no_grad()
    def encode_sentences(self, sents: list[list[str]]) -> tuple[torch.Tensor, list[int]]:
        """Encode a list of tokenized sentences -> q (B, L_max, proj_dim)."""
        B = len(sents)
        lens = [len(s) for s in sents]
        L = max(1, max(lens))
        T = L + 2
        wids = np.full((B, T), PAD_ID, dtype=np.int64)
        sids = np.zeros((B, T), dtype=np.int64)
        morphs = np.zeros((B, T, NUM_MORPH_FEATS), dtype=np.float32)
        for b, ws in enumerate(sents):
            wids[b, 0] = BOS_ID
            wids[b, len(ws) + 1] = EOS_ID
            for i, w in enumerate(ws):
                wi, si, mf, _ = self._feat(w)
                wids[b, i + 1] = wi
                sids[b, i + 1] = si
                morphs[b, i + 1] = mf
        q = self.model.encode_cloze(
            torch.from_numpy(wids).to(self.dev),
            torch.from_numpy(sids).to(self.dev),
            torch.from_numpy(morphs).to(self.dev),
            torch.tensor(lens, dtype=torch.long),
        )
        return q, lens

    @torch.no_grad()
    def score_sentence_features(self, words: list[str]) -> tuple[float, float]:
        """Return (homophone_logp_sum, general_cloze_logp_sum) for one candidate sentence."""
        if not words:
            return 0.0, 0.0
        q, _ = self.encode_sentences([words])  # (1, L, P)
        q0 = q[0]  # (L, P)
        hom_sum = 0.0
        gen_sum = 0.0
        # 1. Exact homophone-class log-probabilities at every homophone position
        for i, w in enumerate(words):
            k = self.vocab.word_to_key.get(w)
            if k is not None:
                cw, cs, cm, cl, cands = self._class_t(k)
                sc = self.model.score_candidates(q0[i : i + 1], cw.unsqueeze(0), cs.unsqueeze(0), cm.unsqueeze(0), cl.unsqueeze(0))[0]
                lps = F.log_softmax(sc, dim=-1)
                hom_sum += float(lps[cands.index(w)].item())
        # 2. General cloze log-probability vs anchor pool (calibrated across non-homophones too!)
        tw, ts, tm, tl = self._pack_words(words)
        tw, ts, tm, tl = tw.to(self.dev), ts.to(self.dev), tm.to(self.dev), tl.to(self.dev)
        # Score actual word at each position i
        own_sc = self.model.score_candidates(
            q0, tw.unsqueeze(1), ts.unsqueeze(1), tm.unsqueeze(1), tl.unsqueeze(1)
        ).squeeze(1)  # (L,)
        # Score 128-word anchor pool at each position i
        L = len(words)
        anc_sc = self.model.score_candidates(
            q0,
            self.anchor_w.unsqueeze(0).expand(L, -1),
            self.anchor_s.unsqueeze(0).expand(L, -1),
            self.anchor_m.unsqueeze(0).expand(L, -1, -1),
            self.anchor_l.unsqueeze(0).expand(L, -1),
        )  # (L, 128)
        denom = torch.logsumexp(torch.cat([own_sc.unsqueeze(1), anc_sc], dim=1), dim=1)
        gen_sum = float((own_sc - denom).sum().item())
        return hom_sum, gen_sum

    @torch.no_grad()
    def guarded_homophone_pass(
        self,
        words: list[str],
        *,
        tau: float = 1.5,
        min_word_count: int = 25,
        protected: set[str] | None = None,
        passes: int = 2,
    ) -> tuple[list[str], list[tuple[int, str, str, float]]]:
        """Guarded homophone substitution strictly within H_strict(w).

        Protects:
          - any word in `protected` (custom user/domain vocabulary),
          - any word not in a strict homophone class H_strict(w),
          - any rare/OOV word with lexicon count < `min_word_count`,
          - only applies substitution when log P(best) - log P(cur) >= tau.
        """
        cur = list(words)
        edits: list[tuple[int, str, str, float]] = []
        if not cur:
            return cur, edits
        prot = protected or set()
        for _ in range(passes):
            q, _ = self.encode_sentences([cur])
            q0 = q[0]
            changed = False
            proposed: list[tuple[float, int, str, str]] = []
            for i, w in enumerate(cur):
                if w in prot:
                    continue
                if self.vocab.lex_counts.get(w, 0) < min_word_count:
                    continue
                k = self.vocab.word_to_key.get(w)
                if k is None:
                    continue
                cw, cs, cm, cl, cands = self._class_t(k)
                sc = self.model.score_candidates(q0[i : i + 1], cw.unsqueeze(0), cs.unsqueeze(0), cm.unsqueeze(0), cl.unsqueeze(0))[0]
                lps = F.log_softmax(sc, dim=-1)
                cur_idx = cands.index(w)
                best_idx = int(torch.argmax(lps).item())
                if best_idx != cur_idx:
                    cand_w = cands[best_idx]
                    if cand_w in prot:
                        continue
                    margin = float((lps[best_idx] - lps[cur_idx]).item())
                    if margin >= tau:
                        proposed.append((margin, i, w, cand_w))
            if not proposed:
                break
            # Apply highest-confidence non-adjacent edits first so context stays coherent across passes
            proposed.sort(reverse=True)
            touched: set[int] = set()
            for margin, i, old_w, new_w in proposed:
                if (i - 1) in touched or (i + 1) in touched:
                    continue
                cur[i] = new_w
                touched.add(i)
                edits.append((i, old_w, new_w, round(margin, 3)))
                changed = True
            if not changed:
                break
        return cur, edits


def assign_fold(split: str, speaker_id: str | None, clip_id: str, n_folds: int = 5) -> int:
    key = f"{split}:{speaker_id}" if speaker_id else f"{split}:clip:{clip_id}"
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % n_folds


def compute_wer_stats(rows: list[dict], hyps: list[str]) -> dict:
    by_split = defaultdict(lambda: [0, 0])
    tot_e, tot_w = 0, 0
    for r, h in zip(rows, hyps):
        ref_w = r["ref_lexical"].split()
        hyp_w = h.split()
        e = word_edits(ref_w, hyp_w)
        w = len(ref_w)
        by_split[r["split"]][0] += e
        by_split[r["split"]][1] += w
        tot_e += e
        tot_w += w
    sp_wer = {sp: round(100.0 * e / max(1, w), 3) for sp, (e, w) in sorted(by_split.items())}
    macro = round(sum(sp_wer.values()) / max(1, len(sp_wer)), 3)
    micro = round(100.0 * tot_e / max(1, tot_w), 3)
    return {"macro_wer_pct": macro, "micro_wer_pct": micro, "errors": tot_e, "words": tot_w, "by_split": sp_wer}


def homophone_error_pp(rows: list[dict], hyps: list[str]) -> dict:
    by_split = defaultdict(lambda: [0, 0])
    tot_h, tot_w = 0, 0
    for r, h in zip(rows, hyps):
        ref_w = r["ref_lexical"].split()
        hyp_w = h.split()
        hc = 0
        for op, rw, hw in align_words(ref_w, hyp_w):
            if op == "sub" and rw and hw and fr_phonetic_key(rw) == fr_phonetic_key(hw):
                hc += 1
        by_split[r["split"]][0] += hc
        by_split[r["split"]][1] += len(ref_w)
        tot_h += hc
        tot_w += len(ref_w)
    sp_pp = {sp: round(100.0 * h / max(1, w), 3) for sp, (h, w) in sorted(by_split.items())}
    return {
        "macro_hom_pp": round(sum(sp_pp.values()) / max(1, len(sp_pp)), 3),
        "micro_hom_pp": round(100.0 * tot_h / max(1, tot_w), 3),
        "hom_errors": tot_h,
        "by_split": sp_pp,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbest", type=Path, required=True, help="p2_nbest8_972.jsonl")
    ap.add_argument("--bigru", type=Path, default=Path("runs/v2_p2_homophone_bigru/homophone_bigru.int8.bin"))
    ap.add_argument("--vocab", type=Path, default=Path("runs/v2_p2_homophone_bigru/homophone_vocab.json.gz"))
    ap.add_argument("--words", type=Path, default=Path("runs/s2_200h_lm/words.tsv.gz"))
    ap.add_argument("--system", default="head2_c0_10m", help="Base system key inside p2_nbest8_972.jsonl")
    ap.add_argument("--out", type=Path, default=Path("reports/v2_phase2/p2_homophone_stack.json"))
    ap.add_argument("--per-clip-out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    t0 = time.time()
    vocab = HomophoneVocab.load_vocab(args.vocab) if args.vocab.is_file() else HomophoneVocab.from_words_tsv(args.words)
    model, _, _, hdr = load_int8_binary(args.bigru)
    scorer = BiGRUScorer(model, vocab, torch.device(args.device))

    rows = [json.loads(ln) for ln in args.nbest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    folds = [assign_fold(r["split"], r.get("speaker_id"), str(r["id"]), 5) for r in rows]

    # Precompute Bi-GRU features for every N-best candidate (and include final_text if applyWordList altered top-1!)
    cand_feats: list[list[dict]] = []
    t_score0 = time.time()
    total_cands_scored = 0
    for r in rows:
        sys_data = r["systems"][args.system]
        raw_cands = sys_data["candidates"]
        fin_txt = sys_data["final_text"]
        # Candidate list: include final_text (rank 0 if distinct from beam top-1) plus beam top-8
        seen_t: set[str] = set()
        entries: list[dict] = []
        top_beam_score = raw_cands[0]["score"] if raw_cands else 0.0
        # Add final_text first (giving it beam top-1's score + small applyWordList indicator)
        if fin_txt not in seen_t:
            seen_t.add(fin_txt)
            ws = fin_txt.split()
            h_lp, g_lp = scorer.score_sentence_features(ws)
            total_cands_scored += 1
            entries.append({
                "text": fin_txt, "beam_score": top_beam_score, "is_final": 1.0,
                "hom_lp": h_lp, "gen_lp": g_lp, "n_words": len(ws),
                "is_beam_cand": fin_txt == (raw_cands[0]["text"] if raw_cands else ""),
            })
        for c in raw_cands:
            t = c["text"]
            if t in seen_t:
                continue
            seen_t.add(t)
            ws = t.split()
            h_lp, g_lp = scorer.score_sentence_features(ws)
            total_cands_scored += 1
            entries.append({
                "text": t, "beam_score": float(c["score"]), "is_final": 0.0,
                "hom_lp": h_lp, "gen_lp": g_lp, "n_words": len(ws),
                "is_beam_cand": True,
            })
        cand_feats.append(entries)
    score_ms_per_clip = 1000.0 * (time.time() - t_score0) / max(1, len(rows))

    # Baselines: base_final (applyWordList top-1), beam_top1, and Oracle@8 (over raw beam candidates)
    base_final = [r["systems"][args.system]["final_text"] for r in rows]
    beam_top1 = [r["systems"][args.system]["candidates"][0]["text"] for r in rows]
    oracle8 = []
    for r in rows:
        ref_w = r["ref_lexical"].split()
        best_t, best_e = None, 10**9
        for c in r["systems"][args.system]["candidates"]:
            e = word_edits(ref_w, c["text"].split())
            if e < best_e:
                best_e, best_t = e, c["text"]
        oracle8.append(best_t or "")

    # Pure beam-only N-best reranking (strictly on raw beam top-8 candidates, to measure exact % of Oracle@8 gap recovered!)
    beam_only_cands = []
    for r, entries in zip(rows, cand_feats):
        by_txt = {e["text"]: e for e in entries}
        beam_only_cands.append([by_txt[c["text"]] for c in r["systems"][args.system]["candidates"] if c["text"] in by_txt])

    def pick_rerank(entries: list[dict], w_hom: float, w_gen: float, w_fin: float) -> str:
        best_t, best_s = entries[0]["text"], -1e30
        for e in entries:
            s = e["beam_score"] + w_hom * e["hom_lp"] + w_gen * e["gen_lp"] + w_fin * e["is_final"]
            if s > best_s:
                best_s, best_t = s, e["text"]
        return best_t

    # Grid search strictly out-of-fold (5-fold speaker-grouped CV)
    w_hom_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0]
    w_gen_grid = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7]
    w_fin_grid = [0.0, 0.3, 0.6, 1.0, 1.5]

    # Mode 1a: strict beam-only N-best reranking (measures exact Oracle@8 recovery!)
    oof_beam_rerank = [""] * len(rows)
    fold_params_beam = []
    for f in range(5):
        train_idx = [i for i in range(len(rows)) if folds[i] != f]
        val_idx = [i for i in range(len(rows)) if folds[i] == f]
        best_cfg, best_err = (0.0, 0.0), 10**9
        for wh in w_hom_grid:
            for wg in w_gen_grid:
                e_tot = 0
                for i in train_idx:
                    h = pick_rerank(beam_only_cands[i], wh, wg, 0.0)
                    e_tot += word_edits(rows[i]["ref_lexical"].split(), h.split())
                if e_tot < best_err:
                    best_err, best_cfg = e_tot, (wh, wg)
        fold_params_beam.append({"fold": f, "w_hom": best_cfg[0], "w_gen": best_cfg[1]})
        for i in val_idx:
            oof_beam_rerank[i] = pick_rerank(beam_only_cands[i], best_cfg[0], best_cfg[1], 0.0)

    # Mode 1b: production N-best reranking (includes applyWordList final_text + beam top-8)
    oof_prod_rerank = [""] * len(rows)
    fold_params_prod = []
    for f in range(5):
        train_idx = [i for i in range(len(rows)) if folds[i] != f]
        val_idx = [i for i in range(len(rows)) if folds[i] == f]
        best_cfg, best_err = (0.0, 0.0, 1.0), 10**9
        for wh in w_hom_grid:
            for wg in w_gen_grid:
                for wf in w_fin_grid:
                    e_tot = 0
                    for i in train_idx:
                        h = pick_rerank(cand_feats[i], wh, wg, wf)
                        e_tot += word_edits(rows[i]["ref_lexical"].split(), h.split())
                    if e_tot < best_err:
                        best_err, best_cfg = e_tot, (wh, wg, wf)
        fold_params_prod.append({"fold": f, "w_hom": best_cfg[0], "w_gen": best_cfg[1], "w_fin": best_cfg[2]})
        for i in val_idx:
            oof_prod_rerank[i] = pick_rerank(cand_feats[i], best_cfg[0], best_cfg[1], best_cfg[2])

    # Mode 2: Guarded top-1 homophone substitution on base_final (tau tuned strictly out-of-fold!)
    tau_grid = [0.5, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
    pre_guarded_base = {tau: [] for tau in tau_grid}
    pre_guarded_stack = {tau: [] for tau in tau_grid}
    t_guard0 = time.time()
    for i in range(len(rows)):
        w_base = base_final[i].split()
        w_rr = oof_prod_rerank[i].split()
        for tau in tau_grid:
            gb, _ = scorer.guarded_homophone_pass(w_base, tau=tau)
            gs, _ = scorer.guarded_homophone_pass(w_rr, tau=tau)
            pre_guarded_base[tau].append(" ".join(gb))
            pre_guarded_stack[tau].append(" ".join(gs))
    guard_ms_per_clip = 1000.0 * (time.time() - t_guard0) / max(1, len(rows) * len(tau_grid))

    oof_guarded_top1 = [""] * len(rows)
    oof_full_stack = [""] * len(rows)
    fold_taus = []
    for f in range(5):
        train_idx = [i for i in range(len(rows)) if folds[i] != f]
        val_idx = [i for i in range(len(rows)) if folds[i] == f]
        best_tb, best_eb = 2.0, 10**9
        best_ts, best_es = 2.0, 10**9
        for tau in tau_grid:
            eb = sum(word_edits(rows[i]["ref_lexical"].split(), pre_guarded_base[tau][i].split()) for i in train_idx)
            es = sum(word_edits(rows[i]["ref_lexical"].split(), pre_guarded_stack[tau][i].split()) for i in train_idx)
            if eb < best_eb:
                best_eb, best_tb = eb, tau
            if es < best_es:
                best_es, best_ts = es, tau
        fold_taus.append({"fold": f, "tau_top1": best_tb, "tau_stack": best_ts})
        for i in val_idx:
            oof_guarded_top1[i] = pre_guarded_base[best_tb][i]
            oof_full_stack[i] = pre_guarded_stack[best_ts][i]

    # Compute full metrics & Phase 2 Go Gate verification
    systems_hyps = {
        "base_final": base_final,
        "beam_top1": beam_top1,
        "oracle8": oracle8,
        "nbest8_beam_rerank_oof": oof_beam_rerank,
        "nbest8_prod_rerank_oof": oof_prod_rerank,
        "guarded_hom_top1_oof": oof_guarded_top1,
        "full_stack_oof": oof_full_stack,
    }
    wer_summary = {k: compute_wer_stats(rows, h) for k, h in systems_hyps.items()}
    hom_summary = {k: homophone_error_pp(rows, h) for k, h in systems_hyps.items()}

    # Oracle@8 micro gap recovery (strict beam_top1 -> nbest8_beam_rerank_oof vs beam_top1 -> oracle8)
    o8_gap_micro = wer_summary["beam_top1"]["micro_wer_pct"] - wer_summary["oracle8"]["micro_wer_pct"]
    beam_rr_gain_micro = wer_summary["beam_top1"]["micro_wer_pct"] - wer_summary["nbest8_beam_rerank_oof"]["micro_wer_pct"]
    o8_recovery_pct = round(100.0 * beam_rr_gain_micro / max(1e-9, o8_gap_micro), 2)

    # Also compute gap recovery from base_final -> full_stack vs base_final -> oracle8
    hom_removed_macro_pp = round(hom_summary["base_final"]["macro_hom_pp"] - hom_summary["full_stack_oof"]["macro_hom_pp"], 3)
    wer_gain_macro_pp = round(wer_summary["base_final"]["macro_wer_pct"] - wer_summary["full_stack_oof"]["macro_wer_pct"], 3)
    wer_gain_micro_pp = round(wer_summary["base_final"]["micro_wer_pct"] - wer_summary["full_stack_oof"]["micro_wer_pct"], 3)

    # Custom domain-term protection unit check
    prot_sent = ["le", "système", "vibravox", "a", "son", "propre", "capteur", "et", "il", "et", "prêt"]
    out_prot, edits_prot = scorer.guarded_homophone_pass(prot_sent, tau=0.8, protected={"vibravox", "son"})
    protection_ok = ("vibravox" in out_prot) and (out_prot[4] == "son")

    # Write per-clip JSONL for paired bootstrap
    args.per_clip_out.parent.mkdir(parents=True, exist_ok=True)
    with args.per_clip_out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            rec = {
                "split": r["split"],
                "id": r["id"],
                "speaker_id": r.get("speaker_id"),
                "ref_lexical": r["ref_lexical"],
                "preds": {k: systems_hyps[k][i] for k in systems_hyps},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    report = {
        "schema": "tiny-eco-fr-p2-homophone-stack-v1",
        "base_system": args.system,
        "bigru_bin": str(args.bigru),
        "bigru_bytes": args.bigru.stat().st_size,
        "clips": len(rows),
        "timing": {
            "total_cands_scored": total_cands_scored,
            "score_ms_per_clip_cpu": round(score_ms_per_clip, 2),
            "guard_ms_per_clip_cpu": round(guard_ms_per_clip, 2),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "cv_params": {
            "beam_rerank": fold_params_beam,
            "prod_rerank": fold_params_prod,
            "guarded_taus": fold_taus,
        },
        "wer": wer_summary,
        "homophone_errors": hom_summary,
        "phase2_gates": {
            "oracle8_micro_gap_pp": round(o8_gap_micro, 3),
            "nbest8_beam_gain_micro_pp": round(beam_rr_gain_micro, 3),
            "oracle8_micro_recovery_pct": o8_recovery_pct,
            "gate_oracle8_recovery_ge_30pct": o8_recovery_pct >= 30.0,
            "homophones_removed_macro_pp": hom_removed_macro_pp,
            "gate_homophones_removed_ge_0_75pp": hom_removed_macro_pp >= 0.75,
            "full_stack_macro_wer_pct": wer_summary["full_stack_oof"]["macro_wer_pct"],
            "full_stack_gain_macro_pp": wer_gain_macro_pp,
            "full_stack_gain_micro_pp": wer_gain_micro_pp,
            "gate_final_le_21_07pct": wer_summary["full_stack_oof"]["macro_wer_pct"] <= 21.07,
            "gate_bigru_le_500kb": args.bigru.stat().st_size <= 500_000,
            "custom_domain_term_protection_ok": protection_ok,
            "protection_example": {"in": " ".join(prot_sent), "out": " ".join(out_prot), "edits": edits_prot},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
