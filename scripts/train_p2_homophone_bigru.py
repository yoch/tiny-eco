#!/usr/bin/env python3
"""Train the Phase 2 Bidirectional Cloze Homophone Bi-GRU (<= 0.50 MB INT8) on ~100M French words.

Jointly optimizes:
  1. Exact homophone-class cross-entropy over H_strict(w_i) (weight 1.0) with 20% simulated
     context homophone noise + 5% UNK dropout so the Bi-GRU works cleanly on noisy ASR output.
  2. General cloze negative-sampling cross-entropy (weight 0.25, 15 negatives from top-2048 +
     in-batch words) so scores are calibrated across ALL word differences for N-best reranking!

Evaluates strictly on held-out `p2_fr_val.txt.gz` (never dev!), checks FP32 vs per-channel INT8
parity, and exports `homophone_bigru.int8.bin` (ECOHBG01, ~400 KB <= 500 KB).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tiny_eco.homophone_fr import (
    BOS_ID,
    EOS_ID,
    NUM_MORPH_FEATS,
    PAD_ID,
    UNK_ID,
    ClozeHomophoneBiGRU,
    HomophoneVocab,
    count_parameters,
    export_int8_binary,
    load_int8_binary,
    self_test_homophone_keys,
)


class WordFeatCache:
    """Fast precomputed (wid, sid, morph[16], log_uni) cache for all words in lexicon & classes."""

    def __init__(self, vocab: HomophoneVocab):
        self.vocab = vocab
        self._cache: dict[str, tuple[int, int, np.ndarray, float]] = {}
        self.bos_morph = np.zeros(NUM_MORPH_FEATS, dtype=np.float32)
        self.eos_morph = np.zeros(NUM_MORPH_FEATS, dtype=np.float32)
        self.pad_morph = np.zeros(NUM_MORPH_FEATS, dtype=np.float32)
        # Precompute top-2048 negative pool
        self.neg_pool_words = [w for w in vocab.words_table[4:] if w in vocab.lex_log_uni]
        self.neg_pool_wids = np.array([vocab.word_to_id[w] for w in self.neg_pool_words], dtype=np.int64)
        self.neg_pool_sids = np.array([self.get(w)[1] for w in self.neg_pool_words], dtype=np.int64)
        self.neg_pool_morphs = np.stack([self.get(w)[2] for w in self.neg_pool_words], axis=0)
        self.neg_pool_luni = np.array([self.get(w)[3] for w in self.neg_pool_words], dtype=np.float32)
        # Frequency weights (power 0.5) for hard negative sampling
        freqs = np.array([vocab.lex_counts.get(w, 1) for w in self.neg_pool_words], dtype=np.float64)
        probs = np.power(freqs, 0.5)
        self.neg_probs = probs / probs.sum()

        # Precompute candidate arrays per homophone key
        self.class_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]] = {}
        for k, cands in vocab.classes.items():
            wids = np.array([self.get(w)[0] for w in cands], dtype=np.int64)
            sids = np.array([self.get(w)[1] for w in cands], dtype=np.int64)
            morphs = np.stack([self.get(w)[2] for w in cands], axis=0)
            luni = np.array([self.get(w)[3] for w in cands], dtype=np.float32)
            self.class_arrays[k] = (wids, sids, morphs, luni, cands)

    def get(self, word: str) -> tuple[int, int, np.ndarray, float]:
        got = self._cache.get(word)
        if got is not None:
            return got
        wid, sid, mf, lu = self.vocab.encode_word(word)
        res = (wid, sid, np.asarray(mf, dtype=np.float32), float(lu))
        if len(self._cache) < 200_000:
            self._cache[word] = res
        return res


def sentence_stream(corpus_gz: Path, max_len: int = 48):
    """Endless streaming generator of tokenized French sentences from gzipped corpus."""
    while True:
        with gzip.open(corpus_gz, "rt", encoding="utf-8") as f:
            for line in f:
                ws = line.strip().split()
                if 4 <= len(ws) <= max_len:
                    yield ws


def make_batch(
    sents: list[list[str]],
    cache: WordFeatCache,
    rng: random.Random,
    *,
    corrupt_homophone_p: float = 0.20,
    corrupt_unk_p: float = 0.04,
    max_targets_per_sent: int = 8,
    max_cands: int = 12,
    gen_neg_k: int = 15,
):
    B = len(sents)
    max_l = max(len(s) for s in sents)
    T = max_l + 2
    wids = np.full((B, T), PAD_ID, dtype=np.int64)
    sids = np.zeros((B, T), dtype=np.int64)
    morphs = np.zeros((B, T, NUM_MORPH_FEATS), dtype=np.float32)
    lengths = np.zeros(B, dtype=np.int64)

    # Targets for homophone CE
    h_b, h_pos, h_gold = [], [], []
    h_cw, h_cs, h_cm, h_cl, h_mask = [], [], [], [], []
    # Targets for general cloze CE
    g_b, g_pos = [], []
    g_tw, g_ts, g_tm, g_tl = [], [], [], []

    vocab = cache.vocab
    for b, ws in enumerate(sents):
        L = len(ws)
        lengths[b] = L
        wids[b, 0] = BOS_ID
        wids[b, L + 1] = EOS_ID

        # Encode input tokens with optional simulated ASR homophone / UNK corruption
        for i, w in enumerate(ws):
            in_w = w
            k = vocab.word_to_key.get(w)
            if corrupt_homophone_p > 0.0 and k is not None and rng.random() < corrupt_homophone_p:
                cands = vocab.classes[k]
                in_w = rng.choice(cands)
            elif corrupt_unk_p > 0.0 and rng.random() < corrupt_unk_p:
                in_w = "<UNK>"
            if in_w == "<UNK>":
                wids[b, i + 1] = UNK_ID
                sids[b, i + 1] = 0
            else:
                wi, si, mf, _ = cache.get(in_w)
                wids[b, i + 1] = wi
                sids[b, i + 1] = si
                morphs[b, i + 1] = mf

        # Pick homophone target positions
        h_indices = [i for i, w in enumerate(ws) if w in vocab.word_to_key]
        if len(h_indices) > max_targets_per_sent:
            h_indices = rng.sample(h_indices, max_targets_per_sent)
        for i in h_indices:
            w = ws[i]
            k = vocab.word_to_key[w]
            cw, cs, cm, cl, clist = cache.class_arrays[k]
            C = len(clist)
            gold_idx = clist.index(w)
            pw = np.zeros(max_cands, dtype=np.int64)
            ps = np.zeros(max_cands, dtype=np.int64)
            pm = np.zeros((max_cands, NUM_MORPH_FEATS), dtype=np.float32)
            pl = np.zeros(max_cands, dtype=np.float32)
            mk = np.zeros(max_cands, dtype=np.bool_)
            pw[:C], ps[:C], pm[:C], pl[:C], mk[:C] = cw, cs, cm, cl, True
            h_b.append(b)
            h_pos.append(i)
            h_gold.append(gold_idx)
            h_cw.append(pw)
            h_cs.append(ps)
            h_cm.append(pm)
            h_cl.append(pl)
            h_mask.append(mk)

        # Pick up to 2 general cloze targets per sentence (preferring known words)
        g_indices = rng.sample(range(L), min(2, L))
        for i in g_indices:
            wi, si, mf, lu = cache.get(ws[i])
            if wi >= 4:
                g_b.append(b)
                g_pos.append(i)
                g_tw.append(wi)
                g_ts.append(si)
                g_tm.append(mf)
                g_tl.append(lu)

    batch = {
        "wids": torch.from_numpy(wids),
        "sids": torch.from_numpy(sids),
        "morphs": torch.from_numpy(morphs),
        "lengths": torch.from_numpy(lengths),
    }
    if h_b:
        batch["h"] = (
            torch.tensor(h_b, dtype=torch.long),
            torch.tensor(h_pos, dtype=torch.long),
            torch.tensor(h_gold, dtype=torch.long),
            torch.from_numpy(np.stack(h_cw, axis=0)),
            torch.from_numpy(np.stack(h_cs, axis=0)),
            torch.from_numpy(np.stack(h_cm, axis=0)),
            torch.from_numpy(np.stack(h_cl, axis=0)),
            torch.from_numpy(np.stack(h_mask, axis=0)),
        )
    if g_b:
        ng = len(g_b)
        neg_idx = np.random.choice(len(cache.neg_pool_words), size=(ng, gen_neg_k), p=cache.neg_probs)
        gw = np.concatenate([np.array(g_tw, dtype=np.int64)[:, None], cache.neg_pool_wids[neg_idx]], axis=1)
        gs = np.concatenate([np.array(g_ts, dtype=np.int64)[:, None], cache.neg_pool_sids[neg_idx]], axis=1)
        gm = np.concatenate([np.stack(g_tm, axis=0)[:, None, :], cache.neg_pool_morphs[neg_idx]], axis=1)
        gl = np.concatenate([np.array(g_tl, dtype=np.float32)[:, None], cache.neg_pool_luni[neg_idx]], axis=1)
        batch["g"] = (
            torch.tensor(g_b, dtype=torch.long),
            torch.tensor(g_pos, dtype=torch.long),
            torch.from_numpy(gw),
            torch.from_numpy(gs),
            torch.from_numpy(gm),
            torch.from_numpy(gl),
        )
    return batch


@torch.no_grad()
def evaluate_val(model: ClozeHomophoneBiGRU, val_sents: list[list[str]], cache: WordFeatCache, dev: torch.device) -> dict:
    model.eval()
    rng = random.Random(12345)
    tot_n, tot_correct, tot_loss = 0, 0, 0.0
    tot_noisy_n, tot_noisy_correct = 0, 0
    bs = 128
    for i in range(0, len(val_sents), bs):
        chunk = val_sents[i : i + bs]
        # Clean context evaluation
        batch = make_batch(chunk, cache, rng, corrupt_homophone_p=0.0, corrupt_unk_p=0.0, max_targets_per_sent=32)
        if "h" in batch:
            q = model.encode_cloze(batch["wids"].to(dev), batch["sids"].to(dev), batch["morphs"].to(dev), batch["lengths"])
            hb, hpos, hgold, hcw, hcs, hcm, hcl, hmk = [t.to(dev) for t in batch["h"]]
            scores = model.score_candidates(q[hb, hpos], hcw, hcs, hcm, hcl).masked_fill(~hmk, -1e9)
            loss = F.cross_entropy(scores, hgold, reduction="sum")
            preds = scores.argmax(dim=-1)
            tot_loss += float(loss.item())
            tot_correct += int((preds == hgold).sum().item())
            tot_n += int(hgold.numel())
        # Simulated ASR 20% homophone noise evaluation
        batch_n = make_batch(chunk, cache, rng, corrupt_homophone_p=0.20, corrupt_unk_p=0.04, max_targets_per_sent=32)
        if "h" in batch_n:
            qn = model.encode_cloze(batch_n["wids"].to(dev), batch_n["sids"].to(dev), batch_n["morphs"].to(dev), batch_n["lengths"])
            hb, hpos, hgold, hcw, hcs, hcm, hcl, hmk = [t.to(dev) for t in batch_n["h"]]
            scores = model.score_candidates(qn[hb, hpos], hcw, hcs, hcm, hcl).masked_fill(~hmk, -1e9)
            tot_noisy_correct += int((scores.argmax(dim=-1) == hgold).sum().item())
            tot_noisy_n += int(hgold.numel())
    model.train()
    return {
        "val_homophone_n": tot_n,
        "val_clean_acc_pct": round(100.0 * tot_correct / max(1, tot_n), 3),
        "val_clean_nll": round(tot_loss / max(1, tot_n), 4),
        "val_noisy_acc_pct": round(100.0 * tot_noisy_correct / max(1, tot_noisy_n), 3),
    }


def main() -> None:
    self_test_homophone_keys()
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=Path, default=Path("runs/s2_200h_lm/words.tsv.gz"))
    ap.add_argument("--corpus", type=Path, default=Path("data/text_fr/p2_fr_100m.txt.gz"))
    ap.add_argument("--val", type=Path, default=Path("data/text_fr/p2_fr_val.txt.gz"))
    ap.add_argument("--out", type=Path, default=Path("runs/v2_p2_homophone_bigru"))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--gen-weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    vocab = HomophoneVocab.from_lexical_corpus(args.corpus, args.words, max_lines=1_600_000)
    vocab.save_vocab(args.out / "homophone_vocab.json.gz")
    cache = WordFeatCache(vocab)
    val_sents: list[list[str]] = []
    with gzip.open(args.val, "rt", encoding="utf-8") as vf:
        for line in vf:
            ws = line.strip().split()
            if 4 <= len(ws) <= 48:
                val_sents.append(ws)

    model = ClozeHomophoneBiGRU().to(dev)
    params = count_parameters(model)
    print(json.dumps({
        "event": "start",
        "params": params,
        "homophone_classes": len(vocab.classes),
        "homophone_words": len(vocab.word_to_key),
        "val_sents": len(val_sents),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "device": str(dev),
    }), flush=True)

    # Save homophone class map compactly for reference/eval
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    stream = sentence_stream(args.corpus)
    rng = random.Random(args.seed + 7)

    v0 = evaluate_val(model, val_sents, cache, dev)
    print(json.dumps({"event": "val", "step": 0, **v0}), flush=True)
    best_acc = -1.0
    best_sd = None

    run_h_loss, run_g_loss, run_steps = 0.0, 0.0, 0
    seen_words = 0
    for step in range(1, args.steps + 1):
        if step <= 300:
            lr = args.lr * (step / 300.0)
        else:
            prog = (step - 300) / max(1, args.steps - 300)
            lr = args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        sents = [next(stream) for _ in range(args.batch_size)]
        seen_words += sum(len(s) for s in sents)
        batch = make_batch(sents, cache, rng)
        q = model.encode_cloze(batch["wids"].to(dev), batch["sids"].to(dev), batch["morphs"].to(dev), batch["lengths"])

        loss = q.new_tensor(0.0)
        hl_val, gl_val = 0.0, 0.0
        if "h" in batch:
            hb, hpos, hgold, hcw, hcs, hcm, hcl, hmk = [t.to(dev) for t in batch["h"]]
            scores = model.score_candidates(q[hb, hpos], hcw, hcs, hcm, hcl).masked_fill(~hmk, -1e9)
            hl = F.cross_entropy(scores, hgold)
            loss = loss + hl
            hl_val = float(hl.item())
        if "g" in batch and args.gen_weight > 0.0:
            gb, gpos, gw, gs, gm, gl = [t.to(dev) for t in batch["g"]]
            g_scores = model.score_candidates(q[gb, gpos], gw, gs, gm, gl)
            g_gold = torch.zeros(g_scores.shape[0], dtype=torch.long, device=dev)
            gl_loss = F.cross_entropy(g_scores, g_gold)
            loss = loss + args.gen_weight * gl_loss
            gl_val = float(gl_loss.item())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()

        run_h_loss += hl_val
        run_g_loss += gl_val
        run_steps += 1
        if step % 100 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 500 == 0:
            print(json.dumps({
                "event": "train", "step": step, "lr": round(lr, 6),
                "h_loss": round(run_h_loss / max(1, run_steps), 4),
                "g_loss": round(run_g_loss / max(1, run_steps), 4),
                "alpha": round(float(model.log_uni_alpha.item()), 4),
                "seen_words_m": round(seen_words / 1e6, 2),
                "minutes": round((time.time() - t0) / 60.0, 2),
            }), flush=True)
            run_h_loss, run_g_loss, run_steps = 0.0, 0.0, 0
        if step % 2000 == 0 or step == args.steps:
            vm = evaluate_val(model, val_sents, cache, dev)
            print(json.dumps({"event": "val", "step": step, **vm}), flush=True)
            if vm["val_noisy_acc_pct"] >= best_acc:
                best_acc = vm["val_noisy_acc_pct"]
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)

    torch.save({
        "state_dict": model.state_dict(),
        "cfg": model.cfg,
        "words_table": vocab.words_table,
        "suffix_table": vocab.suffix_table,
        "args": vars(args),
    }, args.out / "homophone_bigru.fp32.pt")

    bin_path = args.out / "homophone_bigru.int8.bin"
    exp = export_int8_binary(model, vocab, bin_path)

    # Verify FP32 vs INT8 parity strictly on val_sents
    fp32_val = evaluate_val(model.to(dev), val_sents, cache, dev)
    int8_model, _, _, _ = load_int8_binary(bin_path)
    int8_val = evaluate_val(int8_model.to(dev), val_sents, cache, dev)

    summary = {
        "schema": "tiny-eco-fr-p2-homophone-bigru-train-v1",
        "params": params,
        "seen_words": seen_words,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "export": exp,
        "fp32_val": fp32_val,
        "int8_val": int8_val,
        "int8_acc_delta_pp": round(int8_val["val_clean_acc_pct"] - fp32_val["val_clean_acc_pct"], 3),
    }
    (args.out / "train_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
