#!/usr/bin/env python3
"""Phase 2 challenger trainer: cache-free FactorizedHead (k=4, 0.28M params) on frozen S2 200h encoder.

Trains for `--steps` (default 4000) with exact ctc_context_loss on the same 200h 4-domain mix,
with --cuts 0.5 and calibrated 0.5x output scaling option matching the shipped prefix beam reader.
Exports `k4_head.bin` + `k4_head.json` for zero-cache WASM/JS evaluation on the frozen 972 S2 clips.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from common import attention_is_trained, load_start
from tiny_eco.attention import LocalHeadAttention
from tiny_eco.head import FactorizedHead, ctc_context_loss, new_parameters
from train_head import Encoder, Feats, ctc_path, cut_batch, stream


def export_k4_head(head: FactorizedHead, out_dir: Path, *, penalty: float = 0.75) -> dict:
    """Export FactorizedHead tensors as a contiguous little-endian Float32 binary + JSON manifest."""
    sd = {k: v.detach().cpu().float().numpy() for k, v in head.state_dict().items() if k not in ("cw", "cb")}
    order = [
        "enc.weight", "enc.bias", "out.weight", "out.bias", "flag.weight", "dec_bias",
        *[f"tables.{i}.weight" for i in range(head.k)],
    ]
    tensors_meta = []
    chunks = []
    off = 0
    for name in order:
        arr = np.ascontiguousarray(sd[name], dtype="<f4")
        tensors_meta.append({"name": name, "shape": list(arr.shape), "offset": off})
        chunks.append(arr.tobytes())
        off += arr.size
    raw = b"".join(chunks)
    (out_dir / "k4_head.bin").write_bytes(raw)
    meta = {
        "schema": "tiny-eco-factorized-head-v1",
        "kind": "factorized",
        "k": head.k,
        "d": head.d,
        "j": head.j,
        "v": head.v,
        "no_sound_score": penalty,
        "parameters": new_parameters(head),
        "bytes": len(raw),
        "tensors": tensors_meta,
    }
    (out_dir / "k4_head.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--start", required=True, type=Path, help="Frozen encoder dir (e.g. runs/s2_200h_enc or runs/s2_200h_final)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--j", type=int, default=192)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--budget", type=int, default=60000)
    ap.add_argument("--cuts", type=float, default=0.5)
    ap.add_argument("--residual-scale", type=float, default=0.5, help="Train with exact reader 0.5x calibration scale")
    ap.add_argument("--blank-penalty", type=float, default=1.0, help="Blank penalty during training (matches train_attention.py)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))
    dev = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    start = load_start(args.start)
    sp = spm.SentencePieceProcessor(model_file=str(start["pieces"]))
    word_start = [sp.id_to_piece(i).startswith("▁") for i in range(sp.get_piece_size())]
    enc = Encoder(start, dev)
    attn = None
    if attention_is_trained(start.get("attention")):
        attn = LocalHeadAttention(start["architecture"]["d"]).to(dev)
        attn.load_state_dict(start["attention"])
        attn.eval().requires_grad_(False)
    head = FactorizedHead(enc.ctc, k=args.k, j=args.j).to(dev)
    params = new_parameters(head)
    print(json.dumps({"event": "start", "k": args.k, "j": args.j, "params": params, "steps": args.steps, "residual_scale": args.residual_scale, "frozen_attention": attn is not None}), flush=True)

    sets = [Feats(args.data, spec, sp, enc.model.output_lengths, set()) for spec in args.sets]

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-2)
    batches = stream(sets, args.budget, args.seed, threads=args.threads)
    cut_rng = random.Random(args.seed + 1)

    @torch.no_grad()
    def eval_check(step_idx: int) -> float:
        head.eval()
        tot_loss, tot_pieces = 0.0, 0
        for fs in sets[:6]:
            if not fs.check:
                continue
            sample = fs.check[:40]
            for s0 in range(0, len(sample), 4):
                chunk = sample[s0 : s0 + 4]
                mels = [torch.from_numpy(fs.rows(c[0], c[1]).copy()) for c in chunk]
                n = torch.tensor([len(m) for m in mels])
                x = torch.zeros(len(mels), int(n.max()), mels[0].shape[1], dtype=mels[0].dtype)
                for idx_m, m in enumerate(mels):
                    x[idx_m, : len(m)] = m
                ys = [c[3] for c in chunk]
                ul = torch.tensor([len(u) for u in ys])
                y = torch.zeros(len(ys), int(ul.max()), dtype=torch.long)
                for idx_u, u in enumerate(ys):
                    y[idx_u, : len(u)] = torch.from_numpy(u.astype(np.int64))
                rows, frames = enc.rows(x, n)
                head_rows = attn(rows, frames) if attn is not None else rows
                y_dev = y.to(dev)
                d = head.context(y_dev)
                acoustic = F.linear(rows, *enc.ctc)[:, :, None, :]
                h0 = torch.tanh(head.enc(head_rows)[:, :, None] + d[:, None] + head.flag.weight[0])
                h1 = torch.tanh(head.enc(head_rows)[:, :, None] + d[:, None] + head.flag.weight[1])
                z0 = acoustic + args.residual_scale * head.out(h0)
                z1 = acoustic + args.residual_scale * head.out(h1)
                if args.blank_penalty != 0.0:
                    z0[..., 0] = z0[..., 0] - args.blank_penalty
                    z1[..., 0] = z1[..., 0] - args.blank_penalty
                loss = ctc_context_loss(z0, z1, y_dev, frames, ul.to(dev))
                tot_loss += float(loss)
                tot_pieces += int(ul.sum())
                del rows, head_rows, y_dev, d, acoustic, h0, h1, z0, z1, loss
        if dev.type == "mps":
            torch.mps.empty_cache()
        head.train()
        lpp = tot_loss / max(1, tot_pieces)
        print(json.dumps({"event": "check", "step": step_idx, "loss_per_piece": round(lpp, 4), "pieces": tot_pieces}), flush=True)
        return lpp

    lpp0 = eval_check(0)
    t0 = time.time()
    run_loss, run_pieces = 0.0, 0
    for step in range(1, args.steps + 1):
        # Cosine schedule with 200-step warmup down to 5%
        if step <= 200:
            lr = args.lr * (step / 200.0)
        else:
            prog = (step - 200) / max(1, args.steps - 200)
            lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr

        x, n, y, ul, _, _ = next(batches)
        if args.cuts > 0:
            with torch.no_grad():
                rows0, frames0 = enc.rows(x, n)
                base0 = F.log_softmax(F.linear(rows0, *enc.ctc), dim=-1)
                path = ctc_path(base0, y.to(dev), frames0, ul.to(dev))
            x, n, y, ul, _ = cut_batch(x, n, y, ul, path, frames0, word_start, cut_rng, args.cuts, enc.model.output_lengths)

        masked = torch.rand(len(n)) < 0.5
        rows, frames = enc.rows(x, n, masked=masked)
        head_rows = attn(rows, frames) if attn is not None else rows
        y_dev = y.to(dev)
        d = head.context(y_dev)
        acoustic = F.linear(rows, *enc.ctc)[:, :, None, :]
        h0 = torch.tanh(head.enc(head_rows)[:, :, None] + d[:, None] + head.flag.weight[0])
        h1 = torch.tanh(head.enc(head_rows)[:, :, None] + d[:, None] + head.flag.weight[1])
        z0 = acoustic + args.residual_scale * head.out(h0)
        z1 = acoustic + args.residual_scale * head.out(h1)
        if args.blank_penalty != 0.0:
            z0[..., 0] = z0[..., 0] - args.blank_penalty
            z1[..., 0] = z1[..., 0] - args.blank_penalty
        loss = ctc_context_loss(z0, z1, y_dev, frames, ul.to(dev))
        total = loss / int(ul.sum())
        if not torch.isfinite(total):
            raise SystemExit(f"Non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        opt.step()

        run_loss += float(loss.detach())
        run_pieces += int(ul.sum())
        if step % 50 == 0 and dev.type == "mps":
            torch.mps.empty_cache()
        if step % 400 == 0:
            print(json.dumps({
                "event": "train", "step": step, "lr": round(lr, 6),
                "loss_per_piece": round(run_loss / max(1, run_pieces), 4),
                "minutes": round((time.time() - t0) / 60.0, 2),
            }), flush=True)
            run_loss, run_pieces = 0.0, 0
        if step % 1000 == 0:
            eval_check(step)

    lpp_final = eval_check(args.steps)
    torch.save({"head": head.state_dict(), "args": vars(args), "lpp0": lpp0, "lpp_final": lpp_final}, args.out / "k4_head.pt")
    meta = export_k4_head(head, args.out, penalty=0.75)
    print(json.dumps({"event": "done", "lpp0": round(lpp0, 4), "lpp_final": round(lpp_final, 4), "minutes": round((time.time() - t0) / 60.0, 2), "export": meta}), flush=True)


if __name__ == "__main__":
    main()
