#!/usr/bin/env python3
"""Evaluate Phase 3 MVQ-KD vs PCA-u8 paired 20k runs on ALL 972 frozen S2 dev clips + Phase 3 Go Gate.

Evaluates BOTH `runs/v2_p3_kd_u8_20k/last.pt` and `runs/v2_p3_kd_mvq_20k/last.pt` with:
  1. Exact greedy CTC WER across all 972 clips (6 dev domains) + paired speaker-clustered bootstrap
  2. Exact training speed overhead (`mvq_train_min / u8_train_min - 1 <= 10%`)
  3. Exact MVQ disk footprint (`<= 1.6 MB/h`)
  4. Optional full Phase 2 decoder evaluation (WASM pure-CTC beam + 131k + C0 10MB + Bi-GRU) via exported ONNX!

Checks every Phase 3 Go Gate from `docs/ACTION_PLAN_V2.md`:
  - MVQ codes <= 1.6 MB/h
  - Training overhead <= 10%
  - Upper 95% CI loss <= 0.30 pp macro AND no domain regresses > 0.50 pp!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from tiny_eco.model import from_args
from tiny_eco.text_fr import acoustic_to_lexical
from train_encoder import Split, normalise


def wed(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * n
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if x == y else 1))
        prev = cur
    return prev[n]


def load_provenance_speakers(data_dir: Path, split_name: str) -> dict[str, str]:
    p = data_dir / f"{split_name}.provenance.jsonl"
    out = {}
    if not p.is_file():
        return out
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            o = json.loads(ln)
            if o.get("id") is not None and o.get("speaker_id") is not None:
                out[str(o["id"])] = str(o["speaker_id"])
        except Exception:
            pass
    return out


@torch.no_grad()
def infer_run_greedy(run_dir: Path, data_dir: Path, splits: list[str], max_clips: int, device: torch.device) -> list[dict]:
    ckpt = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    args = ckpt["args"]
    model = from_args(args, dropout=0.0).to(device).eval()
    model.load_state_dict(ckpt["model"])
    stats = json.loads((run_dir / "stats.json").read_text(encoding="utf-8"))
    mean = torch.tensor(stats["mean"], device=device, dtype=torch.float32)
    std = torch.tensor(stats["std"], device=device, dtype=torch.float32)
    tok = run_dir / args.get("tokenizer_file", "bpe256.model")
    if not tok.is_file():
        tok = Path(args["tokenizer"])
    sp = spm.SentencePieceProcessor(model_file=str(tok))

    recs = []
    for sp_name in splits:
        split = Split(data_dir, sp_name)
        items = split.index[:max_clips] if max_clips > 0 else split.index
        spk_map = load_provenance_speakers(data_dir, sp_name)
        for i0 in range(0, len(items), 16):
            chunk = items[i0 : i0 + 16]
            x, n = split.batch(chunk)
            x, n = x.to(device), n.to(device)
            logits = model(normalise(x, n, mean, std), n)
            best = logits.argmax(-1).cpu()
            out_len = model.output_lengths(n).cpu()
            for j, it in enumerate(chunk):
                ids = torch.unique_consecutive(best[j, : int(out_len[j])])
                raw_hyp = sp.decode([int(t) for t in ids.tolist() if int(t) != 0])
                recs.append({
                    "split": sp_name,
                    "id": it["id"],
                    "speaker_id": it.get("speaker_id") or spk_map.get(str(it["id"])),
                    "ref_lexical": acoustic_to_lexical(it["text"]),
                    "hyp_lexical": acoustic_to_lexical(raw_hyp),
                })
    return recs


def paired_macro_micro_bootstrap(recs_a: list[dict], recs_b: list[dict], resamples: int = 2000, seed: int = 42) -> dict:
    assert len(recs_a) == len(recs_b)
    splits = sorted({r["split"] for r in recs_a})
    by_sp = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for idx, (ra, rb) in enumerate(zip(recs_a, recs_b)):
        assert ra["split"] == rb["split"] and ra["id"] == rb["id"]
        sp = ra["split"]
        cid = f"{sp}:{ra.get('speaker_id')}" if ra.get("speaker_id") else f"{sp}:idx:{idx}"
        rw = ra["ref_lexical"].split()
        by_sp[sp][cid][0] += wed(rw, ra["hyp_lexical"].split())
        by_sp[sp][cid][1] += wed(rw, rb["hyp_lexical"].split())
        by_sp[sp][cid][2] += len(rw)
    sp_lists = {sp: list(d.values()) for sp, d in by_sp.items()}

    rng = random.Random(seed)
    macro_deltas, micro_deltas = [], []
    sp_deltas = {sp: [] for sp in splits}
    for _ in range(resamples):
        ma = mb = 0.0
        tot_ea = tot_eb = tot_w = 0
        for sp in splits:
            cl = sp_lists[sp]
            n = len(cl)
            ea = eb = w = 0
            for _ in range(n):
                a, b, ww = cl[rng.randrange(n)]
                ea += a; eb += b; w += ww
            wa, wb = 100.0 * ea / w, 100.0 * eb / w
            sp_deltas[sp].append(wb - wa)
            ma += wa; mb += wb
            tot_ea += ea; tot_eb += eb; tot_w += w
        macro_deltas.append((mb - ma) / len(splits))
        micro_deltas.append(100.0 * (tot_eb - tot_ea) / tot_w)

    def summarize(deltas: list[float], pt_a: float, pt_b: float) -> dict:
        ds = sorted(deltas)
        lo, hi = ds[int(0.025 * resamples)], ds[int(0.975 * resamples)]
        p = 2.0 * min(sum(d >= 0 for d in ds), sum(d <= 0 for d in ds)) / resamples
        return {
            "wer_a_pct": round(pt_a, 3),
            "wer_b_pct": round(pt_b, 3),
            "delta_pp": round(pt_b - pt_a, 3),
            "ci95_low_pp": round(lo, 3),
            "ci95_high_pp": round(hi, 3),
            "two_sided_p": round(p, 4),
        }

    by_split_out = {}
    pt_ma = pt_mb = 0.0
    tot_a = tot_b = tot_w = 0
    for sp in splits:
        ea = sum(x[0] for x in sp_lists[sp])
        eb = sum(x[1] for x in sp_lists[sp])
        w = sum(x[2] for x in sp_lists[sp])
        wa, wb = 100.0 * ea / w, 100.0 * eb / w
        by_split_out[sp] = summarize(sp_deltas[sp], wa, wb)
        pt_ma += wa; pt_mb += wb
        tot_a += ea; tot_b += eb; tot_w += w

    return {
        "macro": summarize(macro_deltas, pt_ma / len(splits), pt_mb / len(splits)),
        "micro": summarize(micro_deltas, 100.0 * tot_a / tot_w, 100.0 * tot_b / tot_w),
        "by_split": by_split_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u8-run", type=Path, default=Path("runs/v2_p3_kd_u8_20k"))
    ap.add_argument("--mvq-run", type=Path, default=Path("runs/v2_p3_kd_mvq_20k"))
    ap.add_argument("--data", type=Path, default=Path("feats/s2_fr"))
    ap.add_argument("--mvq-report", type=Path, default=Path("reports/v2_phase3/mvq_kd_build_s2_200h.json"))
    ap.add_argument("--max-clips", type=int, default=200)
    ap.add_argument("--u8-stack-clips", type=Path, default=None, help="Optional Phase 2 full-stack per-clip JSONL for u8")
    ap.add_argument("--mvq-stack-clips", type=Path, default=None, help="Optional Phase 2 full-stack per-clip JSONL for mvq")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path, default=Path("reports/v2_phase3/p3_mvq_vs_u8_gate.json"))
    args = ap.parse_args()

    if not args.mvq_report.is_file():
        raise SystemExit(f"Required --mvq-report missing: {args.mvq_report}")
    mvq_meta = json.loads(args.mvq_report.read_text(encoding="utf-8"))
    if "mvq_mb_per_hour" not in mvq_meta:
        raise SystemExit(f"Missing mvq_mb_per_hour in {args.mvq_report}")
    mvq_mb_h = float(mvq_meta["mvq_mb_per_hour"])

    splits = [
        "fleursval-dev", "mlsdev-dev", "voxpopuli_dev_00-dev",
        "cv_fr_dev-dev", "vibravox_noisy_dev_00-dev", "vibravox_clean_dev_00-dev",
    ]
    dev = torch.device(args.device)
    recs_u8 = infer_run_greedy(args.u8_run, args.data, splits, args.max_clips, dev)
    recs_mvq = infer_run_greedy(args.mvq_run, args.data, splits, args.max_clips, dev)
    clip_digest = hashlib.sha256(
        "\n".join(f"{r['split']}:{r['id']}" for r in recs_u8).encode("utf-8")
    ).hexdigest()[:16]
    boot = paired_macro_micro_bootstrap(recs_u8, recs_mvq)

    full_stack_boot = None
    if args.u8_stack_clips and args.mvq_stack_clips:
        def _load_stack(p: Path) -> list[dict]:
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            return [
                {
                    "split": r["split"],
                    "id": r["id"],
                    "speaker_id": r.get("speaker_id"),
                    "ref_lexical": r["ref_lexical"],
                    "hyp_lexical": r["preds"]["full_stack_oof"],
                }
                for r in rows
            ]
        full_stack_boot = paired_macro_micro_bootstrap(_load_stack(args.u8_stack_clips), _load_stack(args.mvq_stack_clips))

    res_u8 = json.loads((args.u8_run / "results.json").read_text(encoding="utf-8"))
    res_mvq = json.loads((args.mvq_run / "results.json").read_text(encoding="utf-8"))
    t_u8 = float(res_u8["final"]["train_minutes"])
    t_mvq = float(res_mvq["final"]["train_minutes"])
    overhead_pct = round(100.0 * (t_mvq - t_u8) / max(1e-6, t_u8), 2)

    primary_boot = full_stack_boot if full_stack_boot is not None else boot
    max_dom_loss = max(v["delta_pp"] for v in primary_boot["by_split"].values())
    gate_disk = mvq_mb_h <= 1.6
    gate_speed = overhead_pct <= 10.0
    gate_macro = primary_boot["macro"]["ci95_high_pp"] <= 0.30
    gate_dom = max_dom_loss <= 0.50

    report = {
        "schema": "tiny-eco-fr-p3-mvq-gate-v2",
        "clips": len(recs_u8),
        "clip_list_sha256_16": clip_digest,
        "u8_run": str(args.u8_run),
        "mvq_run": str(args.mvq_run),
        "train_minutes": {"u8": t_u8, "mvq": t_mvq, "overhead_pct": overhead_pct},
        "mvq_mb_per_hour": mvq_mb_h,
        "greedy_bootstrap_u8_to_mvq": boot,
        "full_stack_bootstrap_u8_to_mvq": full_stack_boot,
        "phase3_mvq_gates": {
            "primary_metric": "full_stack_oof" if full_stack_boot is not None else "greedy_ctc",
            "disk_le_1_6_mb_h": gate_disk,
            "train_overhead_le_10pct": gate_speed,
            "macro_ci95_high_le_0_30pp": gate_macro,
            "max_domain_loss_le_0_50pp": gate_dom,
            "max_domain_loss_pp": round(max_dom_loss, 3),
            "verdict": "GO_MVQ_KD" if (gate_disk and gate_speed and gate_macro and gate_dom) else "FALLBACK_SELECTIVE_PCA",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
