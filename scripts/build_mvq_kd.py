#!/usr/bin/env python3
"""Phase 3 MVQ-KD builder: fit RVQ-16 codebooks on S2 200h and encode shards to 16x-compressed .mvq files.

Produces:
  - `<data>/mvq_codebooks.npz` (~2 MB fp16 for both layers 8 & 16 combined)
  - `<data>/<shard>.t8.mvq` & `<data>/<shard>.t16.mvq` (`16 B/frame/layer` = `1.44 MB/h` <= `1.6 MB/h`)
  - `<report>` JSON verifying compression ratio (~16x), bytes/hour <= 1.6 MB/h, and exact weighted L1/cosine.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from extract_granite_kd import check_free_disk_gb
from tiny_eco.mvq_kd import KD_DIMS, MVQ_STAGES, encode_u8_to_mvq, fit_rvq_codebooks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("feats/s2_fr"))
    ap.add_argument("--pca", type=Path, default=None, help="Path to teacher_pca.npz (default: <data>/teacher_pca.npz)")
    ap.add_argument("--codebooks", type=Path, default=None, help="Output/existing mvq_codebooks.npz")
    ap.add_argument("--fit-shards", nargs="*", default=None, help="Shards to sample for fitting codebooks")
    ap.add_argument("--encode-shards", nargs="*", default=None, help="Shards to encode (default: all train shards with .t8.u8)")
    ap.add_argument("--fit-frames", type=int, default=200_000)
    ap.add_argument("--iters", type=int, default=35)
    ap.add_argument("--layers", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--min-free-gb", type=float, default=150.0)
    ap.add_argument("--report", type=Path, default=Path("reports/v2_phase3/mvq_kd_build.json"))
    args = ap.parse_args()

    t0 = time.time()
    check_free_disk_gb(args.data, args.min_free_gb)
    pca_path = args.pca or (args.data / "teacher_pca.npz")
    cb_path = args.codebooks or (args.data / "mvq_codebooks.npz")
    pca = np.load(pca_path)

    all_shards = sorted(
        p.name[: -len(".t8.u8")]
        for p in args.data.glob("*.t8.u8")
        if not p.name.endswith(("-dev.t8.u8", "-test.t8.u8"))
    )
    encode_shards = args.encode_shards if args.encode_shards else all_shards

    kd_weights = {}
    for layer in args.layers:
        sc = pca[f"scale{layer}"].astype(np.float32)
        kd_weights[layer] = sc / np.sqrt(np.mean(sc**2))

    # 1. Fit or load codebooks
    fit_stats = {}
    if cb_path.is_file() and not args.fit_shards:
        cb_data = np.load(cb_path)
        codebooks = {layer: cb_data[f"codebook{layer}"].astype(np.float32) for layer in args.layers}
        fit_stats["loaded_existing"] = str(cb_path)
    else:
        fit_shards = args.fit_shards or all_shards
        codebooks = {}
        for layer in args.layers:
            per_shard = max(1000, args.fit_frames // max(1, len(fit_shards)))
            chunks = []
            for sh in fit_shards:
                p = args.data / f"{sh}.t{layer}.u8"
                if not p.is_file():
                    continue
                mm = np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, KD_DIMS)
                take = min(len(mm), per_shard)
                idx = np.linspace(0, len(mm) - 1, take, dtype=np.int64)
                chunks.append(((mm[idx].astype(np.float32) - 128.0) / 32.0) * kd_weights[layer][None, :])
            X = np.concatenate(chunks, axis=0)
            if len(X) > args.fit_frames:
                rng = np.random.default_rng(42 + layer)
                X = X[rng.choice(len(X), args.fit_frames, replace=False)]
            print(f"[mvq-fit] layer={layer} frames={len(X):,} stages={MVQ_STAGES} device={args.device}", flush=True)
            cb, st = fit_rvq_codebooks(X, stages=MVQ_STAGES, iters=args.iters, seed=42 + layer, device=args.device)
            codebooks[layer] = cb
            fit_stats[f"layer_{layer}"] = st
        save_dict = {"stages": np.int32(MVQ_STAGES), "k": np.int32(256)}
        for layer in args.layers:
            save_dict[f"codebook{layer}"] = codebooks[layer].astype(np.float16)
            save_dict[f"kd_weight{layer}"] = kd_weights[layer].astype(np.float32)
        np.savez(cb_path, **save_dict)
        print(f"[mvq-fit] saved {cb_path} ({cb_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # 2. Encode shards
    shard_reports = {}
    tot_u8, tot_mvq, tot_frames = 0, 0, 0
    for sh in encode_shards:
        sh_rep = {}
        for layer in args.layers:
            u8_p = args.data / f"{sh}.t{layer}.u8"
            mvq_p = args.data / f"{sh}.t{layer}.mvq"
            if not u8_p.is_file():
                continue
            r = encode_u8_to_mvq(u8_p, mvq_p, codebooks[layer], kd_weights[layer], device=args.device)
            sh_rep[f"t{layer}"] = r
            tot_u8 += r["u8_bytes"]
            tot_mvq += r["mvq_bytes"]
            if layer == args.layers[0]:
                tot_frames += r["frames"]
        shard_reports[sh] = sh_rep
        print(f"[mvq-enc] {sh}: t8_cos={sh_rep.get('t8', {}).get('weighted_cos')} t16_cos={sh_rep.get('t16', {}).get('weighted_cos')}", flush=True)

    hours = tot_frames / (12.5 * 3600.0)
    mb_per_hour = (tot_mvq / 1e6) / max(1e-9, hours)
    report = {
        "schema": "tiny-eco-fr-mvq-kd-v1",
        "data_dir": str(args.data),
        "codebooks": str(cb_path),
        "codebooks_bytes": cb_path.stat().st_size,
        "stages": MVQ_STAGES,
        "layers": args.layers,
        "shards_encoded": len(shard_reports),
        "total_frames_80ms": tot_frames,
        "approx_hours": round(hours, 2),
        "total_u8_mb": round(tot_u8 / 1e6, 2),
        "total_mvq_mb": round(tot_mvq / 1e6, 2),
        "compression_ratio": round(tot_u8 / max(1, tot_mvq), 2),
        "mvq_mb_per_hour": round(mb_per_hour, 3),
        "gate_le_1_6_mb_per_hour": mb_per_hour <= 1.6,
        "fit_stats": fit_stats,
        "elapsed_s": round(time.time() - t0, 1),
        "shards": shard_reports,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "shards"}, indent=2))


if __name__ == "__main__":
    main()
