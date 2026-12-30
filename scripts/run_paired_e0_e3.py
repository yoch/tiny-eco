#!/usr/bin/env python3
"""Run paired Cahier §7 E0/E1/E2/E3 comparison arms under strict matched controls & low disk footprint.

Arms:
  - E0: Random init,   no KD
  - E1: EN transfer,   no KD  (differentiated LR schedule)
  - E2: Random init,   Granite KD (--kd 1.0 --kd-layers 8 16 --kd-taps 7 11 --mask-teacher-padding)
  - E3: EN transfer,   Granite KD

All arms share identical train sets, dev sets, tokenizer, batch order (--ordered-batches --seed),
step count, batch_frames, and architecture. Deletes heavy ckpt.pt after each arm finishes so disk
usage stays minimal (~40 MB/arm for last.pt + results.json).

Computes exact interaction term per dev set:
  interaction = WER(E3) - WER(E2) - WER(E1) + WER(E0)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from extract_granite_kd import verify_kd_shard

ARMS = [
    {"name": "E0", "transfer": False, "kd": False},
    {"name": "E1", "transfer": True, "kd": False},
    {"name": "E2", "transfer": False, "kd": True},
    {"name": "E3", "transfer": True, "kd": True},
]


def main():
    ap = argparse.ArgumentParser(description="Run paired E0..E3 experiment matrix with disk pruning.")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--transfer-from", type=Path, default=ROOT / "tiny-eco")
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--batch-frames", type=int, default=36000)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--lr-scratch", type=float, default=2.0e-3)
    ap.add_argument("--lr-transfer", type=float, default=1.0e-3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.98)
    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--augment", action="store_true", help="Enable power-domain noise bank & reverb augmentation")
    ap.add_argument("--augment-strength", type=float, default=0.35, help="Augmentation strength (0.35 ~= 10% reverb + 14% noise)")
    ap.add_argument("--tempo-prob", type=float, default=0.0, help="Tempo warp probability under --augment (default 0.0 for clean KD alignment)")
    ap.add_argument("--muon", action="store_true", help="Use Muon optimizer on weight matrices")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--arms", nargs="+", default=["E0", "E1", "E2", "E3"], choices=["E0", "E1", "E2", "E3"])
    ap.add_argument("--overwrite", action="store_true", help="Explicitly permit overwriting existing arm output directories")
    ap.add_argument("--keep-ckpt", action="store_true", help="Keep ckpt.pt after each arm (default: delete to save disk)")
    args = ap.parse_args()

    # Validate KD prerequisites strictly BEFORE launching any KD arm so silent zero-KD runs cannot be labeled as KD.
    if any(a in args.arms for a in ("E2", "E3")):
        pca_path = args.data / "teacher_pca.npz"
        if not pca_path.is_file():
            raise SystemExit(f"KD arm requested but {pca_path} is missing")
        for spec in args.train:
            shard_name = spec.split(":")[0]
            ver = verify_kd_shard(args.data, shard_name, require_full_coverage=True)
            if ver["covered_clips"] <= 0:
                raise SystemExit(f"KD arm requested but shard {shard_name!r} has 0 usable teacher clips")

    args.out_root.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm in ARMS:
        if arm["name"] not in args.arms:
            continue
        arm_dir = args.out_root / f"{arm['name']}_s{args.seed}"
        if arm_dir.exists():
            if not args.overwrite:
                raise SystemExit(f"Refusing to overwrite existing experiment directory {arm_dir}; pass --overwrite explicitly.")
            shutil.rmtree(arm_dir)

        cmd = [
            sys.executable,
            str(ROOT / "train/train_encoder.py"),
            "--data", str(args.data),
            "--out", str(arm_dir),
            "--train", *args.train,
            "--dev", *args.dev,
            "--tokenizer", str(args.tokenizer),
            "--d", "160", "--layers", "16", "--factor", "4", "--kernel", "15",
            "--squeeze", "4", "12", "--inter", "12", "--vocab", str(args.vocab),
            "--batch-frames", str(args.batch_frames),
            "--warmup", str(args.warmup),
            "--dropout", str(args.dropout),
            "--freq-masks", "1", "--time-masks", "2",
            "--ema", str(args.ema),
            "--eval-every", str(args.eval_every),
            "--steps", str(args.steps),
            "--minutes", "360",
            "--ordered-batches",
            "--seed", str(args.seed),
            "--device", args.device,
        ]
        if args.augment:
            cmd += ["--augment", "--augment-strength", str(args.augment_strength), "--tempo-prob", str(args.tempo_prob)]
        if args.muon:
            cmd.append("--muon")
        if arm["transfer"]:
            cmd += ["--transfer-from", str(args.transfer_from), "--lr-mode", "differentiated", "--lr", str(args.lr_transfer)]
        else:
            cmd += ["--lr-mode", "uniform", "--lr", str(args.lr_scratch)]
        if arm["kd"]:
            cmd += ["--kd", str(args.kd_weight), "--kd-layers", "8", "16", "--kd-taps", "7", "11", "--mask-teacher-padding"]

        print(f"\n=== RUNNING {arm['name']} (transfer={arm['transfer']}, kd={arm['kd']}, seed={args.seed}) ===", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True)
        elapsed_s = round(time.time() - t0, 1)

        if not args.keep_ckpt:
            (arm_dir / "ckpt.pt").unlink(missing_ok=True)

        res = json.loads((arm_dir / "results.json").read_text(encoding="utf-8"))
        results[arm["name"]] = {
            "transfer_en": arm["transfer"],
            "kd": arm["kd"],
            "lr": args.lr_transfer if arm["transfer"] else args.lr_scratch,
            "lr_mode": "differentiated" if arm["transfer"] else "uniform",
            "elapsed_s": elapsed_s,
            "final": res["final"],
            "log": res["log"],
        }

    # Compute pairwise deltas & Cahier §7 interaction term: WER(E3) - WER(E2) - WER(E1) + WER(E0)
    interaction = {}
    for dname in args.dev:
        row = {arm: results[arm]["final"][dname] for arm in results}
        if "E1" in row and "E0" in row:
            row["transfer_gain_E1_minus_E0"] = round(row["E1"] - row["E0"], 2)
        if "E2" in row and "E0" in row:
            row["kd_gain_E2_minus_E0"] = round(row["E2"] - row["E0"], 2)
        if "E3" in row and "E1" in row:
            row["kd_on_transfer_gain_E3_minus_E1"] = round(row["E3"] - row["E1"], 2)
        if "E3" in row and "E0" in row:
            row["joint_gain_E3_minus_E0"] = round(row["E3"] - row["E0"], 2)
        if all(k in row for k in ("E0", "E1", "E2", "E3")):
            row["interaction_E3_m_E2_m_E1_p_E0"] = round(row["E3"] - row["E2"] - row["E1"] + row["E0"], 2)
        interaction[dname] = row

    summary = {
        "schema": "paired-e0-e3-v1",
        "data": str(args.data),
        "train": args.train,
        "dev": args.dev,
        "tokenizer": str(args.tokenizer),
        "steps": args.steps,
        "batch_frames": args.batch_frames,
        "seed": args.seed,
        "device": args.device,
        "note": "E1/E3 use differentiated LR (1e-3, head 3x) required for pretrained Conformer transfer; E0/E2 use uniform LR (2e-3) for random init.",
        "arms": results,
        "interaction": interaction,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== PAIRED MATRIX SUMMARY ===")
    print(json.dumps(interaction, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
