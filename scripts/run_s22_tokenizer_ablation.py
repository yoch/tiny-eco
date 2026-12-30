#!/usr/bin/env python3
"""S2.2 controlled multi-domain tokenizer ablation: BPE-256 vs BPE-384 vs Unigram-384 (+ optional Unigram-256).

Guarantees:
  - Trains all candidate SentencePiece models on the EXACT SAME deduplicated train text under the fr-v1 contract
    (pad_id=0, unk_id=1, bos_id=-1, eos_id=-1, normalization_rule_name=identity, character_coverage=1.0).
  - Audits CTC feasibility (U + R <= T40, P50/P95/P99/max of (U+R)/T40, tokens/s, tokens/word, zero unk, round-trip).
  - Trains each candidate using the retained E3 recipe (EN transfer + Granite 5.0 KD + differentiated LR)
    with identical batch order (--ordered-batches --seed), step budget, architecture, and optional noise augmentation.
  - Prunes heavy ckpt.pt after each arm to protect disk space.
  - Evaluates all models into a single paired per-clip JSONL and computes paired cluster bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "scripts"))

from extract_granite_kd import verify_kd_shard
from eval_s2_bootstrap import paired_cluster_bootstrap


def sha256_prefix(path: Path, n: int = 8) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:n]


def train_spm_candidate(corpus_txt: Path, out_dir: Path, model_type: str, vocab_size: int) -> tuple[Path, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_prefix = out_dir / f"_{model_type}{vocab_size}"
    spm.SentencePieceTrainer.train(
        input=str(corpus_txt),
        model_prefix=str(tmp_prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=1.0,
        normalization_rule_name="identity",
        pad_id=0,
        unk_id=1,
        bos_id=-1,
        eos_id=-1,
        input_sentence_size=2000000,
        shuffle_input_sentence=True,
    )
    raw_model = Path(f"{tmp_prefix}.model")
    raw_vocab = Path(f"{tmp_prefix}.vocab")
    h8 = sha256_prefix(raw_model, 8)
    final_model = out_dir / f"{model_type}{vocab_size}-{h8}.model"
    shutil.move(str(raw_model), str(final_model))
    raw_vocab.unlink(missing_ok=True)

    sp = spm.SentencePieceProcessor(model_file=str(final_model))
    assert sp.get_piece_size() == vocab_size
    assert sp.pad_id() == 0 and sp.unk_id() == 1 and sp.bos_id() == -1 and sp.eos_id() == -1
    return final_model, {
        "model_type": model_type,
        "vocab_size": vocab_size,
        "file": final_model.name,
        "sha256_8": h8,
        "pieces_with_word_mark": sum(1 for i in range(vocab_size) if sp.id_to_piece(i).startswith("\u2581")),
    }


def ctc_diagnostics(sp: spm.SentencePieceProcessor, items: list[dict]) -> dict:
    ratios = []
    tok_per_s = []
    tok_per_word = []
    infeasible = 0
    empty = 0
    unk_clips = 0
    roundtrip_fail = 0
    for it in items:
        txt = it["text"]
        ids = sp.encode(txt)
        if not ids:
            empty += 1
            continue
        if sp.unk_id() in ids:
            unk_clips += 1
        if sp.decode(ids) != txt:
            roundtrip_fail += 1
        u = len(ids)
        r = sum(a == b for a, b in zip(ids, ids[1:]))
        t40 = (int(it["n"]) + 3) // 4
        if u + r > t40:
            infeasible += 1
        ratios.append((u + r) / max(1, t40))
        dur_s = int(it["n"]) / 100.0
        tok_per_s.append(u / max(1e-3, dur_s))
        tok_per_word.append(u / max(1, len(txt.split())))

    arr = np.array(ratios, dtype=np.float64)
    return {
        "clips": len(items),
        "infeasible_gt_t40": infeasible,
        "empty": empty,
        "unk_clips": unk_clips,
        "roundtrip_fail": roundtrip_fail,
        "ratio_p50": round(float(np.percentile(arr, 50)), 4) if len(arr) else 0.0,
        "ratio_p95": round(float(np.percentile(arr, 95)), 4) if len(arr) else 0.0,
        "ratio_p99": round(float(np.percentile(arr, 99)), 4) if len(arr) else 0.0,
        "ratio_max": round(float(arr.max()), 4) if len(arr) else 0.0,
        "mean_tokens_per_s": round(float(np.mean(tok_per_s)), 3) if tok_per_s else 0.0,
        "mean_tokens_per_word": round(float(np.mean(tok_per_word)), 3) if tok_per_word else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="Run controlled S2.2 multi-domain tokenizer ablation.")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--transfer-from", type=Path, default=ROOT / "tiny-eco")
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--candidates", nargs="+", default=["bpe:256", "bpe:384", "unigram:384"],
                    help="model_type:vocab pairs (e.g. bpe:256 bpe:384 unigram:384 unigram:256)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--batch-frames", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--augment-strength", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    # Verify KD prerequisites strictly before launching
    if not (args.data / "teacher_pca.npz").is_file():
        raise SystemExit(f"Missing {args.data / 'teacher_pca.npz'}")
    train_items_all = []
    seen_shards = set()
    for spec in args.train:
        sname = spec.split(":")[0]
        if sname in seen_shards:
            continue
        seen_shards.add(sname)
        ver = verify_kd_shard(args.data, sname, require_full_coverage=True)
        if ver["covered_clips"] <= 0:
            raise SystemExit(f"Shard {sname!r} has 0 KD clips")
        train_items_all.extend(json.loads((args.data / f"{sname}.index.json").read_text(encoding="utf-8")))

    dev_items_by = {
        d: json.loads((args.data / f"{d}.index.json").read_text(encoding="utf-8"))
        for d in args.dev
    }

    dedup_texts = sorted({it["text"] for it in train_items_all if it.get("text")})
    tok_dir = args.out_root / "tokenizers"
    tok_dir.mkdir(parents=True, exist_ok=True)
    corpus_txt = tok_dir / "_dedup_train_text.txt"
    corpus_txt.write_text("\n".join(dedup_texts) + "\n", encoding="utf-8")

    arms_info = {}
    model_cli_args = []
    for cand in args.candidates:
        mtype, _, vs_str = cand.partition(":")
        vocab = int(vs_str)
        label = f"{mtype}{vocab}"
        sp_path, sp_meta = train_spm_candidate(corpus_txt, tok_dir, mtype, vocab)
        sp = spm.SentencePieceProcessor(model_file=str(sp_path))
        diag = {
            "train": ctc_diagnostics(sp, train_items_all),
            "dev": {d: ctc_diagnostics(sp, items) for d, items in dev_items_by.items()},
        }
        arm_dir = args.out_root / f"{label}_s{args.seed}"
        if arm_dir.exists():
            if not args.overwrite:
                raise SystemExit(f"Refusing to overwrite {arm_dir}; pass --overwrite")
            shutil.rmtree(arm_dir)

        cmd = [
            sys.executable, str(ROOT / "train/train_encoder.py"),
            "--data", str(args.data),
            "--out", str(arm_dir),
            "--train", *args.train,
            "--dev", *args.dev,
            "--tokenizer", str(sp_path),
            "--transfer-from", str(args.transfer_from),
            "--lr-mode", "differentiated",
            "--lr", str(args.lr),
            "--kd", str(args.kd_weight), "--kd-layers", "8", "16", "--kd-taps", "7", "11", "--mask-teacher-padding",
            "--d", "160", "--layers", "16", "--factor", "4", "--kernel", "15",
            "--squeeze", "4", "12", "--inter", "12", "--vocab", str(vocab),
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
            cmd += ["--augment", "--augment-strength", str(args.augment_strength), "--tempo-prob", "0.0"]

        print(f"\n=== S2.2 TOKENIZER ARM {label} (seed={args.seed}, steps={args.steps}) ===", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True)
        elapsed_s = round(time.time() - t0, 1)
        (arm_dir / "ckpt.pt").unlink(missing_ok=True)
        res = json.loads((arm_dir / "results.json").read_text(encoding="utf-8"))
        arms_info[label] = {
            "tokenizer": sp_meta,
            "ctc_diagnostics": diag,
            "elapsed_s": elapsed_s,
            "final_acoustic_wer": res["final"],
            "log": res["log"],
        }
        model_cli_args.append(f"{label}={arm_dir}")

    # Clean up temporary deduplicated training text file
    (tok_dir / "_dedup_train_text.txt").unlink(missing_ok=True)

    # Evaluate all trained tokenizer arms into one paired per-clip JSONL + compute paired cluster bootstrap 95% CIs
    per_clip_path = args.report.with_suffix(".per_clip.jsonl")
    eval_out = subprocess.check_output([
        sys.executable, str(ROOT / "scripts/eval_encoder_per_clip.py"),
        "--data", str(args.data),
        "--splits", *args.dev,
        "--models", *model_cli_args,
        "--device", args.device,
        "--out", str(per_clip_path),
    ], text=True)
    lexical_summary = json.loads(eval_out)

    records = [json.loads(l) for l in per_clip_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    labels = list(arms_info.keys())
    baseline = labels[0]
    bootstraps = {}
    for other in labels[1:]:
        pair_key = f"{baseline}_vs_{other}"
        bootstraps[pair_key] = {
            "overall_micro": paired_cluster_bootstrap(records, baseline, other, n_resamples=2000, seed=args.seed),
            "by_split": {
                d: paired_cluster_bootstrap([r for r in records if r["split"] == d], baseline, other, n_resamples=2000, seed=args.seed)
                for d in args.dev
            },
        }

    summary = {
        "schema": "s22-tokenizer-ablation-v1",
        "data": str(args.data),
        "train": args.train,
        "dev": args.dev,
        "dedup_train_utterances": len(dedup_texts),
        "steps": args.steps,
        "batch_frames": args.batch_frames,
        "seed": args.seed,
        "augment": args.augment,
        "lexical_wer_summary": lexical_summary,
        "paired_bootstrap": bootstraps,
        "arms": arms_info,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== S2.2 TOKENIZER ABLATION SUMMARY ===")
    print(json.dumps({"lexical_wer_summary": lexical_summary, "paired_bootstrap": bootstraps}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
