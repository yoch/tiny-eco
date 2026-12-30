#!/usr/bin/env python3
"""Evaluate one or more PyTorch encoder runs (last.pt) on prepared dev splits and emit per-clip JSONL
directly consumable by `scripts/eval_s2_bootstrap.py` for paired cluster bootstrap 95% CIs.

Usage:
  .venv/bin/python scripts/eval_encoder_per_clip.py \
      --data feats/s2_fr \
      --splits mlsdev-dev fleursval-dev voxpopuli_dev_00-dev \
      --models E1=runs/s21_120h/E1_s101 E3=runs/s21_120h/E3_s101 \
      --out reports/s21_multidomain/per_clip_e1_vs_e3.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from tiny_eco.model import TinyEco
from tiny_eco.scoring_fr import edit_counts
from tiny_eco.text_fr import acoustic_to_lexical
from train_encoder import Split, length_batches, normalise


def load_encoder_run(run_dir: Path, device: torch.device):
    ckpt = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    a = ckpt["args"]
    sp_file = run_dir / a.get("tokenizer_file", f"bpe{a['vocab']}.model")
    sp = spm.SentencePieceProcessor(model_file=str(sp_file))
    stats = json.loads((run_dir / "stats.json").read_text(encoding="utf-8"))
    mean = torch.tensor(stats["mean"], device=device, dtype=torch.float32)
    std = torch.tensor(stats["std"], device=device, dtype=torch.float32)
    model = TinyEco(
        a["vocab"], a["d"], a["layers"], a["factor"], k=a["kernel"],
        squeeze=a.get("squeeze"), inter=a.get("inter"), dropout=0.0,
        branch_scale=a.get("branch_scale", 1.0), causal=a.get("streaming", False),
        share=a.get("share"), ff_mult=a.get("ff_mult", 4.0),
        selfcond=a.get("selfcond", False), full_rate_middle=a.get("full_rate_middle", False),
    ).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, sp, mean, std


def _row_key(it: dict) -> tuple[int, int, str]:
    """Unique per-recording key (handles corpora like FLEURS where multiple speakers share the same sentence ID)."""
    return (int(it["off"]), int(it["n"]), str(it.get("id", "")))


def _load_speaker_map(data_dir: Path, split_name: str) -> dict[str, str]:
    """Load optional speaker_id metadata from companion .provenance.jsonl (e.g. cv_fr_dev-dev.provenance.jsonl)."""
    prov_path = data_dir / f"{split_name}.provenance.jsonl"
    spk_by_id: dict[str, str] = {}
    if not prov_path.is_file():
        return spk_by_id
    for ln in prov_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec.get("id") and rec.get("speaker_id"):
            spk_by_id[str(rec["id"])] = str(rec["speaker_id"])
    return spk_by_id


@torch.no_grad()
def infer_split(model, sp, mean, std, split: Split, device: torch.device, max_frames: int = 120000) -> dict[tuple[int, int, str], str]:
    preds: dict[tuple[int, int, str], str] = {}
    for items in length_batches(split.index, max_frames, shuffle=False):
        x, n = split.batch(items)
        x, n = x.to(device), n.to(device)
        logits = model(normalise(x, n, mean, std), n)
        best = logits.argmax(-1).cpu()
        out_len = model.output_lengths(n).cpu()
        for i, it in enumerate(items):
            ids = torch.unique_consecutive(best[i, : out_len[i]])
            hyp_ac = sp.decode([t for t in ids.tolist() if t != 0])
            preds[_row_key(it)] = acoustic_to_lexical(hyp_ac)
    return preds


def main():
    ap = argparse.ArgumentParser(description="Evaluate multiple encoder checkpoints into paired per-clip JSONL.")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="LABEL=RUN_DIR pairs (e.g. E1=runs/x/E1_s101)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    model_specs: list[tuple[str, Path]] = []
    for spec in args.models:
        label, sep, p = spec.partition("=")
        if not sep:
            raise SystemExit(f"Expected LABEL=RUN_DIR, got {spec!r}")
        model_specs.append((label, Path(p)))

    splits = {name: Split(args.data, name) for name in args.splits}
    speaker_maps = {name: _load_speaker_map(args.data, name) for name in args.splits}
    preds_by_model: dict[str, dict[str, dict[tuple[int, int, str], str]]] = {label: {} for label, _ in model_specs}

    for label, run_dir in model_specs:
        model, sp, mean, std = load_encoder_run(run_dir, device)
        for sname, sp_obj in splits.items():
            preds_by_model[label][sname] = infer_split(model, sp, mean, std, sp_obj, device)
        del model

    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = {label: {} for label, _ in model_specs}
    with args.out.open("w", encoding="utf-8") as fh:
        for sname, sp_obj in splits.items():
            err_by = {label: 0 for label, _ in model_specs}
            tot_w = 0
            spk_map = speaker_maps[sname]
            for it in sp_obj.index:
                cid = str(it["id"])
                rk = _row_key(it)
                ref_lex = acoustic_to_lexical(it["text"])
                ref_w = ref_lex.split()
                tot_w += len(ref_w)
                pdict = {}
                for label, _ in model_specs:
                    hyp = preds_by_model[label][sname][rk]
                    pdict[label] = hyp
                    err_by[label] += edit_counts(ref_w, hyp.split()).errors
                fh.write(json.dumps({
                    "split": sname,
                    "id": cid,
                    "row_offset": int(it["off"]),
                    "speaker_id": it.get("speaker_id") or spk_map.get(cid),
                    "n_frames": it["n"],
                    "ref_acoustic": it["text"],
                    "ref_lexical": ref_lex,
                    "preds": pdict,
                }, ensure_ascii=False) + "\n")
            for label, _ in model_specs:
                summary[label][sname] = round(100.0 * err_by[label] / max(1, tot_w), 3)

    for label in summary:
        vals = list(summary[label].values())
        summary[label]["macro_lexical_wer_pct"] = round(sum(vals) / max(1, len(vals)), 3)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
