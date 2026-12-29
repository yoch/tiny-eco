"""Sealed test evaluation for a frozen milestone.

Kept strictly separate from train/train_encoder.py so routine training runs never mount
or read the sealed test split. Records cryptographic hashes of the model, tokenizer,
scorer, configuration, and test manifest, and refuses to overwrite an existing round report.

Usage:
  python train/eval_sealed.py --round-id R0-test-1 --model runs/final --data sealed_feats \
      --test fr-test --out reports/sealed/R0-test-1.json [--lang fr] [--tokenizer PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tiny_eco.scoring_fr import SCORER_VERSION, score_corpus
from tiny_eco.text_fr import CONTRACT_VERSION, acoustic_to_lexical


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_tokenizer(model_dir: Path, start: dict, explicit: Path | None) -> Path:
    default_tok = Path(start["pieces"])
    if explicit is None:
        return default_tok
    import sentencepiece as spm
    sp_default = spm.SentencePieceProcessor(model_file=str(default_tok))
    sp_explicit = spm.SentencePieceProcessor(model_file=str(explicit))
    p_def = [sp_default.id_to_piece(i) for i in range(sp_default.get_piece_size())]
    p_exp = [sp_explicit.id_to_piece(i) for i in range(sp_explicit.get_piece_size())]
    if p_def != p_exp:
        raise ValueError(f"Explicit --tokenizer {explicit} does not match checkpoint tokenizer {default_tok}")
    return explicit


def evaluate_sealed(args) -> dict:
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite existing sealed round report: {out_path}")

    import sentencepiece as spm
    import torch
    from common import attention_is_trained, load_start, new_head
    from tiny_eco.attention import LocalHeadAttention
    from tiny_eco.head import HeadReader
    from train_encoder import Split, length_batches, normalise

    model_dir = Path(args.model)
    data_dir = Path(args.data)
    start = load_start(model_dir)
    sp_path = resolve_tokenizer(model_dir, start, Path(args.tokenizer) if args.tokenizer else None)
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    device = torch.device(args.device)
    encoder = start["encoder"].to(device).eval()
    mean = start["mean"].to(device)
    std = start["std"].to(device)

    has_head = start["head"] is not None
    has_attention = attention_is_trained(start["attention"])
    decoder_mode = args.decoder
    if decoder_mode == "head-greedy" and not has_head:
        raise SystemExit("--decoder head-greedy requested, but checkpoint has no trained head")
    if decoder_mode == "greedy-ctc" and has_head and not args.allow_encoder_only:
        raise SystemExit(
            "Checkpoint contains a trained head (and possibly attention), which --decoder greedy-ctc ignores. "
            "Pass --decoder head-greedy to evaluate encoder+head(+attention), or pass --allow-encoder-only "
            "to explicitly score raw encoder greedy CTC."
        )

    head_reader = None
    attention = None
    grab = {}
    blank_penalty = args.blank_penalty
    blank_penalty_source = "cli"
    if blank_penalty is None:
        card_path = model_dir / "model.json"
        if card_path.is_file():
            card = json.loads(card_path.read_text(encoding="utf-8"))
            if "file_reader" in card and "blank_penalty" in card["file_reader"]:
                blank_penalty = float(card["file_reader"]["blank_penalty"])
                blank_penalty_source = "model.json:file_reader.blank_penalty"
            elif "head" in card and "no_sound_score" in card["head"]:
                blank_penalty = float(card["head"]["no_sound_score"])
                blank_penalty_source = "model.json:head.no_sound_score"
        if blank_penalty is None:
            blank_penalty = 0.5
            blank_penalty_source = "default"

    if decoder_mode == "head-greedy":
        head = new_head(start, encoder).eval()
        head.load_state_dict(start["head"])
        head_reader = HeadReader(head, penalty=blank_penalty)
        encoder.head.register_forward_pre_hook(lambda _mod, inp: grab.__setitem__("rows", inp[0]))
        if start["attention"] is not None:
            attention = LocalHeadAttention(start["architecture"]["d"]).to(device).eval()
            attention.load_state_dict(start["attention"])

    scorer_file = Path(__file__).resolve().parent.parent / "src" / "tiny_eco" / "scoring_fr.py"
    weight_file = model_dir / "tiny-eco.pt" if (model_dir / "tiny-eco.pt").is_file() else model_dir / "last.pt"

    hashes = {
        "weights": sha256_file(weight_file),
        "tokenizer": sha256_file(sp_path),
        "scorer": sha256_file(scorer_file),
    }
    if args.manifest:
        hashes["manifest"] = sha256_file(Path(args.manifest))
    if args.config:
        hashes["config"] = sha256_file(Path(args.config))

    records = []
    split_hashes = {}
    with torch.no_grad():
        for name in args.test:
            idx_path = data_dir / f"{name}.index.json"
            split_hashes[name] = sha256_file(idx_path)
            split = Split(data_dir, name)
            for items in length_batches(split.index, args.batch_frames, shuffle=False):
                x, n = split.batch(items)
                x, n = x.to(device), n.to(device)
                logits = encoder(normalise(x, n, mean, std), n)
                out_len = encoder.output_lengths(n)
                if decoder_mode == "head-greedy":
                    rows = grab.pop("rows")
                    attended = attention(rows, out_len) if attention is not None else rows
                    logits_np = logits.float().cpu().numpy()
                    rows_np = attended.float().cpu().numpy()
                    out_len_cpu = out_len.cpu().tolist()
                    for i, it in enumerate(items):
                        t_len = int(out_len_cpu[i])
                        piece_ids = head_reader.ids(rows_np[i, :t_len], base=logits_np[i, :t_len])
                        hyp_raw = sp.decode(piece_ids)
                        ref_raw = it["text"]
                        hyp = acoustic_to_lexical(hyp_raw) if args.lang == "fr" else hyp_raw
                        ref = acoustic_to_lexical(ref_raw) if args.lang == "fr" else ref_raw
                        records.append({"corpus": name, "ref": ref, "hyp": hyp, "duration_s": it["n"] / 100.0})
                else:
                    best = logits.argmax(-1).cpu()
                    out_len_cpu = out_len.cpu()
                    for i, it in enumerate(items):
                        ids = torch.unique_consecutive(best[i, : out_len_cpu[i]])
                        hyp_raw = sp.decode([t for t in ids.tolist() if t != 0])
                        ref_raw = it["text"]
                        hyp = acoustic_to_lexical(hyp_raw) if args.lang == "fr" else hyp_raw
                        ref = acoustic_to_lexical(ref_raw) if args.lang == "fr" else ref_raw
                        records.append({"corpus": name, "ref": ref, "hyp": hyp, "duration_s": it["n"] / 100.0})

    scores = score_corpus(records, cer_include_spaces=True)
    report = {
        "round_id": args.round_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sealed": True,
        "lang": args.lang,
        "decoder": decoder_mode,
        "decoding_settings": {
            "blank_penalty": blank_penalty if decoder_mode == "head-greedy" else 0.0,
            "blank_penalty_source": blank_penalty_source if decoder_mode == "head-greedy" else "n/a",
            "device": str(device),
            "batch_frames": args.batch_frames,
        },
        "evaluated_components": {
            "encoder": True,
            "head": decoder_mode == "head-greedy",
            "attention": decoder_mode == "head-greedy" and has_attention,
            "lexicon": False,
            "word_context": False,
        },
        "checkpoint_has_head": has_head,
        "checkpoint_has_attention": has_attention,
        "normalizer": CONTRACT_VERSION if args.lang == "fr" else "en-upstream",
        "scorer_version": SCORER_VERSION,
        "model": str(model_dir),
        "test_splits": args.test,
        "hashes": hashes,
        "split_index_hashes": split_hashes,
        "architecture": start["architecture"],
        "scores": scores,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description="Sealed test evaluation for a frozen milestone.")
    ap.add_argument("--round-id", required=True, help="Unique identifier for this sealed evaluation round")
    ap.add_argument("--model", required=True, help="Frozen model directory (tiny-eco.pt or last.pt)")
    ap.add_argument("--data", required=True, help="Isolated directory holding sealed test features")
    ap.add_argument("--test", nargs="+", required=True, help="Sealed test split names")
    ap.add_argument("--out", required=True, help="Output JSON report path (refuses overwrite)")
    ap.add_argument("--manifest", help="Optional sealed test manifest JSONL to hash")
    ap.add_argument("--config", help="Optional experiment config JSON to hash")
    ap.add_argument("--tokenizer", help="Explicit SentencePiece .model path (must match checkpoint tokenizer)")
    ap.add_argument("--decoder", choices=["greedy-ctc", "head-greedy"], default="greedy-ctc")
    ap.add_argument("--allow-encoder-only", action="store_true", help="Allow greedy-ctc even when checkpoint contains a trained head")
    ap.add_argument("--blank-penalty", type=float, default=None, help="Blank penalty for --decoder head-greedy (defaults to model.json file_reader.blank_penalty, else 0.5)")
    ap.add_argument("--lang", choices=["fr", "en"], default="fr")
    ap.add_argument("--batch-frames", type=int, default=120000)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    report = evaluate_sealed(args)
    print(json.dumps({"round_id": report["round_id"], "decoder": report["decoder"], "wer": report["scores"]["wer"], "hashes": report["hashes"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
