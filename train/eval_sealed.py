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


def resolve_tokenizer(model_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    card_path = model_dir / "model.json"
    if card_path.is_file():
        card = json.loads(card_path.read_text(encoding="utf-8"))
        if card.get("tokenizer") and (model_dir / card["tokenizer"]).is_file():
            return model_dir / card["tokenizer"]
    for candidate in sorted(model_dir.glob("*.model")):
        return candidate
    raise FileNotFoundError(f"No SentencePiece tokenizer .model found in {model_dir}")


def evaluate_sealed(args) -> dict:
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite existing sealed round report: {out_path}")

    import sentencepiece as spm
    import torch
    from common import load_start
    from train_encoder import Split, length_batches, normalise

    model_dir = Path(args.model)
    data_dir = Path(args.data)
    start = load_start(model_dir)
    sp_path = resolve_tokenizer(model_dir, Path(args.tokenizer) if args.tokenizer else None)
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    device = torch.device(args.device)
    encoder = start["encoder"].to(device).eval()
    mean = start["mean"].to(device)
    std = start["std"].to(device)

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
                best = logits.argmax(-1).cpu()
                out_len = encoder.output_lengths(n).cpu()
                for i, it in enumerate(items):
                    ids = torch.unique_consecutive(best[i, : out_len[i]])
                    hyp_raw = sp.decode([t for t in ids.tolist() if t != 0])
                    ref_raw = it["text"]
                    if args.lang == "fr":
                        hyp = acoustic_to_lexical(hyp_raw)
                        ref = acoustic_to_lexical(ref_raw)
                    else:
                        hyp = hyp_raw
                        ref = ref_raw
                    records.append({
                        "corpus": name,
                        "ref": ref,
                        "hyp": hyp,
                        "duration_s": it["n"] / 100.0,
                    })

    scores = score_corpus(records, cer_include_spaces=True)
    report = {
        "round_id": args.round_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sealed": True,
        "lang": args.lang,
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
    ap.add_argument("--tokenizer", help="Explicit SentencePiece .model path")
    ap.add_argument("--lang", choices=["fr", "en"], default="fr")
    ap.add_argument("--batch-frames", type=int, default=120000)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    report = evaluate_sealed(args)
    print(json.dumps({"round_id": report["round_id"], "wer": report["scores"]["wer"], "hashes": report["hashes"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
