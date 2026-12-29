"""S0.3 · CPU tokenizer study (BPE and Unigram at V=256, 384, optional 512).

Trains SentencePiece models on deduplicated French acoustic text with strict contract:
  - pad_id=0 (CTC blank/pad), unk_id=1, bos_id=-1, eos_id=-1
  - normalization_rule_name="identity" (preserves exact fr-v1 NFC UTF-8)
  - Artifacts named by algorithm, vocab size, and SHA-256 prefix: {algo}{vocab}-{sha8}.model

Diagnostics reported per model:
  - ▁ word-start piece count & ratio
  - Coverage of recognised French clitic elisions
  - SentencePiece internal normalisation & round-trip decode fidelity
  - CTC feasibility at 40 ms: T40 = ceil(n / 4), U = len(ids), R = consecutive repeats,
    flagging U + R > T40, empty targets, and <unk> occurrences (never hidden via zero_infinity)
  - Quantiles P50 / P95 / P99 / max of (U + R) / T40, tokens/s, tokens/word, fast-speech subgroup
  - Descriptive T80 = ceil(T40 / 2) ratio (NEVER used to exclude valid 40 ms examples!)

Usage:
  python train/study_tokenizers.py --train-index FEATS/fr.index.json --out reports/tokenizers \
      [--eval-index FEATS/fr-dev.index.json] [--vocabs 256 384] [--algos bpe unigram]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tiny_eco.text_fr import CLITICS, CONTRACT_VERSION, FR_CORE_LETTERS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_tokenizer(
    texts: list[str],
    out_dir: Path,
    *,
    algo: str,
    vocab_size: int,
    character_coverage: float = 1.0,
    required_chars: str | None = None,
    split_by_unicode_script: bool = True,
) -> tuple[Path, str]:
    """Train a single SentencePiece BPE or Unigram model and name it by algo, vocab, and hash."""
    if algo not in ("bpe", "unigram"):
        raise ValueError(f"Unsupported algorithm {algo!r}; expected 'bpe' or 'unigram'")
    dedup = sorted({unicodedata.normalize("NFC", t.strip()) for t in texts if t and t.strip()})
    if not dedup:
        raise ValueError("Cannot train tokenizer on empty text corpus")

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        txt_file = tmp_path / "train_dedup.txt"
        txt_file.write_text("\n".join(dedup) + "\n", encoding="utf-8")
        prefix = tmp_path / f"{algo}{vocab_size}"
        sp_kwargs = dict(
            input=str(txt_file),
            model_prefix=str(prefix),
            vocab_size=vocab_size,
            model_type=algo,
            character_coverage=character_coverage,
            normalization_rule_name="identity",
            add_dummy_prefix=True,
            remove_extra_whitespaces=True,
            split_by_unicode_script=split_by_unicode_script,
            pad_id=0,
            unk_id=1,
            bos_id=-1,
            eos_id=-1,
            hard_vocab_limit=False,
            minloglevel=2,
        )
        if required_chars:
            sp_kwargs["required_chars"] = required_chars
        spm.SentencePieceTrainer.train(**sp_kwargs)
        model_tmp = Path(f"{prefix}.model")
        vocab_tmp = Path(f"{prefix}.vocab")
        digest = sha256_file(model_tmp)
        final_model = out_dir / f"{algo}{vocab_size}-{digest[:8]}.model"
        final_vocab = out_dir / f"{algo}{vocab_size}-{digest[:8]}.vocab"
        shutil.copyfile(model_tmp, final_model)
        shutil.copyfile(vocab_tmp, final_vocab)
    return final_model, digest


def evaluate_tokenizer(
    model_path: Path,
    items: list[dict],
    *,
    fast_wps_threshold: float = 3.5,
) -> dict:
    """Measure coverage, round-trip fidelity, elision pieces, and 40 ms CTC feasibility."""
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    vocab_size = sp.get_piece_size()
    pieces = [sp.id_to_piece(i) for i in range(vocab_size)]
    word_start_pieces = [p for p in pieces[2:] if p.startswith("▁")]

    # Verify reserved IDs
    assert sp.pad_id() == 0, f"Expected pad_id=0, got {sp.pad_id()}"
    assert sp.unk_id() == 1, f"Expected unk_id=1, got {sp.unk_id()}"
    assert sp.bos_id() == -1, f"Expected bos_id=-1, got {sp.bos_id()}"
    assert sp.eos_id() == -1, f"Expected eos_id=-1, got {sp.eos_id()}"

    # Check elision coverage (whether each clitic is represented as a single piece or clean multi-piece with no <unk>)
    elision_info = {}
    for cl in CLITICS:
        enc = sp.encode(cl)
        elision_info[cl] = {
            "ids": enc,
            "pieces": [sp.id_to_piece(i) for i in enc],
            "single_piece": len(enc) == 1,
            "has_unk": sp.unk_id() in enc,
            "roundtrip_ok": sp.decode(enc) == cl,
        }

    ratios_40: list[float] = []
    ratios_80_descriptive: list[float] = []
    fast_ratios_40: list[float] = []
    tokens_per_sec: list[float] = []
    tokens_per_word: list[float] = []

    empty_count = 0
    unk_utterances = 0
    unk_tokens = 0
    roundtrip_mismatches = 0
    infeasible_t40 = []
    descriptive_over_t80 = 0
    total_tokens = 0
    total_words = 0

    for idx, it in enumerate(items):
        text = unicodedata.normalize("NFC", it.get("text") or "")
        n_mel = int(it["n"])
        t40 = math.ceil(n_mel / 4)
        t80 = math.ceil(t40 / 2)
        dur_s = n_mel / 100.0
        words = text.split()

        ids = sp.encode(text)
        u = len(ids)
        r = sum(a == b for a, b in zip(ids, ids[1:]))
        need = u + r
        total_tokens += u
        total_words += len(words)

        if u == 0:
            empty_count += 1
        unk_here = sum(1 for t in ids if t == sp.unk_id())
        if unk_here:
            unk_utterances += 1
            unk_tokens += unk_here
        if sp.decode(ids) != text:
            roundtrip_mismatches += 1

        ratio40 = (need / t40) if t40 > 0 else float("inf")
        ratio80 = (need / t80) if t80 > 0 else float("inf")
        ratios_40.append(ratio40)
        ratios_80_descriptive.append(ratio80)
        if dur_s > 0:
            tokens_per_sec.append(u / dur_s)
            if (len(words) / dur_s) >= fast_wps_threshold:
                fast_ratios_40.append(ratio40)
        if words:
            tokens_per_word.append(u / len(words))

        if need > t40:
            infeasible_t40.append({"id": it.get("id", idx), "n_mel": n_mel, "T40": t40, "U": u, "R": r, "U_plus_R": need})
        if need > t80:
            descriptive_over_t80 += 1

    def quantiles(vals: list[float]) -> dict | None:
        if not vals:
            return None
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(arr)),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
            "max": round(float(arr.max()), 4),
            "mean": round(float(arr.mean()), 4),
        }

    return {
        "model_file": model_path.name,
        "sha256": sha256_file(model_path),
        "vocab_size": vocab_size,
        "normalizer_contract": CONTRACT_VERSION,
        "sp_normalization_rule": "identity",
        "word_start_pieces_count": len(word_start_pieces),
        "word_start_pieces_ratio": round(len(word_start_pieces) / max(1, vocab_size - 2), 4),
        "elisions_single_piece": sum(1 for v in elision_info.values() if v["single_piece"]),
        "elisions_total": len(elision_info),
        "elisions": elision_info,
        "utterances": len(items),
        "empty_sequences": empty_count,
        "unk_utterances": unk_utterances,
        "unk_tokens": unk_tokens,
        "roundtrip_mismatches": roundtrip_mismatches,
        "infeasible_t40_count": len(infeasible_t40),
        "infeasible_t40_examples": infeasible_t40[:20],
        "ratio_u_plus_r_over_t40": quantiles(ratios_40),
        "ratio_u_plus_r_over_t80_descriptive_only": {
            "note": "Descriptive only: R0 applies NO CTC at 80 ms; never filter valid 40 ms examples on T80.",
            "over_t80_count": descriptive_over_t80,
            "quantiles": quantiles(ratios_80_descriptive),
        },
        "fast_speech_subgroup": {
            "threshold_words_per_sec": fast_wps_threshold,
            "ratio_u_plus_r_over_t40": quantiles(fast_ratios_40),
        },
        "tokens_per_second": quantiles(tokens_per_sec),
        "tokens_per_word": round(total_tokens / max(1, total_words), 4),
    }


def run_study(
    train_items: list[dict],
    eval_items: list[dict],
    out_dir: Path,
    *,
    algos: tuple[str, ...] = ("bpe", "unigram"),
    vocabs: tuple[int, ...] = (256, 384),
    synthetic_smoke_only: bool = False,
    held_out_eval: bool = True,
    ensure_fr_core_chars: bool = True,
    split_by_unicode_script: bool = True,
) -> dict:
    train_texts = [it["text"] for it in train_items if it.get("text")]
    req_chars = "".join(sorted(FR_CORE_LETTERS)) + "'" if ensure_fr_core_chars else None
    results = []
    for algo in algos:
        for vocab in vocabs:
            model_path, _ = train_tokenizer(
                train_texts,
                out_dir,
                algo=algo,
                vocab_size=vocab,
                required_chars=req_chars,
                split_by_unicode_script=split_by_unicode_script,
            )
            metrics = evaluate_tokenizer(model_path, eval_items)
            metrics["algo"] = algo
            metrics["requested_vocab"] = vocab
            metrics["ensure_fr_core_chars"] = ensure_fr_core_chars
            metrics["split_by_unicode_script"] = split_by_unicode_script
            results.append(metrics)

    report = {
        "schema": "tokenizer-study-v1",
        "synthetic_smoke_only": synthetic_smoke_only,
        "held_out_eval": held_out_eval,
        "in_sample_diagnostic_only": not held_out_eval,
        "scientific_choice_valid": (not synthetic_smoke_only) and held_out_eval,
        "train_utterances": len(train_items),
        "eval_utterances": len(eval_items),
        "models": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer_study.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description="S0.3 CPU tokenizer study (BPE/Unigram 256/384).")
    ap.add_argument("--train-index", required=True, type=Path, help="Train .index.json")
    ap.add_argument("--eval-index", type=Path, help="Held-out dev .index.json (omitting marks study as in-sample diagnostic only)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--algos", nargs="+", default=["bpe", "unigram"], choices=["bpe", "unigram"])
    ap.add_argument("--vocabs", nargs="+", type=int, default=[256, 384])
    ap.add_argument("--no-required-fr-chars", action="store_true", help="Do not force all 42 French core letters into the vocab")
    ap.add_argument("--merge-apostrophe", action="store_true", help="Set split_by_unicode_script=False so French elided clitics (l', d', qu', ...) can merge as single pieces")
    ap.add_argument("--synthetic-smoke", action="store_true", help="Mark output as synthetic smoke test only")
    args = ap.parse_args()

    train_items = json.loads(args.train_index.read_text(encoding="utf-8"))
    same_index = args.eval_index is not None and args.eval_index.resolve() == args.train_index.resolve()
    held_out = args.eval_index is not None and not same_index
    eval_items = json.loads(args.eval_index.read_text(encoding="utf-8")) if held_out else train_items
    report = run_study(
        train_items,
        eval_items,
        args.out,
        algos=tuple(args.algos),
        vocabs=tuple(args.vocabs),
        synthetic_smoke_only=args.synthetic_smoke,
        held_out_eval=held_out,
        ensure_fr_core_chars=not args.no_required_fr_chars,
        split_by_unicode_script=not args.merge_apostrophe,
    )
    print(json.dumps({
        "synthetic_smoke_only": report["synthetic_smoke_only"],
        "models": [
            {
                "file": m["model_file"],
                "algo": m["algo"],
                "vocab": m["vocab_size"],
                "infeasible_t40": m["infeasible_t40_count"],
                "unk_tokens": m["unk_tokens"],
                "roundtrip_mismatches": m["roundtrip_mismatches"],
                "tokens_per_word": m["tokens_per_word"],
                "p99_t40": m["ratio_u_plus_r_over_t40"]["p99"] if m["ratio_u_plus_r_over_t40"] else None,
            }
            for m in report["models"]
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
