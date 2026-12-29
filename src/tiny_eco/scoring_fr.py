"""French ASR scoring and diagnostic metrics.

Implements:
  - Exact Levenshtein alignment counts (substitutions, deletions, insertions, hits)
  - Micro WER and per-corpus / unweighted macro WER
  - Micro CER on NFC characters with declared space convention
  - Empty-reference silence hallucination accounting (insertions and false detections/hour)
  - Orthographic vs lexical WER without injecting reference hyphens into hypotheses + hyphen cost
  - Sub-scores by diagnostic tag with segment & word counts
  - Multi-reference diagnostic scoring for intrinsically ambiguous segments
  - Fixed-list Oracle@K computation
  - Optional versioned phonemizer PER hook (honestly reports unavailability when binary is missing)
"""
from __future__ import annotations

import shutil
import subprocess
import unicodedata
from dataclasses import dataclass

SCORER_VERSION = "fr-scorer-v1"


@dataclass(frozen=True)
class EditCounts:
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_len: int
    hyp_len: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def __add__(self, other: "EditCounts") -> "EditCounts":
        return EditCounts(
            substitutions=self.substitutions + other.substitutions,
            deletions=self.deletions + other.deletions,
            insertions=self.insertions + other.insertions,
            hits=self.hits + other.hits,
            ref_len=self.ref_len + other.ref_len,
            hyp_len=self.hyp_len + other.hyp_len,
        )


def edit_counts(ref_seq, hyp_seq) -> EditCounts:
    """Compute exact (S, D, I, hits) via minimum edit distance."""
    n = len(ref_seq)
    m = len(hyp_seq)
    # dp[i][j] = (errors, S, D, I)
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        r = ref_seq[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            h = hyp_seq[j - 1]
            if r == h:
                row[j] = prev[j - 1]
            else:
                e_sub, s_sub, d_sub, i_sub = prev[j - 1]
                e_del, s_del, d_del, i_del = prev[j]
                e_ins, s_ins, d_ins, i_ins = row[j - 1]
                c_sub = (e_sub + 1, s_sub + 1, d_sub, i_sub)
                c_del = (e_del + 1, s_del, d_del + 1, i_del)
                c_ins = (e_ins + 1, s_ins, d_ins, i_ins + 1)
                best = c_sub
                if c_del[0] < best[0]:
                    best = c_del
                if c_ins[0] < best[0]:
                    best = c_ins
                row[j] = best
    _, subs, dels, ins = dp[n][m]
    hits = n - subs - dels
    return EditCounts(subs, dels, ins, hits, n, m)


def _nfc_chars(text: str, include_spaces: bool) -> list[str]:
    norm = unicodedata.normalize("NFC", " ".join(text.split()))
    if not include_spaces:
        norm = norm.replace(" ", "")
    return list(norm)


def _safe_rate(errors: int, ref_len: int) -> float | None:
    return (errors / ref_len) if ref_len > 0 else None


def score_corpus(records: list[dict], *, cer_include_spaces: bool = True) -> dict:
    """Compute micro/macro WER, NFC CER, silence false detections, and per-tag sub-scores."""
    zero = EditCounts(0, 0, 0, 0, 0, 0)
    total_w = zero
    total_c = zero

    corpus_w: dict[str, EditCounts] = {}
    corpus_c: dict[str, EditCounts] = {}
    corpus_n: dict[str, int] = {}

    tag_w: dict[str, EditCounts] = {}
    tag_n: dict[str, int] = {}

    silence_segments = 0
    silence_insertions = 0
    silence_seconds = 0.0

    for rec in records:
        corpus = str(rec.get("corpus") or "default")
        ref_str = unicodedata.normalize("NFC", rec.get("ref") or "")
        hyp_str = unicodedata.normalize("NFC", rec.get("hyp") or "")
        ref_words = ref_str.split()
        hyp_words = hyp_str.split()

        wc = edit_counts(ref_words, hyp_words)
        cc = edit_counts(_nfc_chars(ref_str, cer_include_spaces), _nfc_chars(hyp_str, cer_include_spaces))

        total_w = total_w + wc
        total_c = total_c + cc

        corpus_w[corpus] = corpus_w.get(corpus, zero) + wc
        corpus_c[corpus] = corpus_c.get(corpus, zero) + cc
        corpus_n[corpus] = corpus_n.get(corpus, 0) + 1

        if not ref_words:
            silence_segments += 1
            silence_insertions += wc.insertions
            silence_seconds += float(rec.get("duration_s") or 0.0)

        for tag in rec.get("tags") or ():
            tag_w[tag] = tag_w.get(tag, zero) + wc
            tag_n[tag] = tag_n.get(tag, 0) + 1

    by_corpus = {}
    macro_wer_vals = []
    macro_cer_vals = []
    for corpus in sorted(corpus_w):
        cw = corpus_w[corpus]
        cc = corpus_c[corpus]
        w_rate = _safe_rate(cw.errors, cw.ref_len)
        c_rate = _safe_rate(cc.errors, cc.ref_len)
        if w_rate is not None:
            macro_wer_vals.append(w_rate)
        if c_rate is not None:
            macro_cer_vals.append(c_rate)
        by_corpus[corpus] = {
            "segments": corpus_n[corpus],
            "ref_words": cw.ref_len,
            "errors": cw.errors,
            "substitutions": cw.substitutions,
            "deletions": cw.deletions,
            "insertions": cw.insertions,
            "wer": w_rate,
            "ref_chars": cc.ref_len,
            "cer": c_rate,
        }

    by_tag = {}
    for tag in sorted(tag_w):
        tw = tag_w[tag]
        by_tag[tag] = {
            "segments": tag_n[tag],
            "ref_words": tw.ref_len,
            "errors": tw.errors,
            "substitutions": tw.substitutions,
            "deletions": tw.deletions,
            "insertions": tw.insertions,
            "wer": _safe_rate(tw.errors, tw.ref_len),
        }

    silence_hours = silence_seconds / 3600.0
    fd_per_hour = (silence_insertions / silence_hours) if silence_hours > 0 else None

    return {
        "scorer_version": SCORER_VERSION,
        "segments": len(records),
        "wer": {
            "micro": _safe_rate(total_w.errors, total_w.ref_len),
            "macro_by_corpus": (sum(macro_wer_vals) / len(macro_wer_vals)) if macro_wer_vals else None,
            "errors": total_w.errors,
            "substitutions": total_w.substitutions,
            "deletions": total_w.deletions,
            "insertions": total_w.insertions,
            "hits": total_w.hits,
            "ref_words": total_w.ref_len,
        },
        "cer": {
            "include_spaces": cer_include_spaces,
            "micro": _safe_rate(total_c.errors, total_c.ref_len),
            "macro_by_corpus": (sum(macro_cer_vals) / len(macro_cer_vals)) if macro_cer_vals else None,
            "errors": total_c.errors,
            "ref_chars": total_c.ref_len,
        },
        "silence": {
            "segments": silence_segments,
            "insertions": silence_insertions,
            "hours": silence_hours,
            "false_detections_per_hour": fd_per_hour,
        },
        "by_corpus": by_corpus,
        "by_tag": by_tag,
    }


def score_orth_vs_lexical(items: list[dict]) -> dict:
    """Compare displayed hypotheses against `orth` (without inserting reference hyphens) and `lexical`."""
    zero = EditCounts(0, 0, 0, 0, 0, 0)
    orth_c = zero
    lex_c = zero
    folded_c = zero

    for it in items:
        orth_ref = unicodedata.normalize("NFC", it["orth"]).split()
        lex_ref = unicodedata.normalize("NFC", it["lexical"]).split()
        folded_ref = unicodedata.normalize("NFC", it["orth"].replace("-", " ")).split()
        hyp = unicodedata.normalize("NFC", it["hyp"]).split()
        orth_c = orth_c + edit_counts(orth_ref, hyp)
        lex_c = lex_c + edit_counts(lex_ref, hyp)
        folded_c = folded_c + edit_counts(folded_ref, hyp)

    orth_wer = _safe_rate(orth_c.errors, orth_c.ref_len)
    lex_wer = _safe_rate(lex_c.errors, lex_c.ref_len)
    folded_wer = _safe_rate(folded_c.errors, folded_c.ref_len)
    hyphen_cost = (orth_wer - folded_wer) if (orth_wer is not None and folded_wer is not None) else None

    return {
        "segments": len(items),
        "orth_wer": orth_wer,
        "lexical_wer": lex_wer,
        "hyphen_folded_wer": folded_wer,
        "hyphen_cost_wer": hyphen_cost,
        "orth_ref_words": orth_c.ref_len,
        "lexical_ref_words": lex_c.ref_len,
    }


def score_multi_ref(items: list[dict]) -> dict:
    """Dedicated diagnostic accepting multiple justified references on intrinsically ambiguous segments."""
    total_err = 0
    total_ref = 0
    ambiguous = 0
    for it in items:
        if it.get("ambiguous"):
            ambiguous += 1
        hyp = unicodedata.normalize("NFC", it["hyp"]).split()
        refs = [unicodedata.normalize("NFC", r).split() for r in it["refs"]]
        if not refs:
            continue
        best = min(
            (edit_counts(r, hyp) for r in refs),
            key=lambda c: (c.errors, c.errors / max(1, c.ref_len)),
        )
        total_err += best.errors
        total_ref += best.ref_len
    return {
        "segments": len(items),
        "ambiguous_segments": ambiguous,
        "errors": total_err,
        "ref_words": total_ref,
        "wer": _safe_rate(total_err, total_ref),
    }


def oracle_wer(segments: list[dict], k: int | None = None) -> dict:
    """Oracle@K over a fixed ordered N-best list per segment.

    Each segment has {"ref": str, "nbest": list[str]}.
    Never combines different searches; for a single ordered list, oracle@32 <= oracle@8 <= top1.
    """
    total_err = 0
    total_ref = 0
    effective_ks = []
    for seg in segments:
        ref = unicodedata.normalize("NFC", seg["ref"]).split()
        cands = seg["nbest"][:k] if k is not None else seg["nbest"]
        effective_ks.append(len(cands))
        if not cands:
            best_err = len(ref)
        else:
            best_err = min(edit_counts(ref, unicodedata.normalize("NFC", c).split()).errors for c in cands)
        total_err += best_err
        total_ref += len(ref)
    return {
        "requested_k": k,
        "segments": len(segments),
        "min_effective_k": min(effective_ks) if effective_ks else 0,
        "max_effective_k": max(effective_ks) if effective_ks else 0,
        "errors": total_err,
        "ref_words": total_ref,
        "oracle_wer": _safe_rate(total_err, total_ref),
    }


def score_per(pairs: list[tuple[str, str]], *, backend: str = "espeak-ng", voice: str = "fr") -> dict:
    """Optional Phoneme Error Rate via versioned phonemizer (same dialect on both sides)."""
    exe = shutil.which(backend)
    if not exe:
        return {
            "per": None,
            "backend": backend,
            "backend_version": None,
            "voice": voice,
            "failure_rate": None,
            "unavailable_reason": f"phonemizer binary '{backend}' not found",
        }
    ver_proc = subprocess.run([exe, "--version"], capture_output=True, text=True)
    version = ver_proc.stdout.strip().splitlines()[0] if ver_proc.returncode == 0 and ver_proc.stdout.strip() else "unknown"

    def phonemise(text: str) -> list[str] | None:
        if not text.strip():
            return []
        proc = subprocess.run([exe, "-v", voice, "-q", "--ipa", text], capture_output=True, text=True)
        if proc.returncode != 0:
            return None
        return list(unicodedata.normalize("NFC", " ".join(proc.stdout.split())))

    total = EditCounts(0, 0, 0, 0, 0, 0)
    failures = 0
    for ref, hyp in pairs:
        pr = phonemise(ref)
        ph = phonemise(hyp)
        if pr is None or ph is None:
            failures += 1
            continue
        total = total + edit_counts(pr, ph)

    return {
        "per": _safe_rate(total.errors, total.ref_len),
        "backend": backend,
        "backend_version": version,
        "voice": voice,
        "pairs": len(pairs),
        "failures": failures,
        "failure_rate": (failures / len(pairs)) if pairs else 0.0,
        "unavailable_reason": None,
    }
