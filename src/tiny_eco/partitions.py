"""Partition routing, manifest schema checks, and leakage/duplicate filtering.

Enforces strict separation of train, dev (dev/validation/valid), and sealed test splits:
  - Unknown or missing splits raise ValueError unless default_split="train" is explicitly
    declared for a train-only corpus.
  - Official dev and test splits are preserved; collisions are removed from train and traced.
  - Missing speaker_id values (None / empty) are NEVER merged into one synthetic speaker.
  - 8-word n-gram overlap checks use precomputed hashed fingerprints so sealed test text
    does not need to be mounted during training.
"""
from __future__ import annotations

import hashlib
import unicodedata

ALLOWED_SPLITS = ("train", "dev", "test")
SPLIT_ALIASES = {
    "train": "train",
    "dev": "dev",
    "validation": "dev",
    "valid": "dev",
    "test": "test",
}

REQUIRED_MANIFEST_FIELDS = (
    "id",
    "corpus",
    "revision",
    "source_url",
    "source_recording_id",
    "speaker_id",
    "audio_path",
    "audio_sha256",
    "start_ms",
    "end_ms",
    "sample_rate_hz",
    "split",
    "domain",
    "accent",
    "license",
    "license_evidence",
    "usage_review",
    "eligible",
    "source_text",
    "teachers",
    "normalizer",
    "raw",
    "orth",
    "acoustic",
    "lexical",
    "transformations",
    "reason",
)


def route_split(raw_split, *, default_split: str | None = None) -> str:
    """Route a split value into one of ('train', 'dev', 'test') or raise ValueError."""
    if default_split is not None and default_split != "train":
        raise ValueError(f"default_split may only be 'train' (corpus-level train-only declaration), got {default_split!r}")
    if raw_split is None or (isinstance(raw_split, str) and not raw_split.strip()):
        if default_split == "train":
            return "train"
        raise ValueError("Missing split value; unknown/absent splits are forbidden unless default_split='train' is explicitly declared")
    key = str(raw_split).strip().lower()
    if key in SPLIT_ALIASES:
        return SPLIT_ALIASES[key]
    raise ValueError(f"Unknown split value {raw_split!r}; expected one of {sorted(SPLIT_ALIASES)}")


def validate_manifest_record(rec: dict) -> list[str]:
    """Validate required fields and basic invariants of a provenance manifest JSONL record."""
    issues: list[str] = []
    for field in REQUIRED_MANIFEST_FIELDS:
        if field not in rec:
            issues.append(f"missing_field:{field}")
    if "split" in rec:
        try:
            route_split(rec["split"])
        except ValueError as exc:
            issues.append(f"invalid_split:{exc}")
    if "eligible" in rec and not isinstance(rec["eligible"], bool):
        issues.append("eligible_must_be_bool")
    if rec.get("eligible") is True and rec.get("usage_review") != "APPROVED":
        issues.append("eligible_requires_usage_review_APPROVED")
    return issues


def _ngram_hash(tokens: list[str]) -> str:
    joined = unicodedata.normalize("NFC", " ".join(tokens))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def build_ngram_fingerprints(texts: list[str], *, n: int = 8) -> set[str]:
    """Build SHA-256 fingerprints of all n-word runs (without storing plaintext)."""
    fps: set[str] = set()
    for text in texts:
        if not text:
            continue
        words = unicodedata.normalize("NFC", text).lower().split()
        if len(words) < n:
            continue
        for i in range(len(words) - n + 1):
            fps.add(_ngram_hash(words[i : i + n]))
    return fps


def _intervals_overlap(a_start, a_end, b_start, b_end) -> bool:
    if a_start is None or a_end is None or b_start is None or b_end is None:
        return True
    return a_start < b_end and b_start < a_end


def detect_and_filter_leakage(
    records: list[dict],
    *,
    forbidden_fingerprints: set[str] | None = None,
    ngram_n: int = 8,
    default_split: str | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Detect collisions across splits and remove colliding/ineligible train records.

    Official dev and test splits are preserved intact; colliding train rows are excluded
    and traced with explicit reasons. Unknown/missing speakers are tracked separately and
    never collapsed into a single synthetic speaker identity.
    """
    routed: list[tuple[str, dict]] = []
    for rec in records:
        sp = route_split(rec.get("split"), default_split=default_split)
        routed.append((sp, rec))

    holdout_sha: set[str] = set()
    holdout_speakers: set[str] = set()
    holdout_recordings: dict[str, list[tuple[int | None, int | None]]] = {}
    holdout_fps: set[str] = set(forbidden_fingerprints or ())

    unknown_speaker_records = 0
    for sp, rec in routed:
        spk = rec.get("speaker_id")
        if spk is None or (isinstance(spk, str) and not spk.strip()):
            unknown_speaker_records += 1
        if sp in ("dev", "test"):
            if rec.get("audio_sha256"):
                holdout_sha.add(str(rec["audio_sha256"]))
            if spk is not None and str(spk).strip():
                holdout_speakers.add(str(spk).strip())
            rec_id = rec.get("source_recording_id")
            if rec_id is not None and str(rec_id).strip():
                holdout_recordings.setdefault(str(rec_id), []).append((rec.get("start_ms"), rec.get("end_ms")))
            text = rec.get("acoustic") or rec.get("lexical") or rec.get("orth") or ""
            holdout_fps.update(build_ngram_fingerprints([text], n=ngram_n))

    kept: list[dict] = []
    exclusions: list[dict] = []
    seen_train_sha: set[str] = set()
    seen_train_segments: dict[str, list[tuple[int | None, int | None]]] = {}
    reason_counts: dict[str, int] = {}

    for sp, rec in routed:
        if sp != "train":
            kept.append(rec)
            continue

        reasons: list[str] = []
        if rec.get("eligible") is False or (rec.get("usage_review") is not None and rec.get("usage_review") != "APPROVED"):
            reasons.append("not_eligible")

        sha = rec.get("audio_sha256")
        if sha:
            sha_s = str(sha)
            if sha_s in holdout_sha:
                reasons.append("audio_sha256_collision")
            elif sha_s in seen_train_sha:
                reasons.append("train_duplicate_audio_sha256")

        rec_id = rec.get("source_recording_id")
        if rec_id is not None and str(rec_id).strip():
            rec_key = str(rec_id)
            s_ms, e_ms = rec.get("start_ms"), rec.get("end_ms")
            if any(_intervals_overlap(s_ms, e_ms, hs, he) for hs, he in holdout_recordings.get(rec_key, ())):
                reasons.append("recording_segment_overlap")
            elif any(_intervals_overlap(s_ms, e_ms, ts, te) for ts, te in seen_train_segments.get(rec_key, ())):
                reasons.append("train_recording_segment_overlap")

        spk = rec.get("speaker_id")
        if spk is not None and str(spk).strip():
            if str(spk).strip() in holdout_speakers:
                reasons.append("speaker_split_collision")

        text = rec.get("acoustic") or rec.get("lexical") or rec.get("orth") or ""
        if text and holdout_fps:
            fps = build_ngram_fingerprints([text], n=ngram_n)
            if fps & holdout_fps:
                reasons.append("ngram_fingerprint_overlap")

        if reasons:
            exclusions.append({"id": rec.get("id"), "corpus": rec.get("corpus"), "split": sp, "reasons": reasons})
            for r in reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1
        else:
            kept.append(rec)
            if sha:
                seen_train_sha.add(str(sha))
            if rec_id is not None and str(rec_id).strip():
                seen_train_segments.setdefault(str(rec_id), []).append((rec.get("start_ms"), rec.get("end_ms")))

    report = {
        "total_records": len(records),
        "kept_records": len(kept),
        "excluded_records": len(exclusions),
        "unknown_speaker_records": unknown_speaker_records,
        "exclusion_reasons": reason_counts,
        "ngram_n": ngram_n,
    }
    return kept, exclusions, report
