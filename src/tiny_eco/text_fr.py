"""French text normalisation contract (fr-v1).

Produces four separated representations from an immutable raw string:
  - raw: immutable original text
  - orth: lowercase NFC, ASCII apostrophe/hyphen, French diacritics & ligatures kept,
          internal hyphens kept, sentence punctuation removed
  - acoustic: from orth, internal hyphens -> spaces, recognised left clitics split
  - lexical: from acoustic, recognised left clitics reattached (WER lexical & raw display)

Never silently drops unknown letters, digits, or spoken symbols: returns status="REVIEW"
with an explicit reason. Empty inputs (or punctuation-only) return status="EMPTY".
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

CONTRACT_VERSION = "fr-v1"

FR_CORE_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyzàâæçéèêëîïôœùûüÿ")
FR_EXTENDED_LATIN = frozenset("áíóúýñãõäöåøìò")

APOSTROPHE_VARIANTS = ("\u2019", "\u2018", "\u02bc")  # ’ ‘ ʼ
HYPHEN_VARIANTS = ("\u2010", "\u2011")  # ‐ ‑

SPOKEN_SYMBOLS = frozenset("%$&@+=#/\\<>*^~|£€¥¢°§µ±×÷‰")
SEPARATING_PUNCT = frozenset(
    ",.;:!?…«»\"“”„‹›()[]{}—–―·•_"
)

# Recognised French elided clitics split to the left in acoustic target.
# Longest first for clarity; lexicalised forms like aujourd'hui / presqu'île are NOT in this list.
CLITICS = (
    "jusqu'",
    "lorsqu'",
    "puisqu'",
    "quelqu'",
    "qu'",
    "l'",
    "d'",
    "j'",
    "n'",
    "s'",
    "m'",
    "t'",
    "c'",
)
CLITICS_SET = frozenset(CLITICS)

_MULTI_HYPHEN_RE = re.compile(r"-{2,}")
_MULTI_APOSTROPHE_RE = re.compile(r"'{2,}")


@dataclass(frozen=True)
class NormalisedFrench:
    normalizer: str
    raw: str
    status: str  # "OK" | "REVIEW" | "EMPTY"
    orth: str | None
    acoustic: str | None
    lexical: str | None
    transformations: tuple[str, ...]
    reason: str | None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["transformations"] = list(self.transformations)
        return d


def _split_clitics_word(word: str) -> tuple[list[str], bool]:
    parts: list[str] = []
    cur = word
    changed = False
    while True:
        matched = False
        for clitic in CLITICS:
            if cur.startswith(clitic) and len(cur) > len(clitic):
                parts.append(clitic)
                cur = cur[len(clitic) :]
                matched = True
                changed = True
                break
        if not matched:
            parts.append(cur)
            break
    return parts, changed


def acoustic_to_lexical(acoustic: str) -> str:
    """Reattach recognised left elided clitics in an acoustic token sequence."""
    if not acoustic:
        return ""
    out: list[str] = []
    pending: list[str] = []
    for tok in acoustic.split():
        if tok in CLITICS_SET:
            pending.append(tok)
        else:
            if pending:
                out.append("".join(pending) + tok)
                pending.clear()
            else:
                out.append(tok)
    if pending:
        out.extend(pending)
    return " ".join(out)


def normalise_fr(raw: str, *, allow_extended_latin: bool = False) -> NormalisedFrench:
    """Normalise a French string according to contract fr-v1."""
    if not isinstance(raw, str):
        raise TypeError(f"Expected str, got {type(raw).__name__}")

    transforms: list[str] = []
    s = unicodedata.normalize("NFC", raw)
    if s != raw:
        transforms.append("NFC")

    lowered = unicodedata.normalize("NFC", s.lower())
    if lowered != s:
        transforms.append("minuscules")
    s = lowered

    apostrophe_changed = False
    for ch in APOSTROPHE_VARIANTS:
        if ch in s:
            s = s.replace(ch, "'")
            apostrophe_changed = True
    if apostrophe_changed:
        transforms.append("apostrophe")

    hyphen_changed = False
    for ch in HYPHEN_VARIANTS:
        if ch in s:
            s = s.replace(ch, "-")
            hyphen_changed = True
    if hyphen_changed:
        transforms.append("tiret")

    allowed_letters = FR_CORE_LETTERS | FR_EXTENDED_LATIN if allow_extended_latin else FR_CORE_LETTERS

    # First pass: inspect every character without silently dropping unknown items.
    buf: list[str] = []
    punct_removed = False
    for ch in s:
        cat = unicodedata.category(ch)
        if ch.isdigit() or cat.startswith("N"):
            return NormalisedFrench(CONTRACT_VERSION, raw, "REVIEW", None, None, None, tuple(transforms), "digits")
        if ch in SPOKEN_SYMBOLS or cat in ("Sc", "Sm"):
            return NormalisedFrench(CONTRACT_VERSION, raw, "REVIEW", None, None, None, tuple(transforms), "spoken_symbol")
        if ch in allowed_letters or ch in ("'", "-"):
            buf.append(ch)
        elif ch.isspace():
            buf.append(" ")
        elif ch in SEPARATING_PUNCT:
            buf.append(" ")
            punct_removed = True
        elif ch.isalpha() or cat.startswith("L"):
            return NormalisedFrench(CONTRACT_VERSION, raw, "REVIEW", None, None, None, tuple(transforms), "unknown_letter")
        else:
            return NormalisedFrench(CONTRACT_VERSION, raw, "REVIEW", None, None, None, tuple(transforms), "unknown_symbol")

    cleaned = "".join(buf)
    if _MULTI_HYPHEN_RE.search(cleaned):
        cleaned = _MULTI_HYPHEN_RE.sub(" ", cleaned)
        punct_removed = True
    if _MULTI_APOSTROPHE_RE.search(cleaned):
        cleaned = _MULTI_APOSTROPHE_RE.sub(" ", cleaned)
        punct_removed = True

    tokens: list[str] = []
    for raw_tok in cleaned.split():
        # Strip leading/trailing apostrophes and hyphens (dialogue dashes, single quotes, isolated marks).
        tok = raw_tok.strip("'-")
        if not tok:
            punct_removed = True
            continue
        if tok != raw_tok:
            punct_removed = True
        # Clean malformed combinations like "-'" or "'-" inside a token.
        tok = tok.replace("'-", " ").replace("-'", " ")
        for sub in tok.split():
            sub_clean = sub.strip("'-")
            if sub_clean:
                tokens.append(sub_clean)

    if punct_removed:
        transforms.append("ponctuation")

    if not tokens:
        return NormalisedFrench(CONTRACT_VERSION, raw, "EMPTY", None, None, None, tuple(transforms), "empty")

    orth = unicodedata.normalize("NFC", " ".join(tokens))

    # Acoustic target: hyphens -> spaces, then left-split recognised elided clitics.
    if "-" in orth:
        transforms.append("trait_d_union")
    hyphen_split = orth.replace("-", " ").split()
    acoustic_tokens: list[str] = []
    elision_applied = False
    for word in hyphen_split:
        parts, did_split = _split_clitics_word(word)
        acoustic_tokens.extend(parts)
        if did_split:
            elision_applied = True
    if elision_applied:
        transforms.append("élision")

    acoustic = " ".join(acoustic_tokens)
    lexical = acoustic_to_lexical(acoustic)

    return NormalisedFrench(
        normalizer=CONTRACT_VERSION,
        raw=raw,
        status="OK",
        orth=orth,
        acoustic=acoustic,
        lexical=lexical,
        transformations=tuple(transforms),
        reason=None,
    )


def normalise_batch_fr(
    records: list[dict],
    *,
    text_key: str = "raw",
    allow_extended_latin: bool = False,
) -> tuple[list[NormalisedFrench], dict]:
    """Normalise a batch of records and return structured counts by reason, corpus, and split."""
    results: list[NormalisedFrench] = []
    by_reason: dict[str, int] = {}
    by_corpus: dict[str, dict[str, int]] = {}
    by_split: dict[str, dict[str, int]] = {}
    by_corpus_split_reason: dict[str, int] = {}
    accepted = 0
    rejected = 0
    rejected_without_reason = 0

    for rec in records:
        corpus = str(rec.get("corpus") or "unknown")
        split = str(rec.get("split") or "unknown")
        raw = rec.get(text_key, "")
        res = normalise_fr(raw, allow_extended_latin=allow_extended_latin)
        results.append(res)

        c_bucket = by_corpus.setdefault(corpus, {"total": 0, "accepted": 0, "rejected": 0})
        s_bucket = by_split.setdefault(split, {"total": 0, "accepted": 0, "rejected": 0})
        c_bucket["total"] += 1
        s_bucket["total"] += 1

        if res.status == "OK":
            accepted += 1
            c_bucket["accepted"] += 1
            s_bucket["accepted"] += 1
        else:
            rejected += 1
            c_bucket["rejected"] += 1
            s_bucket["rejected"] += 1
            if not res.reason:
                rejected_without_reason += 1
            reason_key = res.reason or "MISSING_REASON"
            by_reason[reason_key] = by_reason.get(reason_key, 0) + 1
            csr_key = f"{corpus}:{split}:{reason_key}"
            by_corpus_split_reason[csr_key] = by_corpus_split_reason.get(csr_key, 0) + 1

    report = {
        "normalizer": CONTRACT_VERSION,
        "total": len(records),
        "accepted": accepted,
        "rejected": rejected,
        "rejected_without_reason": rejected_without_reason,
        "by_reason": by_reason,
        "by_corpus": by_corpus,
        "by_split": by_split,
        "by_corpus_split_reason": by_corpus_split_reason,
    }
    return results, report
