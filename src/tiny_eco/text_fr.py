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
CONTRACT_VERSION_NUM = "fr-v1+num"

_FR_UNITS = (
    "", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
    "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize",
    "dix-sept", "dix-huit", "dix-neuf",
)
_FR_TENS = {2: "vingt", 3: "trente", 4: "quarante", 5: "cinquante", 6: "soixante"}
_FR_MONTHS = (
    "", "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
)
_ROMAN_CENTURY = {
    "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8,
    "ix": 9, "x": 10, "xi": 11, "xii": 12, "xiii": 13, "xiv": 14, "xv": 15,
    "xvi": 16, "xvii": 17, "xviii": 18, "xix": 19, "xx": 20, "xxi": 21,
}


def _fr_below_100(n: int, *, final: bool = True) -> str:
    if n < 20:
        return _FR_UNITS[n]
    t, u = divmod(n, 10)
    if t < 7:
        if u == 0:
            return _FR_TENS[t]
        if u == 1:
            return f"{_FR_TENS[t]} et un"
        return f"{_FR_TENS[t]}-{_FR_UNITS[u]}"
    if t == 7:
        if u == 1:
            return "soixante et onze"
        return f"soixante-{_FR_UNITS[10 + u]}"
    if n == 80:
        return "quatre-vingts" if final else "quatre-vingt"
    return f"quatre-vingt-{_FR_UNITS[n - 80]}"


def _fr_below_1000(n: int, *, final: bool = True) -> str:
    h, rem = divmod(n, 100)
    if h == 0:
        return _fr_below_100(rem, final=final)
    head = "cent" if h == 1 else f"{_FR_UNITS[h]} cent" + ("s" if (rem == 0 and final) else "")
    if rem == 0:
        return head
    return f"{head} {_fr_below_100(rem, final=final)}"


def int_to_fr(n: int) -> str:
    """Convert non-negative integer (< 10^12) to standard French words."""
    if n < 0 or n >= 10**12:
        raise ValueError(f"int_to_fr out of range: {n}")
    if n == 0:
        return "zéro"
    parts: list[str] = []
    billions, rem = divmod(n, 10**9)
    if billions:
        parts.append(f"{_fr_below_1000(billions, final=True)} milliard{'s' if billions > 1 else ''}")
    millions, rem = divmod(rem, 10**6)
    if millions:
        parts.append(f"{_fr_below_1000(millions, final=True)} million{'s' if millions > 1 else ''}")
    thousands, rem = divmod(rem, 10**3)
    if thousands:
        parts.append("mille" if thousands == 1 else f"{_fr_below_1000(thousands, final=False)} mille")
    if rem:
        parts.append(_fr_below_1000(rem, final=True))
    return " ".join(parts)


def ordinal_to_fr(n: int, *, feminine: bool = False) -> str:
    """Convert positive integer (< 10^9) to standard French ordinal word."""
    if n < 1 or n >= 10**9:
        raise ValueError(f"ordinal_to_fr out of range: {n}")
    if n == 1:
        return "première" if feminine else "premier"
    base = int_to_fr(n)
    if base.endswith("s"):
        base = base[:-1]
    if base.endswith("e"):
        base = base[:-1]
    elif base.endswith("cinq"):
        base = base + "u"
    elif base.endswith("neuf"):
        base = base[:-1] + "v"
    return base + "ième"


def _verbalise_digits_str(int_part: str, frac_part: str | None = None, *, neg: bool = False) -> str | None:
    if len(int_part) > 12:
        return None
    val = int(int_part)
    if len(int_part) > 1 and int_part[0] == "0":
        # Leading zero code (e.g. "06" -> "zéro six")
        zeros = 0
        while zeros < len(int_part) and int_part[zeros] == "0":
            zeros += 1
        rest = int_part[zeros:]
        if not rest:
            int_words = " ".join(["zéro"] * zeros)
        else:
            int_words = " ".join(["zéro"] * zeros) + " " + int_to_fr(int(rest))
    else:
        int_words = int_to_fr(val)
    if frac_part is not None:
        if len(frac_part) > 9:
            return None
        zeros = 0
        while zeros < len(frac_part) and frac_part[zeros] == "0":
            zeros += 1
        rest = frac_part[zeros:]
        if not rest:
            frac_words = " ".join(["zéro"] * zeros)
        elif zeros > 0:
            frac_words = " ".join(["zéro"] * zeros) + " " + int_to_fr(int(rest))
        else:
            frac_words = int_to_fr(int(rest))
        body = f"{int_words} virgule {frac_words}"
    else:
        body = int_words
    return f"moins {body}" if neg else body


_GROUPED_THOUSANDS_RE = re.compile(r"(?<!\d)(\d{1,3}(?:[\u00a0\u202f ]\d{3})+)(?!\d)")
_ROMAN_CENTURY_RE = re.compile(
    r"\b(xxi|xx|xix|xviii|xvii|xvi|xv|xiv|xiii|xii|xi|x|ix|viii|vii|vi|v|iv|iii|ii|i)(?:ème|eme|e)\s+(siècles?)\b"
)
_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_TIME_RE = re.compile(r"\b(\d{1,2})\s*h(?:\s*(\d{2}))?(?=$|[\s.,;:!?)\]»\"'])")
_PREFIX_CURR_RE = re.compile(r"(€|\$|£)\s*(\d+(?:[,.]\d+)?)")
_SUFFIX_UNIT_RE = re.compile(
    r"(^|[\s(\[«\"'])(-)?(\d+)(?:([,.])(\d+))?\s*(%|€|\$|£|°c|°|km/h|km|cm|mm|kg|m)(?=$|[\s.,;:!?)\]»\"'])"
)
_ORDINAL_RE = re.compile(r"\b(\d+)(er|ère|re|ème|eme|e)\b")
_RANGE_RE = re.compile(r"\b(\d+)-(\d+)\b")
_NUMBER_RE = re.compile(r"(^|[\s(\[«\"'])(-)?(\d+)(?:([,.])(\d+))?(?=$|[\s.,;:!?)\]»\"'/-])")


def verbalise_fr_numbers(text: str) -> tuple[str, bool]:
    """Deterministically verbalise French numbers, dates, times, ordinals, percentages, currencies and units.

    Expects lowercase NFC text (after apostrophe/hyphen harmonisation). Returns (new_text, changed).
    """
    orig = text
    s = _GROUPED_THOUSANDS_RE.sub(lambda m: re.sub(r"[\u00a0\u202f ]", "", m.group(1)), text)

    def _repl_century(m: re.Match) -> str:
        n = _ROMAN_CENTURY[m.group(1)]
        return f"{ordinal_to_fr(n)} {m.group(2)}"

    s = _ROMAN_CENTURY_RE.sub(_repl_century, s)

    def _repl_date(m: re.Match) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1 <= d <= 31 and 1 <= mo <= 12):
            return m.group(0)
        day_w = "premier" if d == 1 else int_to_fr(d)
        return f"{day_w} {_FR_MONTHS[mo]} {int_to_fr(y)}"

    s = _DATE_RE.sub(_repl_date, s)

    def _repl_time(m: re.Match) -> str:
        h = int(m.group(1))
        mi = int(m.group(2)) if m.group(2) is not None else None
        if h > 23 or (mi is not None and mi > 59):
            return m.group(0)
        h_w = "une heure" if h == 1 else ("zéro heure" if h == 0 else f"{int_to_fr(h)} heures")
        if mi is None or mi == 0:
            return h_w
        return f"{h_w} {int_to_fr(mi)}"

    s = _TIME_RE.sub(_repl_time, s)

    curr_names = {"€": ("euro", "euros"), "$": ("dollar", "dollars"), "£": ("livre", "livres")}

    def _unit_word(unit: str, plural: bool) -> str:
        if unit in curr_names:
            return curr_names[unit][1 if plural else 0]
        mapping = {
            "%": ("pour cent", "pour cent"),
            "°c": ("degré celsius", "degrés celsius"),
            "°": ("degré", "degrés"),
            "km/h": ("kilomètre heure", "kilomètres heure"),
            "km": ("kilomètre", "kilomètres"),
            "cm": ("centimètre", "centimètres"),
            "mm": ("millimètre", "millimètres"),
            "kg": ("kilogramme", "kilogrammes"),
            "m": ("mètre", "mètres"),
        }
        sg, pl = mapping[unit]
        return pl if plural else sg

    def _repl_prefix_curr(m: re.Match) -> str:
        sym, num = m.group(1), m.group(2)
        if "," in num or "." in num:
            ip, fp = re.split(r"[,.]", num, maxsplit=1)
        else:
            ip, fp = num, None
        words = _verbalise_digits_str(ip, fp, neg=False)
        if words is None:
            return m.group(0)
        plural = int(ip) > 1 or (fp is not None and int(ip) >= 2)
        return f"{words} {_unit_word(sym, plural)}"

    s = _PREFIX_CURR_RE.sub(_repl_prefix_curr, s)

    def _repl_suffix_unit(m: re.Match) -> str:
        pre, neg_s, ip, _sep, fp, unit = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), m.group(6)
        words = _verbalise_digits_str(ip, fp, neg=bool(neg_s))
        if words is None:
            return m.group(0)
        plural = int(ip) > 1 or (fp is not None and int(ip) >= 2)
        return f"{pre}{words} {_unit_word(unit, plural)}"

    s = _SUFFIX_UNIT_RE.sub(_repl_suffix_unit, s)

    def _repl_ordinal(m: re.Match) -> str:
        n_s, suf = m.group(1), m.group(2)
        if len(n_s) > 9:
            return m.group(0)
        n = int(n_s)
        if n < 1:
            return m.group(0)
        if suf in ("er", "re", "ère") and n != 1:
            return m.group(0)
        return ordinal_to_fr(n, feminine=(suf in ("re", "ère")))

    s = _ORDINAL_RE.sub(_repl_ordinal, s)

    def _repl_range(m: re.Match) -> str:
        w1 = _verbalise_digits_str(m.group(1), None, neg=False)
        w2 = _verbalise_digits_str(m.group(2), None, neg=False)
        if w1 is None or w2 is None:
            return m.group(0)
        return f"{w1} {w2}"

    s = _RANGE_RE.sub(_repl_range, s)

    def _repl_number(m: re.Match) -> str:
        pre, neg_s, ip, _sep, fp = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        words = _verbalise_digits_str(ip, fp, neg=bool(neg_s))
        if words is None:
            return m.group(0)
        return f"{pre}{words}"

    # Run twice to catch adjacent numbers separated by single delimiter (e.g. "1914-1918")
    for _ in range(2):
        s2 = _NUMBER_RE.sub(_repl_number, s)
        if s2 == s:
            break
        s = s2

    return s, (s != orig)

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


def normalise_fr(
    raw: str,
    *,
    allow_extended_latin: bool = False,
    verbalize_numbers: bool = False,
) -> NormalisedFrench:
    """Normalise a French string according to contract fr-v1 (or fr-v1+num when verbalize_numbers=True)."""
    if not isinstance(raw, str):
        raise TypeError(f"Expected str, got {type(raw).__name__}")

    contract = CONTRACT_VERSION_NUM if verbalize_numbers else CONTRACT_VERSION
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

    if verbalize_numbers:
        s, num_changed = verbalise_fr_numbers(s)
        if num_changed:
            transforms.append("nombres")

    allowed_letters = FR_CORE_LETTERS | FR_EXTENDED_LATIN if allow_extended_latin else FR_CORE_LETTERS

    # First pass: inspect every character without silently dropping unknown items.
    buf: list[str] = []
    punct_removed = False
    for ch in s:
        cat = unicodedata.category(ch)
        if ch.isdigit() or cat.startswith("N"):
            return NormalisedFrench(contract, raw, "REVIEW", None, None, None, tuple(transforms), "digits")
        if ch in SPOKEN_SYMBOLS or cat in ("Sc", "Sm"):
            return NormalisedFrench(contract, raw, "REVIEW", None, None, None, tuple(transforms), "spoken_symbol")
        if ch in allowed_letters or ch in ("'", "-"):
            buf.append(ch)
        elif ch.isspace():
            buf.append(" ")
        elif ch in SEPARATING_PUNCT:
            buf.append(" ")
            punct_removed = True
        elif ch.isalpha() or cat.startswith("L"):
            return NormalisedFrench(contract, raw, "REVIEW", None, None, None, tuple(transforms), "unknown_letter")
        else:
            return NormalisedFrench(contract, raw, "REVIEW", None, None, None, tuple(transforms), "unknown_symbol")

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
        return NormalisedFrench(contract, raw, "EMPTY", None, None, None, tuple(transforms), "empty")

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
        normalizer=contract,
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
