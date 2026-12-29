"""C32 deterministic French word-class mapping for context table experiments.

Reference vs experiment budgets (Cahier Section 5):
  - C0 (reference):        max 65,534 explicit words; remaining listed words backoff & reset (-1, -1)
  - C0-reduced (control):  max 65,502 explicit words; isolates the cost of dropping 32 explicit words
  - C32 (experiment):      max 65,502 explicit words + at most 32 reserved deterministic class symbols

Rules:
  - A listed word outside the explicit set receives EXACTLY ONE deterministic class symbol.
  - A truly OOV word (outside the lexicon) NEVER receives a class symbol (stays absent = -1).
  - Pseudo-symbols use the reserved prefix/suffix `__c32_*__` and MUST NEVER be emitted as ASR text.
"""
from __future__ import annotations

import unicodedata

C32_VERSION = "c32-fr-v2"
C0_CAP = 65534
C32_EXPLICIT_CAP = 65502
C32_MAX_CLASSES = 32

# Versioned table of <= 32 deterministic classes covering ambiguity, OOV analysable lexicon,
# proper nouns, gender/number, verb inflections, adverbs, clitics, and general fallback.
C32_CLASSES = (
    "__c32_ambig__",        # Known high-ambiguity POS/homograph forms (e.g. porte, marche, est, ferme)
    "__c32_oov_lex__",      # Listed lexical form with no more specific class
    "__c32_propn__",        # Proper noun / toponym / patronym heuristic or listed proper noun
    "__c32_clitic__",       # Elided clitic ending in '
    "__c32_adv_ment__",     # Adverbs in -ment
    "__c32_verb_inf_er__",  # 1st group infinitive (-er)
    "__c32_verb_inf_ir__",  # 2nd/3rd group infinitive (-ir)
    "__c32_verb_inf_re__",  # 3rd group infinitive (-re / -oir)
    "__c32_verb_pl3__",     # 3rd person plural present/imperfect (-ent / -aient / -ont)
    "__c32_verb_pl1__",     # 1st person plural (-ons)
    "__c32_verb_pl2__",     # 2nd person plural (-ez)
    "__c32_verb_impf__",    # Imperfect singular (-ais / -ait)
    "__c32_verb_fut__",     # Future/conditional (-erai / -era / -erait / -irai)
    "__c32_verb_pp_m__",    # Past participle masc sg (-é / -i / -u)
    "__c32_verb_pp_f__",    # Past participle fem sg (-ée / -ie / -ue)
    "__c32_verb_pp_pl__",   # Past participle pl (-és / -ées / -is / -us)
    "__c32_verb_ant__",     # Present participle / gerund (-ant)
    "__c32_noun_f_tion__",  # Fem sg nouns (-tion / -sion / -té / -ure / -ence / -ance)
    "__c32_noun_f_pl__",    # Fem pl nouns (-tions / -sions / -tés / -ures / -euses / -rices)
    "__c32_noun_m_eur__",   # Masc sg nouns (-eur / -isme / -iste / -ment / -age / -eau)
    "__c32_noun_m_pl__",    # Masc pl nouns (-eurs / -ismes / -ages / -eaux / -aux)
    "__c32_adj_f_sg__",     # Fem sg adjectives (-euse / -ive / -elle / -enne / -ique)
    "__c32_adj_f_pl__",     # Fem pl adjectives (-euses / -ives / -elles / -ennes / -iques)
    "__c32_adj_m_sg__",     # Masc sg adjectives (-eux / -if / -el / -en / -al)
    "__c32_adj_m_pl__",     # Masc pl adjectives (-ifs / -els / -ens)
    "__c32_noun_pl_s__",    # General plural noun/adj ending in -s / -x
    "__c32_noun_f_e__",     # General fem/epicene singular ending in -e
    "__c32_noun_m_sg__",    # General masc singular (consonant / other vowel ending)
)
assert len(C32_CLASSES) <= C32_MAX_CLASSES
C32_CLASS_SET = frozenset(C32_CLASSES)

# Curated high-ambiguity French forms (noun/verb/adj homographs)
AMBIGUOUS_FORMS = frozenset({
    "porte", "portes", "marche", "marches", "ferme", "fermes", "cour", "cours",
    "compte", "comptes", "place", "places", "charge", "charges", "garde", "gardes",
    "passe", "passes", "reste", "restes", "forme", "formes", "montre", "montres",
    "aide", "aides", "change", "changes", "coupe", "coupes", "visite", "visites",
    "travaille", "sonne", "lit", "fait", "faits", "est", "son", "ton", "parle",
})


def is_c32_pseudo_symbol(token: str) -> bool:
    """True if `token` is a reserved C32 class pseudo-symbol (forbidden in ASR text output)."""
    return token.startswith("__c32_") and token.endswith("__")


def assert_no_pseudo_symbols_emitted(text: str) -> None:
    """Guard ensuring no C32 pseudo-symbol is ever emitted in ASR output."""
    for tok in text.split():
        if is_c32_pseudo_symbol(tok):
            raise ValueError(f"Forbidden C32 pseudo-symbol emitted in text output: {tok!r}")


def assign_c32_class(word: str, *, proper_nouns: frozenset[str] = frozenset()) -> str:
    """Deterministically assign EXACTLY ONE C32 class symbol to a known French lexical form."""
    w = unicodedata.normalize("NFC", word).lower().strip()
    if not w:
        return "__c32_oov_lex__"
    if w in proper_nouns:
        return "__c32_propn__"
    if w.endswith("'"):
        return "__c32_clitic__"
    if w in AMBIGUOUS_FORMS:
        return "__c32_ambig__"
    if len(w) > 5 and w.endswith("ment"):
        return "__c32_adv_ment__"
    if len(w) > 5 and w.endswith(("tions", "sions")):
        return "__c32_noun_f_pl__"
    if len(w) > 4 and w.endswith(("aient", "eront", "iront", "ent")):
        return "__c32_verb_pl3__"
    if len(w) > 4 and w.endswith("ons"):
        return "__c32_verb_pl1__"
    if len(w) > 3 and w.endswith("ez"):
        return "__c32_verb_pl2__"
    if len(w) > 4 and w.endswith(("ais", "ait")):
        return "__c32_verb_impf__"
    if len(w) > 5 and w.endswith(("erai", "era", "erait", "irai", "ira")):
        return "__c32_verb_fut__"
    if len(w) > 4 and w.endswith("ant"):
        return "__c32_verb_ant__"
    if len(w) > 3 and w.endswith(("ées", "és")):
        return "__c32_verb_pp_pl__"
    if len(w) > 3 and w.endswith(("ée", "ie", "ue")):
        return "__c32_verb_pp_f__"
    if len(w) > 3 and w.endswith("é"):
        return "__c32_verb_pp_m__"
    if len(w) > 3 and w.endswith("er"):
        return "__c32_verb_inf_er__"
    if len(w) > 3 and w.endswith(("ir", "oir")):
        return "__c32_verb_inf_ir__"
    if len(w) > 3 and w.endswith("re"):
        return "__c32_verb_inf_re__"
    if len(w) > 5 and w.endswith(("tés", "ures", "ences", "ances")):
        return "__c32_noun_f_pl__"
    if len(w) > 4 and w.endswith(("tion", "sion", "té", "ure", "ence", "ance")):
        return "__c32_noun_f_tion__"
    if len(w) > 5 and w.endswith(("eurs", "ismes", "istes", "ages", "eaux", "aux")):
        return "__c32_noun_m_pl__"
    if len(w) > 4 and w.endswith(("eur", "isme", "iste", "age", "eau")):
        return "__c32_noun_m_eur__"
    if len(w) > 5 and w.endswith(("euses", "ives", "elles", "ennes", "iques")):
        return "__c32_adj_f_pl__"
    if len(w) > 4 and w.endswith(("euse", "ive", "elle", "enne", "ique")):
        return "__c32_adj_f_sg__"
    if len(w) > 4 and w.endswith(("ifs", "els", "ens")):
        return "__c32_adj_m_pl__"
    if len(w) > 3 and w.endswith(("eux", "if", "el", "en", "al")):
        return "__c32_adj_m_sg__"
    if len(w) > 2 and w.endswith(("s", "x")):
        return "__c32_noun_pl_s__"
    if len(w) > 2 and w.endswith("e"):
        return "__c32_noun_f_e__"
    if w.isalpha():
        return "__c32_noun_m_sg__"
    return "__c32_oov_lex__"


def map_word_for_c32(
    word: str,
    *,
    explicit_words: frozenset[str] | set[str],
    lexicon_words: frozenset[str] | set[str],
    proper_nouns: frozenset[str] = frozenset(),
) -> str | None:
    """Return explicit word, or deterministic C32 class if listed, or None if truly OOV."""
    w = unicodedata.normalize("NFC", word).lower()
    if w in explicit_words:
        return w
    if w in lexicon_words:
        return assign_c32_class(w, proper_nouns=proper_nouns)
    return None


def transform_corpus_for_c32(
    lines: list[str],
    *,
    explicit_words: set[str] | frozenset[str],
    lexicon_words: set[str] | frozenset[str],
    proper_nouns: frozenset[str] = frozenset(),
) -> list[str]:
    """Transform training text before KenLM: keep explicit words, map other listed words to C32 classes."""
    out: list[str] = []
    for line in lines:
        mapped = []
        for tok in unicodedata.normalize("NFC", line).lower().split():
            m = map_word_for_c32(tok, explicit_words=explicit_words, lexicon_words=lexicon_words, proper_nouns=proper_nouns)
            mapped.append(m if m is not None else tok)
        out.append(" ".join(mapped))
    return out
