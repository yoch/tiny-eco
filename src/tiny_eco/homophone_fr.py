"""French homophone equivalence classes and ultra-compact Bidirectional Cloze Bi-GRU (< 0.50 MB INT8).

Designed for tiny-eco-fr Phase 2:
- Precision-audited `fr_homophone_key(word)` grouping ONLY true French homophones (zero false merges
  such as le/les, de/des, bon/bonne, grand/grande, petit/petite, un/une).
- Deterministic lexical + morphological tokenization (2048 frequent words + 512 exact French suffixes
  + 16 morphological flags) shared identically between Python training and JS/WASM inference.
- Zero-leakage Bidirectional Cloze Bi-GRU:
    * 2-layer causal Forward GRU (h=96): h_fwd[i] sees strictly <BOS>, w_0 .. w_{i-1}
    * 2-layer causal Backward GRU (h=96): h_bwd[i] sees strictly w_{i+1} .. w_{L-1}, <EOS>
    * Cloze query q_i = MLP(concat(h_fwd[i], h_bwd[i])) in R^64
    * Candidate score s(i, c) = q_i . cand_proj(feat(c)) + word_bias[wid(c)] + suf_bias[sid(c)] + alpha * log_uni(c)
- Per-channel INT8 binary serialization (`ECOHBG01`, ~400 KB <= 500 KB strict budget).
"""
from __future__ import annotations

import gzip
import json
import math
import re
import struct
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC = b"ECOHBG01"
FORMAT_VERSION = 1

# Reserved special IDs in the 2048-word table
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
NUM_SPECIAL_WORDS = 4

# Exact closed-class French homophone map (strictly same pronunciation, zero false merges).
# Monosyllabic -e ([ə]) vs -es ([e]) are kept strictly separate (le != les, de != des, ce != ces).
EXACT_HOMOPHONE_KEYS: dict[str, str] = {
    # Pronouns / determiners / clitics that must NOT collapse onto each other
    "le": "CL_LE", "les": "CL_LES",
    "de": "CL_DE", "des": "CL_DES", "dès": "CL_DES", "dé": "CL_DE_AC", "dés": "CL_DE_AC",
    "du": "CL_DU", "dû": "CL_DU",
    "me": "CL_ME", "te": "CL_TE", "ne": "CL_NE", "je": "CL_JE", "que": "CL_QUE",
    "un": "CL_UN", "une": "CL_UNE", "unes": "CL_UNE",
    "en": "CL_EN", "an": "CL_EN", "ans": "CL_EN",
    "au": "CL_AU", "aux": "CL_AU", "eau": "CL_AU", "eaux": "CL_AU", "haut": "CL_AU", "hauts": "CL_AU", "o": "CL_AU", "oh": "CL_AU",
    # True grammatical homophone sets
    "a": "H_A", "à": "H_A", "as": "H_A",
    "et": "H_E", "est": "H_E", "es": "H_E", "ai": "H_E", "aie": "H_E", "aies": "H_E", "aient": "H_E", "ait": "H_E", "ais": "H_E",
    "ou": "H_OU", "où": "H_OU", "août": "H_OU",
    "on": "H_ON", "ont": "H_ON",
    "son": "H_SON", "sont": "H_SON", "sons": "H_SON",
    "se": "H_SE", "ce": "H_SE",
    "ses": "H_SES", "ces": "H_SES", "c'est": "H_SES", "s'est": "H_SES", "sais": "H_SES", "sait": "H_SES",
    "sa": "H_SA", "ça": "H_SA", "çà": "H_SA",
    "la": "H_LA", "là": "H_LA", "l'a": "H_LA", "l'as": "H_LA", "las": "H_LA",
    "ma": "H_MA", "m'a": "H_MA", "m'as": "H_MA",
    "ta": "H_TA", "t'a": "H_TA", "t'as": "H_TA", "tas": "H_TA",
    "ni": "H_NI", "n'y": "H_NI", "nid": "H_NI", "nids": "H_NI",
    "si": "H_SI", "s'y": "H_SI", "ci": "H_SI", "six": "H_SIX",
    "peu": "H_PEU", "peux": "H_PEU", "peut": "H_PEU",
    "tout": "H_TOUT", "tous": "H_TOUT", "toux": "H_TOUT",
    "toute": "H_TOUTE", "toutes": "H_TOUTE",
    "leur": "H_LEUR", "leurs": "H_LEUR",
    "sans": "H_SANS", "cent": "H_SANS", "cents": "H_SANS", "sens": "H_SANS", "sent": "H_SANS", "s'en": "H_SANS", "sang": "H_SANS",
    "dans": "H_DANS", "d'en": "H_DANS", "dent": "H_DANS", "dents": "H_DANS",
    "quand": "H_QUAND", "quant": "H_QUAND", "qu'en": "H_QUAND", "camp": "H_QUAND", "camps": "H_QUAND",
    "quel": "H_QUEL", "quelle": "H_QUEL", "quels": "H_QUEL", "quelles": "H_QUEL", "qu'elle": "H_QUEL", "qu'elles": "H_QUEL",
    "mais": "H_MAIS", "mes": "H_MAIS", "met": "H_MAIS", "mets": "H_MAIS", "m'est": "H_MAIS", "mai": "H_MAIS",
    "tes": "H_TES", "t'es": "H_TES", "t'est": "H_TES", "tais": "H_TES", "tait": "H_TES",
    "dont": "H_DONT", "don": "H_DONT", "dons": "H_DONT",  # keep "donc" separate (/k/)
    "donc": "CL_DONC",
    "plus": "H_PLUS", "plu": "H_PLUS",
    "tant": "H_TANT", "temps": "H_TANT", "tend": "H_TANT", "tends": "H_TANT", "t'en": "H_TANT",
    "vers": "H_VERS", "verre": "H_VERS", "verres": "H_VERS", "vert": "H_VERS", "verts": "H_VERS", "ver": "H_VERS", "vers": "H_VERS",
    "fois": "H_FOIS", "foi": "H_FOIS", "foie": "H_FOIS",
    "voix": "H_VOIX", "voie": "H_VOIX", "voies": "H_VOIX", "voit": "H_VOIX", "vois": "H_VOIX",
    "mer": "H_MER", "mers": "H_MER", "mère": "H_MER", "mères": "H_MER", "maire": "H_MER", "maires": "H_MER",
    "compte": "H_COMPTE", "comptes": "H_COMPTE", "comptent": "H_COMPTE", "conte": "H_COMPTE", "contes": "H_COMPTE", "comte": "H_COMPTE", "comtes": "H_COMPTE",
    "court": "H_COUR", "courts": "H_COUR", "cour": "H_COUR", "cours": "H_COUR", "courent": "H_COUR",
    "point": "H_POINT", "points": "H_POINT", "poing": "H_POINT", "poings": "H_POINT",
    "fin": "H_FIN", "fins": "H_FIN", "faim": "H_FIN",
    "fait": "H_FAIT", "faits": "H_FAIT", "fais": "H_FAIT",
    "faite": "H_FAITE", "faites": "H_FAITE", "fête": "H_FAITE", "fêtes": "H_FAITE",
    "sûr": "H_SUR", "sur": "H_SUR", "sûrs": "H_SUR", "sûre": "H_SUR", "sûres": "H_SUR",
    "mur": "H_MUR", "murs": "H_MUR", "mûr": "H_MUR", "mûrs": "H_MUR", "mûre": "H_MUR", "mûres": "H_MUR",
    "près": "H_PRES", "prêt": "H_PRES", "prêts": "H_PRES",
    "prête": "H_PRETE", "prêtes": "H_PRETE", "prêtent": "H_PRETE",
    "très": "H_TRES", "trait": "H_TRES", "traits": "H_TRES",
    "ceux": "CL_CEUX", "eux": "CL_EUX", "deux": "CL_DEUX",
    "mon": "H_MON", "mont": "H_MON", "monts": "H_MON", "m'ont": "H_MON",
    "ton": "H_TON", "tons": "H_TON", "t'ont": "H_TON", "thon": "H_TON",
    "non": "H_NON", "nom": "H_NON", "noms": "H_NON",
    "moi": "H_MOI", "mois": "H_MOI",
    "toi": "H_TOI", "toit": "H_TOI", "toits": "H_TOI",
    "soi": "H_SOI", "soit": "H_SOI", "sois": "H_SOI", "soie": "H_SOI", "soient": "H_SOI",
    "quoi": "CL_QUOI",
    "oui": "H_OUI", "ouï": "H_OUI", "ouïe": "H_OUI",
    "où": "H_OU",
    "pas": "CL_PAS", "par": "H_PAR", "part": "H_PAR", "parts": "H_PAR", "pars": "H_PAR",
    "pour": "CL_POUR", "nous": "CL_NOUS", "vous": "CL_VOUS", "nos": "CL_NOS", "vos": "CL_VOS",
    "auquel": "CL_AUQUEL", "auxquels": "CL_AUQUEL", "auxquelles": "CL_AUQUEL",
    "duquel": "CL_DUQUEL", "desquels": "CL_DESQUEL", "desquelles": "CL_DESQUEL",
    "y": "CL_Y", "il": "H_IL", "ils": "H_IL", "elle": "H_ELLE", "elles": "H_ELLE",
    "qui": "CL_QUI", "qu'il": "H_QUIL", "qu'ils": "H_QUIL",
    "qu'on": "H_QUON", "qu'ont": "H_QUON",
    "c'était": "H_CETAIT", "s'était": "H_CETAIT", "c'étaient": "H_CETAIT", "s'étaient": "H_CETAIT",
    "n'est": "H_NEST", "naît": "H_NEST", "nais": "H_NEST",
    "d'un": "CL_DUN", "d'une": "CL_DUNE",
    "l'un": "CL_LUN", "l'une": "CL_LUNE",
    "bon": "H_BON", "bons": "H_BON", "bond": "H_BON", "bonds": "H_BON",
    "bonne": "H_BONNE", "bonnes": "H_BONNE",
}


def fr_homophone_key(word: str) -> str:
    """Precision-audited French phonetic equivalence key for strict homophone substitution.

    Distinct nasal vowel markers (@A, @O, @I, @W) ensure nasal+0 (bon, son, fin, plein, un)
    NEVER collides with oral+N (bonne, sonne, fine, pleine, une).
    """
    w = unicodedata.normalize("NFC", word.lower().strip())
    if not w:
        return ""
    w = w.replace("’", "'")
    if w in EXACT_HOMOPHONE_KEYS:
        return EXACT_HOMOPHONE_KEYS[w]
    w_no_hyphen = w.replace("-", "")
    if w_no_hyphen in EXACT_HOMOPHONE_KEYS:
        return EXACT_HOMOPHONE_KEYS[w_no_hyphen]

    # Preserve leading elided clitics (l', d', n', s', c', j', m', t', qu') explicitly so e.g.
    # "l'ami" and "l'amie" share a key, while never colliding with unelided words randomly.
    prefix = ""
    if "'" in w_no_hyphen:
        head, tail = w_no_hyphen.split("'", 1)
        if head in ("l", "d", "n", "s", "c", "j", "m", "t", "qu") and tail:
            prefix = head.upper() + "'"
            w = tail
        else:
            w = w_no_hyphen.replace("'", "")
    else:
        w = w_no_hyphen

    if len(w) <= 2:
        return prefix + w.upper()

    # Context-sensitive g / c before front vowels
    w = re.sub(r"ge(?=[aouàâô])", "J", w)
    w = re.sub(r"g(?=[eiéèêëy])", "J", w)
    w = re.sub(r"c(?=[eiéèêëy])", "S", w)

    # French verbal & participial homophonous endings (before general nasal/consonant rules)
    w = re.sub(r"(?:erait|eraient|erais)$", "ERE", w)
    w = re.sub(r"(?:aient|ais|ait)$", "E", w)
    w = re.sub(r"(?:ées|ée|és|é|er|ez|ai)$", "E", w)
    # Silent verbal -ent preserves preceding consonant (parlent == parle == parles), except -ment adverbs
    if len(w) > 4 and w.endswith("ent") and not w.endswith("ment"):
        w = w[:-2]
    w = re.sub(r"eaux?$", "O", w)
    w = re.sub(r"aux?$", "O", w)

    # Digraphs & nasal vowels (distinct symbols 1/2/3/4 so oral+n never collides with nasal!)
    reps = [
        ("eau", "O"), ("au", "O"), ("ou", "U"), ("où", "U"), ("oû", "U"),
        ("oeu", "EU"), ("œu", "EU"), ("eu", "EU"), ("œ", "EU"),
        ("oin(?![aeiouyéèêëàâîïôûù])", "W4"),
        ("ien(?![aeiouyéèêëàâîïôûùn])", "I3"),
        ("ain(?![aeiouyéèêëàâîïôûùn])", "3"),
        ("ein(?![aeiouyéèêëàâîïôûùn])", "3"),
        ("aim(?![aeiouyéèêëàâîïôûùm])", "3"),
        ("eim(?![aeiouyéèêëàâîïôûùm])", "3"),
        ("tion", "SI2"), ("sion", "SI2"),
        ("ch", "SH"), ("ph", "F"), ("qu", "K"), ("gu(?=[eiéèêëy])", "G"), ("gn", "NY"),
        ("ç", "S"), ("c", "K"), ("k", "K"), ("x", "KS"),
        ("(?<=[aeiouyéèêëàâîïôûù])s(?=[aeiouyéèêëàâîïôûù])", "Z"),
        ("ss", "S"),
        ("an(?![aeiouyéèêëàâîïôûùn])", "1"), ("am(?![aeiouyéèêëàâîïôûùm])", "1"),
        ("en(?![aeiouyéèêëàâîïôûùn])", "1"), ("em(?![aeiouyéèêëàâîïôûùm])", "1"),
        ("on(?![aeiouyéèêëàâîïôûùn])", "2"), ("om(?![aeiouyéèêëàâîïôûùm])", "2"),
        ("in(?![aeiouyéèêëàâîïôûùn])", "3"), ("im(?![aeiouyéèêëàâîïôûùm])", "3"),
        ("un(?![aeiouyéèêëàâîïôûùn])", "3"), ("yn(?![aeiouyéèêëàâîïôûùn])", "3"),
        ("h", ""),
        ("[éèêë]", "E"), ("[àâä]", "A"), ("[îïy]", "I"), ("[ôö]", "O"), ("[ùûü]", "Y"),
    ]
    for pat, rep in reps:
        w = re.sub(pat, rep, w)

    # Strip silent final plural/inflection consonants (only when word has >= 3 chars, and keep -e distinct from bare C!)
    # Notice: "grande" -> "gr1de" (ends in e, stripped to "gr1d") vs "grand" -> "gr1d" -> silent d stripped -> "gr1"!
    # So we strip trailing [sxtpdgz]+ FIRST (handles grand -> gr1, grands -> gr1, faits -> FE),
    # then strip trailing silent 'e' ONLY AFTER stripping plural 's' (grandes -> grande -> gr1d != gr1!).
    if len(w) >= 3:
        if w.endswith("es") and len(w) >= 4:
            w = w[:-2]  # grandes -> gr1d, parles -> parl
        elif w.endswith("e") and len(w) >= 4:
            w = w[:-1]  # grande -> gr1d, parle -> parl
        else:
            w = re.sub(r"[sxtpdgz]+$", "", w)
    # Collapse doubled letters (only letters, preserving nasal digits)
    w = re.sub(r"([a-zA-Z])\1+", r"\1", w)
    return prefix + w.upper()


# 16 deterministic French morphological flags (replicated identically in JS).
NUM_MORPH_FEATS = 16


def extract_morph_flags(word: str) -> list[float]:
    """Return 16 binary French morphological features for a lexical word."""
    w = word.lower()
    n = len(w)
    return [
        1.0 if w.endswith("s") else 0.0,
        1.0 if w.endswith("x") else 0.0,
        1.0 if w.endswith("ent") else 0.0,
        1.0 if w.endswith("e") else 0.0,
        1.0 if w.endswith("es") else 0.0,
        1.0 if w.endswith("ée") else 0.0,
        1.0 if w.endswith("ées") else 0.0,
        1.0 if w.endswith("er") else 0.0,
        1.0 if w.endswith("ez") else 0.0,
        1.0 if w.endswith("é") else 0.0,
        1.0 if w.endswith("és") else 0.0,
        1.0 if (w.endswith("ais") or w.endswith("ait")) else 0.0,
        1.0 if w.endswith("aient") else 0.0,
        1.0 if "'" in w else 0.0,
        1.0 if n <= 3 else 0.0,
        1.0 if n >= 7 else 0.0,
    ]


def build_suffix_table(word_counts: list[tuple[str, int]], max_suffixes: int = 512) -> list[str]:
    """Build deterministic collision-free table of top French suffixes (len 1..5). Index 0 = '' (NONE)."""
    # Always pin high-value French grammatical/inflectional suffixes first
    pinned = [
        "", "s", "x", "e", "es", "é", "és", "ée", "ées", "er", "ez", "ai", "ais", "ait", "aient",
        "ent", "ant", "ants", "ante", "antes", "ons", "ions", "iez", "era", "erai", "eras", "erez",
        "eront", "erait", "eraient", "ir", "is", "it", "iss", "issent", "re", "t", "d", "ds", "ts",
        "u", "us", "ue", "ues", "i", "ie", "ies", "au", "aux", "eau", "eaux", "al", "ale", "ales",
        "el", "elle", "els", "elles", "en", "enne", "ens", "ennes", "on", "onne", "ons", "onnes",
        "eur", "eurs", "euse", "euses", "teur", "teurs", "trice", "trices", "ment", "tion", "tions",
        "sion", "sions", "ique", "iques", "able", "ables", "ible", "ibles", "isme", "iste", "istes",
        "ité", "ités", "age", "ages", "ence", "ences", "ance", "ances", "oire", "oires", "aire", "aires",
    ]
    seen = set(pinned)
    counts: Counter[str] = Counter()
    for w, c in word_counts:
        if len(w) < 2:
            continue
        for k in (5, 4, 3, 2, 1):
            if len(w) >= k + 1:
                counts[w[-k:]] += c
    table = list(pinned)
    for suf, _ in counts.most_common():
        if len(table) >= max_suffixes:
            break
        if suf not in seen:
            seen.add(suf)
            table.append(suf)
    return table[:max_suffixes]


def lookup_suffix_id(word: str, suf_to_id: dict[str, int]) -> int:
    """Return longest matching suffix ID (lengths 5..1), else 0."""
    n = len(word)
    for k in (5, 4, 3, 2, 1):
        if n >= k:
            sid = suf_to_id.get(word[-k:])
            if sid is not None:
                return sid
    return 0


class HomophoneVocab:
    """Shared lexicon, homophone equivalence classes H(key), word table (2048), suffix table (512)."""

    def __init__(
        self,
        words_table: list[str],
        suffix_table: list[str],
        lex_log_uni: dict[str, float],
        lex_counts: dict[str, int],
        classes: dict[str, list[str]],
    ):
        self.words_table = words_table
        self.word_to_id = {w: i for i, w in enumerate(words_table)}
        self.suffix_table = suffix_table
        self.suf_to_id = {s: i for i, s in enumerate(suffix_table)}
        self.lex_log_uni = lex_log_uni
        self.lex_counts = lex_counts
        self.classes = classes  # key -> sorted list of candidates (desc frequency), len >= 2
        self.word_to_key: dict[str, str] = {}
        for k, cands in classes.items():
            for w in cands:
                self.word_to_key[w] = k

    @classmethod
    def from_words_tsv(
        cls,
        words_tsv_gz: Path,
        *,
        max_words: int = 2048,
        max_suffixes: int = 512,
        min_class_word_count: int = 25,
        max_class_size: int = 12,
    ) -> "HomophoneVocab":
        raw_rows: list[tuple[str, int]] = []
        total_count = 0
        opener = gzip.open if str(words_tsv_gz).endswith(".gz") else open
        with opener(words_tsv_gz, "rt", encoding="utf-8") as f:
            for line in f:
                tab = line.find("\t")
                if tab <= 0:
                    continue
                w = unicodedata.normalize("NFC", line[:tab].strip().lower())
                try:
                    c = int(line[tab + 1 :].strip())
                except ValueError:
                    continue
                if w and c > 0:
                    raw_rows.append((w, c))
                    total_count += c
        raw_rows.sort(key=lambda x: (-x[1], x[0]))

        words_table = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
        seen_w = set(words_table)
        # Ensure all exact closed-class homophone words present in lexicon get dedicated word IDs first
        lex_counts = {w: c for w, c in raw_rows}
        for w in sorted(EXACT_HOMOPHONE_KEYS.keys(), key=lambda x: -lex_counts.get(x, 0)):
            if w in lex_counts and w not in seen_w and len(words_table) < max_words:
                words_table.append(w)
                seen_w.add(w)
        for w, _ in raw_rows:
            if len(words_table) >= max_words:
                break
            if w not in seen_w:
                words_table.append(w)
                seen_w.add(w)

        suffix_table = build_suffix_table(raw_rows[:30000], max_suffixes=max_suffixes)
        lex_log_uni = {w: math.log(max(c, 1) / max(total_count, 1)) for w, c in raw_rows}

        grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for w, c in raw_rows:
            if c < min_class_word_count and w not in EXACT_HOMOPHONE_KEYS:
                continue
            k = fr_homophone_key(w)
            if k:
                grouped[k].append((w, c))

        classes: dict[str, list[str]] = {}
        for k, items in grouped.items():
            if len(items) < 2:
                continue
            items.sort(key=lambda x: (-x[1], x[0]))
            cands = [w for w, _ in items[:max_class_size]]
            if len(cands) >= 2:
                classes[k] = cands

        return cls(words_table, suffix_table, lex_log_uni, lex_counts, classes)

    @classmethod
    def from_lexical_corpus(
        cls,
        corpus_gz: Path,
        words_tsv_gz: Path | None = None,
        *,
        max_lines: int = 1_200_000,
        max_words: int = 2048,
        max_suffixes: int = 512,
        min_class_word_count: int = 40,
        max_class_size: int = 12,
    ) -> "HomophoneVocab":
        """Build lexical HomophoneVocab (preserving elided tokens like c'est, l'a, s'est, qu'elle)."""
        counts: Counter[str] = Counter()
        with gzip.open(corpus_gz, "rt", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                for w in line.strip().split():
                    if w:
                        counts[w] += 1
        # Merge base acoustic lexicon counts lightly so rare in-domain words still have valid log_uni
        if words_tsv_gz is not None and words_tsv_gz.is_file():
            opener = gzip.open if str(words_tsv_gz).endswith(".gz") else open
            with opener(words_tsv_gz, "rt", encoding="utf-8") as f:
                for line in f:
                    tab = line.find("\t")
                    if tab <= 0:
                        continue
                    w = unicodedata.normalize("NFC", line[:tab].strip().lower())
                    if w and not w.endswith("'") and w not in counts:
                        try:
                            c = int(line[tab + 1 :].strip())
                        except ValueError:
                            continue
                        if c > 0:
                            counts[w] = max(1, c // 4)

        raw_rows = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        lex_counts = dict(raw_rows)

        words_table = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
        seen_w = set(words_table)
        for w in sorted(EXACT_HOMOPHONE_KEYS.keys(), key=lambda x: -lex_counts.get(x, 0)):
            if lex_counts.get(w, 0) >= 5 and w not in seen_w and len(words_table) < max_words:
                words_table.append(w)
                seen_w.add(w)
        for w, _ in raw_rows:
            if len(words_table) >= max_words:
                break
            if w not in seen_w:
                words_table.append(w)
                seen_w.add(w)

        suffix_table = build_suffix_table(raw_rows[:35000], max_suffixes=max_suffixes)
        return cls._from_tables(words_table, suffix_table, raw_rows, min_class_word_count, max_class_size)

    @classmethod
    def from_deployed(cls, words_table: list[str], suffix_table: list[str], lexicon_tsv_gz: Path) -> "HomophoneVocab":
        """The vocabulary the browser builds: tables of the INT8 binary + the shipped lexical word list.

        Must stay equivalent to `HomophoneBiGRU.attachLexicon` (js/homophone_bigru.mjs).
        """
        counts: dict[str, int] = {}
        with gzip.open(lexicon_tsv_gz, "rt", encoding="utf-8") as f:
            for line in f:
                w, tab, c = line.rstrip("\n").partition("\t")
                if w and tab and int(c) > 0:
                    counts[unicodedata.normalize("NFC", w)] = int(c)
        if any(w.endswith("'") for w in counts) or not any("'" in w for w in counts):
            raise ValueError(f"{lexicon_tsv_gz} is an acoustic list; the Bi-GRU needs a lexical one (c'est, d'un)")
        return cls._from_tables(words_table, suffix_table, sorted(counts.items(), key=lambda x: (-x[1], x[0])), 40, 12)

    @classmethod
    def _from_tables(cls, words_table, suffix_table, raw_rows, min_class_word_count, max_class_size) -> "HomophoneVocab":
        lex_counts = dict(raw_rows)
        total_count = sum(lex_counts.values())
        lex_log_uni = {w: math.log(max(c, 1) / max(total_count, 1)) for w, c in raw_rows}

        grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for w, c in raw_rows:
            if c < min_class_word_count and w not in EXACT_HOMOPHONE_KEYS:
                continue
            if w in EXACT_HOMOPHONE_KEYS and c < 5:
                continue
            k = fr_homophone_key(w)
            if k:
                grouped[k].append((w, c))

        classes: dict[str, list[str]] = {}
        for k, items in grouped.items():
            if len(items) < 2:
                continue
            items.sort(key=lambda x: (-x[1], x[0]))
            cands = [w for w, _ in items[:max_class_size]]
            if len(cands) >= 2:
                classes[k] = cands

        return cls(words_table, suffix_table, lex_log_uni, lex_counts, classes)

    def save_vocab(self, path: Path) -> None:
        payload = {
            "words_table": self.words_table,
            "suffix_table": self.suffix_table,
            "lex_log_uni": self.lex_log_uni,
            "lex_counts": self.lex_counts,
            "classes": self.classes,
        }
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=5) as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load_vocab(cls, path: Path) -> "HomophoneVocab":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            p = json.load(f)
        return cls(p["words_table"], p["suffix_table"], p["lex_log_uni"], p["lex_counts"], p["classes"])

    def encode_word(self, word: str) -> tuple[int, int, list[float], float]:
        wid = self.word_to_id.get(word, UNK_ID)
        sid = lookup_suffix_id(word, self.suf_to_id)
        morph = extract_morph_flags(word)
        luni = self.lex_log_uni.get(word, -16.0)
        return wid, sid, morph, luni

    def candidates_for(self, word: str) -> list[str]:
        k = self.word_to_key.get(word)
        if k is None:
            return []
        return self.classes[k]


class ClozeHomophoneBiGRU(nn.Module):
    """Zero-leakage Bidirectional Cloze Bi-GRU (~366k params -> ~400 KB INT8)."""

    def __init__(
        self,
        num_words: int = 2048,
        num_suffixes: int = 512,
        word_dim: int = 48,
        suf_dim: int = 24,
        morph_dim: int = 8,
        hidden_dim: int = 96,
        num_layers: int = 2,
        proj_dim: int = 64,
        ctx_mlp_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cfg = dict(
            num_words=num_words,
            num_suffixes=num_suffixes,
            word_dim=word_dim,
            suf_dim=suf_dim,
            morph_dim=morph_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            proj_dim=proj_dim,
            ctx_mlp_dim=ctx_mlp_dim,
        )
        d_in = word_dim + suf_dim + morph_dim
        self.emb_word = nn.Embedding(num_words, word_dim)
        self.emb_suf = nn.Embedding(num_suffixes, suf_dim)
        self.morph_proj = nn.Linear(NUM_MORPH_FEATS, morph_dim)

        self.fwd_gru = nn.GRU(d_in, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.bwd_gru = nn.GRU(d_in, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)

        self.ctx_fc1 = nn.Linear(2 * hidden_dim, ctx_mlp_dim)
        self.ctx_fc2 = nn.Linear(ctx_mlp_dim, proj_dim)
        self.cand_proj = nn.Linear(d_in, proj_dim)

        self.word_bias = nn.Embedding(num_words, 1)
        self.suf_bias = nn.Embedding(num_suffixes, 1)
        nn.init.zeros_(self.word_bias.weight)
        nn.init.zeros_(self.suf_bias.weight)
        self.log_uni_alpha = nn.Parameter(torch.tensor(0.35))

    def token_features(self, wids: torch.Tensor, sids: torch.Tensor, morphs: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.emb_word(wids), self.emb_suf(sids), torch.tanh(self.morph_proj(morphs))], dim=-1)

    def encode_cloze(
        self,
        wids: torch.Tensor,      # (B, L+2) including BOS at 0 and EOS at lengths+1
        sids: torch.Tensor,      # (B, L+2)
        morphs: torch.Tensor,    # (B, L+2, 16)
        lengths: torch.Tensor,   # (B,) number of real words L_b (without BOS/EOS)
    ) -> torch.Tensor:
        """Return zero-leakage cloze query q_i of shape (B, L_max, proj_dim) for real positions 0..L_max-1."""
        B, T, _ = morphs.shape
        L = T - 2
        feats = self.token_features(wids, sids, morphs)  # (B, L+2, d_in)

        # Forward GRU on [BOS, w_0, ..., w_{L-1}] -> out_fwd[:, i] has strictly seen BOS..w_{i-1}
        out_fwd, _ = self.fwd_gru(feats[:, :-1, :])  # (B, L+1, H)
        h_fwd = out_fwd[:, :L, :]  # position i sees BOS..w_{i-1}

        # Backward GRU on reversed valid suffix ending at EOS -> out_bwd_i sees strictly w_{i+1}..EOS
        # Vectorized gather (zero Python per-item loop on MPS):
        # For item b with length lb, real tokens sit at 1..lb and EOS at lb+1.
        # rev_pos[b, t] = (lb + 1 - t) clamped to [0, L+1] gives [EOS, w_{lb-1}, ..., w_0, BOS, ...]
        lens = lengths.to(feats.device)
        t_rev = torch.arange(L + 1, device=feats.device)[None, :]  # (1, L+1)
        rev_idx = (lens[:, None] + 1 - t_rev).clamp(min=0, max=L + 1)  # (B, L+1)
        rev_feats = feats.gather(1, rev_idx.unsqueeze(-1).expand(B, L + 1, feats.shape[-1]))
        out_bwd_rev, _ = self.bwd_gru(rev_feats)  # (B, L+1, H)
        # Position i in original (0..lb-1) wants state after feeding [EOS, w_{lb-1}, ..., w_{i+1}]
        # which sits at index (lb - 1 - i) in out_bwd_rev!
        t_orig = torch.arange(L, device=feats.device)[None, :]  # (1, L)
        bwd_idx = (lens[:, None] - 1 - t_orig).clamp(min=0, max=L)  # (B, L)
        h_bwd = out_bwd_rev.gather(1, bwd_idx.unsqueeze(-1).expand(B, L, h_fwd.shape[-1]))
        valid_mask = (t_orig < lens[:, None]).unsqueeze(-1)
        h_bwd = h_bwd * valid_mask

        ctx = torch.cat([h_fwd, h_bwd], dim=-1)  # (B, L, 2H)
        return self.ctx_fc2(torch.tanh(self.ctx_fc1(ctx)))  # (B, L, proj_dim)

    def score_candidates(
        self,
        q: torch.Tensor,          # (N, proj_dim)
        c_wids: torch.Tensor,     # (N, C)
        c_sids: torch.Tensor,     # (N, C)
        c_morphs: torch.Tensor,   # (N, C, 16)
        c_luni: torch.Tensor,     # (N, C)
    ) -> torch.Tensor:
        cf = self.token_features(c_wids, c_sids, c_morphs)  # (N, C, d_in)
        cp = self.cand_proj(cf)  # (N, C, proj_dim)
        dot = (q.unsqueeze(1) * cp).sum(dim=-1)  # (N, C)
        bias = self.word_bias(c_wids).squeeze(-1) + self.suf_bias(c_sids).squeeze(-1)
        return dot + bias + self.log_uni_alpha * c_luni


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def quantize_per_channel_int8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row (axis 0) INT8 quantization: arr ≈ q.astype(f32) * scale[:, None]."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        scale = max(float(np.max(np.abs(arr))) / 127.0, 1e-8)
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        return q, np.array([scale], dtype=np.float32)
    flat = arr.reshape(arr.shape[0], -1)
    scales = np.maximum(np.max(np.abs(flat), axis=1) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(flat / scales[:, None]), -127, 127).astype(np.int8).reshape(arr.shape)
    return q, scales


def export_int8_binary(model: ClozeHomophoneBiGRU, vocab: HomophoneVocab, out_bin: Path) -> dict:
    """Serialize ClozeHomophoneBiGRU into compact per-channel INT8 binary (`ECOHBG01`, <= 500 KB)."""
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    # Separate 2D weights (per-row INT8) vs 1D biases/scalars (exact FP32)
    tensor_descs = []
    payload_chunks = []
    offset = 0
    for name in sorted(sd.keys()):
        arr = sd[name]
        if arr.ndim >= 2 and arr.size >= 64:
            q, scales = quantize_per_channel_int8(arr)
            q_bytes = np.ascontiguousarray(q, dtype=np.int8).tobytes()
            s_bytes = np.ascontiguousarray(scales, dtype="<f4").tobytes()
            tensor_descs.append({
                "name": name, "dtype": "i8_row", "shape": list(arr.shape),
                "q_off": offset, "q_len": len(q_bytes),
                "s_off": offset + len(q_bytes), "s_len": len(s_bytes),
            })
            payload_chunks.append(q_bytes)
            payload_chunks.append(s_bytes)
            offset += len(q_bytes) + len(s_bytes)
        else:
            f_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            tensor_descs.append({
                "name": name, "dtype": "f32", "shape": list(arr.shape),
                "off": offset, "len": len(f_bytes),
            })
            payload_chunks.append(f_bytes)
            offset += len(f_bytes)

    header_obj = {
        "schema": "tiny-eco-fr-homophone-bigru-v1",
        "version": FORMAT_VERSION,
        "cfg": model.cfg,
        "words": vocab.words_table,
        "suffixes": vocab.suffix_table,
        "tensors": tensor_descs,
    }
    header_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    blob = MAGIC + struct.pack("<II", FORMAT_VERSION, len(header_bytes)) + header_bytes + b"".join(payload_chunks)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(blob)
    return {
        "path": str(out_bin),
        "bytes": len(blob),
        "header_bytes": len(header_bytes),
        "payload_bytes": offset,
        "params": count_parameters(model),
        "under_500kb": len(blob) <= 500_000,
    }


def load_int8_binary(bin_path: Path) -> tuple[ClozeHomophoneBiGRU, list[str], list[str], dict]:
    """Load `ECOHBG01` INT8 binary and dequantize weights into an exact ClozeHomophoneBiGRU."""
    raw = bin_path.read_bytes()
    if raw[:8] != MAGIC:
        raise ValueError(f"Invalid magic in {bin_path}")
    ver, hdr_len = struct.unpack("<II", raw[8:16])
    if ver != FORMAT_VERSION:
        raise ValueError(f"Unsupported version {ver}")
    hdr = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
    payload = raw[16 + hdr_len :]
    model = ClozeHomophoneBiGRU(**hdr["cfg"], dropout=0.0)
    sd = {}
    for td in hdr["tensors"]:
        shape = tuple(td["shape"])
        if td["dtype"] == "i8_row":
            q = np.frombuffer(payload, dtype=np.int8, count=td["q_len"], offset=td["q_off"]).reshape(shape)
            s = np.frombuffer(payload, dtype="<f4", count=td["s_len"] // 4, offset=td["s_off"])
            arr = (q.astype(np.float32).reshape(shape[0], -1) * s[:, None]).reshape(shape)
        else:
            arr = np.frombuffer(payload, dtype="<f4", count=td["len"] // 4, offset=td["off"]).reshape(shape).copy()
        sd[td["name"]] = torch.from_numpy(arr)
    model.load_state_dict(sd)
    model.eval()
    return model, hdr["words"], hdr["suffixes"], hdr


def check_same_tables(vocab: HomophoneVocab, words: list[str], suffixes: list[str]) -> None:
    """Word and suffix ids are positions in these tables: a different table silently feeds wrong embeddings."""
    for name, a, b in (("word", vocab.words_table, words), ("suffix", vocab.suffix_table, suffixes)):
        if a != b:
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            raise ValueError(f"Vocabulary and Bi-GRU binary have different {name} tables (first difference at {at})")


def self_test_homophone_keys() -> None:
    # Must be equal (true French homophones)
    must_same = [
        ("a", "à"), ("et", "est"), ("son", "sont"), ("on", "ont"), ("ou", "où"),
        ("ce", "se"), ("ces", "ses"), ("ces", "c'est"), ("la", "là"), ("la", "l'a"),
        ("sa", "ça"), ("leur", "leurs"), ("tout", "tous"), ("peu", "peut"),
        ("parlé", "parlée"), ("parlé", "parlés"), ("parlé", "parler"), ("parlé", "parlez"),
        ("parle", "parles"), ("parle", "parlent"), ("grand", "grands"), ("grande", "grandes"),
        ("bon", "bons"), ("bonne", "bonnes"), ("fait", "faits"), ("faite", "faites"),
    ]
    for a, b in must_same:
        ka, kb = fr_homophone_key(a), fr_homophone_key(b)
        assert ka == kb, f"Expected homophones {a!r}({ka}) == {b!r}({kb})"
    # Must be distinct (NOT homophones!)
    must_diff = [
        ("le", "les"), ("de", "des"), ("me", "mes"), ("te", "tes"), ("se", "ses"), ("ce", "ces"),
        ("un", "une"), ("bon", "bonne"), ("grand", "grande"), ("petit", "petite"),
        ("fait", "faite"), ("tout", "toute"), ("donc", "dont"), ("pas", "par"),
    ]
    for a, b in must_diff:
        ka, kb = fr_homophone_key(a), fr_homophone_key(b)
        assert ka != kb, f"Unexpected false merge {a!r}({ka}) == {b!r}({kb})"


if __name__ == "__main__":
    self_test_homophone_keys()
    m = ClozeHomophoneBiGRU()
    print(f"homophone_fr self-test PASSED! ClozeHomophoneBiGRU params={count_parameters(m):,}")
