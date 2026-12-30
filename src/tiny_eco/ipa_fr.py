"""Deterministic, zero-dependency French G2P -> compact 36-phoneme IPA IDs (training-only aux CTC head, 0 bytes at export).

Apache-2.0 clean-room rule-based French phonemizer covering the 35 standard Metropolitan French
phonemes + word boundary (`|`) + CTC blank (`0`), total vocab = 37.
Used strictly as an auxiliary training-time CTC supervision signal on the 80 ms bottleneck
(stripped completely at ONNX export so exported model size & runtime cost = 0 bytes / 0 ms).
"""
from __future__ import annotations

import re
import unicodedata

IPA_SYMBOLS: tuple[str, ...] = (
    "<BLK>", "|",
    # Oral vowels (10)
    "a", "e", "E", "i", "o", "O", "u", "y", "2", "@",
    # Nasal vowels (3)
    "A~", "E~", "O~",
    # Glides (3)
    "j", "w", "H",
    # Stops (6)
    "p", "b", "t", "d", "k", "g",
    # Fricatives (6)
    "f", "v", "s", "z", "S", "Z",
    # Nasals & liquids (5)
    "m", "n", "N", "l", "R",
)
IPA_TO_ID: dict[str, int] = {sym: i for i, sym in enumerate(IPA_SYMBOLS)}
IPA_VOCAB_SIZE: int = len(IPA_SYMBOLS)

# High-frequency irregular French words (exact IPA tuples)
_IRREGULAR: dict[str, tuple[str, ...]] = {
    "est": ("E",), "et": ("e",), "es": ("E",), "ai": ("e",), "aie": ("E",), "ais": ("E",), "ait": ("E",), "aient": ("E",),
    "a": ("a",), "à": ("a",), "as": ("a",),
    "un": ("E~",), "une": ("y", "n"), "des": ("d", "e"), "les": ("l", "e"), "mes": ("m", "e"), "tes": ("t", "e"),
    "ses": ("s", "e"), "ces": ("s", "e"), "c'est": ("s", "E"), "s'est": ("s", "E"),
    "le": ("l", "@"), "de": ("d", "@"), "me": ("m", "@"), "te": ("t", "@"), "se": ("s", "@"), "ce": ("s", "@"), "ne": ("n", "@"), "je": ("Z", "@"), "que": ("k", "@"),
    "en": ("A~",), "on": ("O~",), "ont": ("O~",), "son": ("s", "O~"), "sont": ("s", "O~"), "mon": ("m", "O~"), "ton": ("t", "O~"), "non": ("n", "O~"), "bon": ("b", "O~"),
    "dans": ("d", "A~"), "sans": ("s", "A~"), "cent": ("s", "A~"), "temps": ("t", "A~"), "quand": ("k", "A~"), "grand": ("g", "R", "A~"),
    "avec": ("a", "v", "E", "k"), "pour": ("p", "u", "R"), "par": ("p", "a", "R"), "sur": ("s", "y", "R"), "plus": ("p", "l", "y"),
    "tout": ("t", "u"), "tous": ("t", "u"), "toute": ("t", "u", "t"), "toutes": ("t", "u", "t"),
    "fait": ("f", "E"), "faits": ("f", "E"), "fais": ("f", "E"), "faire": ("f", "E", "R"),
    "monsieur": ("m", "@", "s", "j", "2"), "messieurs": ("m", "e", "s", "j", "2"),
    "femme": ("f", "a", "m"), "femmes": ("f", "a", "m"),
    "pays": ("p", "e", "i"), "aujourd'hui": ("o", "Z", "u", "R", "d", "H", "i"),
    "six": ("s", "i", "s"), "dix": ("d", "i", "s"), "sept": ("s", "E", "t"), "huit": ("H", "i", "t"), "neuf": ("n", "2", "f"),
    "vingt": ("v", "E~"), "deux": ("d", "2"), "trois": ("t", "R", "w", "a"), "quatre": ("k", "a", "t", "R"), "cinq": ("s", "E~", "k"),
    "ou": ("u",), "où": ("u",), "oui": ("w", "i"), "lui": ("l", "H", "i"), "qui": ("k", "i"), "quoi": ("k", "w", "a"),
    "moi": ("m", "w", "a"), "toi": ("t", "w", "a"), "soi": ("s", "w", "a"), "fois": ("f", "w", "a"), "voix": ("v", "w", "a"),
    "eu": ("y",), "eus": ("y",), "eut": ("y",), "eue": ("y",), "eues": ("y",),
    "fils": ("f", "i", "s"), "oeil": ("2", "j"), "œil": ("2", "j"), "yeux": ("j", "2"),
    "donc": ("d", "O~", "k"), "dont": ("d", "O~"), "très": ("t", "R", "E"), "mais": ("m", "E"), "jamais": ("Z", "a", "m", "E"),
    "bien": ("b", "j", "E~"), "rien": ("R", "j", "E~"), "chien": ("S", "j", "E~"), "tien": ("t", "j", "E~"), "mien": ("m", "j", "E~"),
    "eau": ("o",), "eaux": ("o",), "au": ("o",), "aux": ("o",), "beaucoup": ("b", "o", "k", "u"),
}

_VOWELS = set("aeiouyéèêëàâäîïôöùûüœæ")


def word_to_ipa(word: str) -> list[str]:
    w = unicodedata.normalize("NFC", word.lower().strip()).replace("’", "'")
    if not w:
        return []
    if w in _IRREGULAR:
        return list(_IRREGULAR[w])
    # Handle hyphenated compounds or elided clitics cleanly
    if "-" in w:
        out: list[str] = []
        for part in w.split("-"):
            out.extend(word_to_ipa(part))
        return out
    if "'" in w:
        head, tail = w.split("'", 1)
        clitic_map = {"l": ["l"], "d": ["d"], "n": ["n"], "s": ["s"], "c": ["s"], "j": ["Z"], "m": ["m"], "t": ["t"], "qu": ["k"]}
        if head in clitic_map and tail:
            return clitic_map[head] + word_to_ipa(tail)
        w = w.replace("'", "")

    # Strip silent verbal -ent (except -ment adverbs)
    if len(w) > 4 and w.endswith("ent") and not w.endswith("ment"):
        w = w[:-2]

    # Strip trailing silent plural/inflection letters when word length >= 3
    if len(w) >= 4 and w.endswith(("aient",)):
        w = w[:-5] + "è"
    elif len(w) >= 4 and w.endswith(("ées", "ée", "és", "er", "ez")):
        w = w[:-2 if w.endswith(("ée", "és", "er", "ez")) else -3] + "é"
    elif len(w) >= 4 and w.endswith(("ais", "ait")):
        w = w[:-3] + "è"
    elif len(w) >= 3 and w.endswith(("s", "x", "t", "d", "p", "z")) and not w.endswith(("ss", "tt", "pp")):
        # Preserve -es before stripping silent e
        w = w[:-1]
    if len(w) >= 3 and w.endswith("e"):
        w = w[:-1]

    phones: list[str] = []
    i, n = 0, len(w)
    while i < n:
        rem = w[i:]
        # Multi-character rules (longest match first)
        if rem.startswith("tion"):
            phones.extend(["s", "j", "O~"]); i += 4; continue
        if rem.startswith("sion"):
            phones.extend(["z" if (i > 0 and w[i - 1] in _VOWELS) else "s", "j", "O~"]); i += 4; continue
        if rem.startswith("eaux") or rem.startswith("eau"):
            phones.append("o"); i += 4 if rem.startswith("eaux") else 3; continue
        if rem.startswith("oin") and (i + 3 == n or w[i + 3] not in _VOWELS):
            phones.extend(["w", "E~"]); i += 3; continue
        if rem.startswith("ien") and (i + 3 == n or w[i + 3] not in _VOWELS and w[i + 3] != "n"):
            phones.extend(["j", "E~"]); i += 3; continue
        if rem.startswith(("ain", "ein", "aim", "eim")) and (i + 3 == n or (w[i + 3] not in _VOWELS and w[i + 3] not in "nm")):
            phones.append("E~"); i += 3; continue
        if rem.startswith(("oeu", "œu")):
            phones.append("2"); i += 3 if rem.startswith("oeu") else 2; continue
        if rem.startswith("ill") and i > 0 and w[i - 1] in _VOWELS:
            phones.append("j"); i += 3; continue
        if rem.startswith("oui"):
            phones.extend(["w", "i"]); i += 3; continue
        if rem.startswith("ch"):
            phones.append("S"); i += 2; continue
        if rem.startswith("ph"):
            phones.append("f"); i += 2; continue
        if rem.startswith("gn"):
            phones.append("N"); i += 2; continue
        if rem.startswith("qu"):
            phones.append("k"); i += 2; continue
        if rem.startswith("gu") and i + 2 < n and w[i + 2] in "eiéèêëy":
            phones.append("g"); i += 2; continue
        if rem.startswith("ge") and i + 2 < n and w[i + 2] in "aouàâô":
            phones.append("Z"); i += 2; continue
        if rem.startswith(("au",)):
            phones.append("o"); i += 2; continue
        if rem.startswith(("ou", "où", "oû")):
            phones.append("u"); i += 2; continue
        if rem.startswith(("eu", "œ")):
            phones.append("2"); i += 2 if rem.startswith("eu") else 1; continue
        if rem.startswith(("oi", "oî")):
            phones.extend(["w", "a"]); i += 2; continue
        if rem.startswith(("ai", "ei", "aî", "ê")):
            phones.append("E"); i += 2 if not rem.startswith("ê") else 1; continue
        if rem.startswith("ui"):
            phones.extend(["H", "i"]); i += 2; continue
        if rem.startswith(("an", "am", "en", "em")) and (i + 2 == n or (w[i + 2] not in _VOWELS and w[i + 2] != w[i + 1])):
            phones.append("A~"); i += 2; continue
        if rem.startswith(("on", "om")) and (i + 2 == n or (w[i + 2] not in _VOWELS and w[i + 2] != w[i + 1])):
            phones.append("O~"); i += 2; continue
        if rem.startswith(("in", "im", "un", "um", "yn", "ym")) and (i + 2 == n or (w[i + 2] not in _VOWELS and w[i + 2] != w[i + 1])):
            phones.append("E~"); i += 2; continue
        if rem.startswith("ss"):
            phones.append("s"); i += 2; continue

        ch = w[i]
        # Skip duplicate consecutive consonants
        if i + 1 < n and w[i + 1] == ch and ch not in _VOWELS:
            i += 1
            continue
        if ch == "h":
            i += 1; continue
        elif ch in "aàâä":
            phones.append("a")
        elif ch == "é":
            phones.append("e")
        elif ch in "èêë":
            phones.append("E")
        elif ch == "e":
            phones.append("E" if (i + 1 < n and w[i + 1] not in _VOWELS and (i + 2 == n or w[i + 2] not in _VOWELS)) else "@")
        elif ch in "iîïy":
            phones.append("j" if (i + 1 < n and w[i + 1] in _VOWELS) else "i")
        elif ch in "oôö":
            phones.append("o" if ch == "ô" else "O")
        elif ch in "uùûü":
            phones.append("y")
        elif ch == "c":
            phones.append("s" if (i + 1 < n and w[i + 1] in "eiéèêëy") else "k")
        elif ch == "ç":
            phones.append("s")
        elif ch == "g":
            phones.append("Z" if (i + 1 < n and w[i + 1] in "eiéèêëy") else "g")
        elif ch == "j":
            phones.append("Z")
        elif ch == "s":
            phones.append("z" if (i > 0 and i + 1 < n and w[i - 1] in _VOWELS and w[i + 1] in _VOWELS) else "s")
        elif ch == "x":
            phones.extend(["k", "s"])
        elif ch == "r":
            phones.append("R")
        elif ch in ("p", "b", "t", "d", "k", "f", "v", "z", "m", "n", "l"):
            phones.append(ch)
        elif ch == "q":
            phones.append("k")
        elif ch == "w":
            phones.append("w")
        i += 1
    return phones


def text_to_ipa_ids(text: str) -> list[int]:
    """Encode French text (acoustic or lexical) into compact IPA symbol IDs (1..36, 0=CTC blank)."""
    # Reattach split clitics before G2P if acoustic form ("l' arbre" -> "l'arbre")
    cleaned = re.sub(r"\b([a-zàâçéèêëîïôùûüœ]+')\s+", r"\1", text.lower())
    ids: list[int] = []
    words = cleaned.split()
    for wi, w in enumerate(words):
        if wi > 0:
            ids.append(IPA_TO_ID["|"])
        for ph in word_to_ipa(w):
            pid = IPA_TO_ID.get(ph)
            if pid:
                ids.append(pid)
    return ids


if __name__ == "__main__":
    for s in ["bonjour tout le monde", "c' est l' archipel", "ils ont parlé et mangé"]:
        ids = text_to_ipa_ids(s)
        print(s, "->", " ".join(IPA_SYMBOLS[i] for i in ids))
