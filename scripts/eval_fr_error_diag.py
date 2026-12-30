#!/usr/bin/env python3
"""Diagnostic d'erreurs ASR français (A0) sur les prédictions per-clip JSONL.

Décompose les erreurs mot-à-mot (S/D/I + CER) pour un système donné (et le gap Oracle@8) :
- Substitutions homophones / morphosyntaxiques FR (même clé phonétique FR : -é/-er/-ez/-ai,
  -ais/-ait/-aient, finales muettes -s/-x/-t/-d/-ent, a/à, et/est, ses/ces/c'est...)
- Substitutions OOV (mot de référence absent du lexique words.tsv.gz)
- Substitutions quasi-homophones (distance phonétique <= 1 char, ex. liaison ou e caduc)
- Substitutions acoustiques pures
- Suppressions (D) et Insertions (I)
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import unicodedata
from pathlib import Path


def fr_phonetic_key(word: str) -> str:
    """Clé phonétique déterministe approximative du français pour détecter les homophones/flexions."""
    w = unicodedata.normalize("NFC", word.lower().strip())
    if not w:
        return ""
    # Normalise apostrophes / tirets internes
    w = w.replace("’", "'").replace("-", "")
    # Cas fréquents exacts à homophonie grammaticale connue
    exact = {
        "a": "A", "à": "A", "as": "A",
        "et": "E", "est": "E", "es": "E", "ai": "E", "aie": "E", "aient": "E", "ait": "E", "ais": "E",
        "ou": "U", "où": "U",
        "on": "ON", "ont": "ON",
        "son": "SON", "sont": "SON",
        "se": "SE", "ce": "SE",
        "ses": "SE2", "ces": "SE2", "c'est": "SE2", "s'est": "SE2", "sais": "SE2", "sait": "SE2",
        "sa": "SA", "ça": "SA",
        "la": "LA", "là": "LA", "l'a": "LA", "l'as": "LA",
        "ma": "MA", "m'a": "MA",
        "ta": "TA", "t'a": "TA",
        "ni": "NI", "n'y": "NI",
        "si": "SI", "s'y": "SI",
        "peu": "PEU", "peux": "PEU", "peut": "PEU",
        "tout": "TU", "tous": "TU", "toux": "TU",
        "leur": "LER", "leurs": "LER",
        "sans": "SAN", "cent": "SAN", "cents": "SAN", "sens": "SAN", "sent": "SAN", "s'en": "SAN",
        "dans": "DAN", "d'en": "DAN", "dent": "DAN", "dents": "DAN",
        "quand": "KAN", "quant": "KAN", "qu'en": "KAN",
        "quel": "KEL", "quelle": "KEL", "quels": "KEL", "quelles": "KEL", "qu'elle": "KEL", "qu'elles": "KEL",
        "mais": "ME", "mes": "ME", "met": "ME", "mets": "ME", "m'est": "ME",
        "dont": "DON", "donc": "DON", "don": "DON", "dons": "DON",
    }
    if w in exact:
        return exact[w]

    w = w.replace("'", "")
    # Normalise les digrammes sensibles au contexte avant de remplacer les terminaisons
    w = re.sub(r"ge(?=[aouàâô])", "J", w)
    w = re.sub(r"g(?=[eiéèêëy])", "J", w)
    w = re.sub(r"c(?=[eiéèêëy])", "S", w)

    # Terminaisons verbales & flexions homophones avant normalisation générale
    w = re.sub(r"(?:aient|erait|eraient)$", lambda m: "E" if m.group(0) == "aient" else "ERE", w)
    w = re.sub(r"(?:ées|ée|és|é|er|ez|ais|ait|ai)$", "E", w)
    # En français, -ent verbal muet préserve la consonne précédente (comme -e/-es), sauf adverbes -ment
    if len(w) > 4 and w.endswith("ent") and not w.endswith("ment"):
        w = w[:-2]  # chantent -> chante
    w = re.sub(r"eaux?$", "O", w)
    w = re.sub(r"aux?$", "O", w)

    # Digrammes / trigrammes phonétiques français
    reps = [
        ("eau", "O"), ("au", "O"), ("ou", "U"), ("où", "U"), ("oû", "U"),
        ("oeu", "EU"), ("œu", "EU"), ("eu", "EU"), ("œ", "EU"),
        ("ain", "IN"), ("ein", "IN"), ("aim", "IN"), ("eim", "IN"),
        ("ien", "IAN"), ("oin", "OIN"),
        ("tion", "SION"), ("sion", "SION"),
        ("ch", "SH"), ("ph", "F"), ("qu", "K"), ("gu", "G"), ("gn", "NY"),
        ("ç", "S"), ("c", "K"), ("k", "K"),
        ("x", "KS"),
        ("(?<=[aeiouyéèêëàâîïôûù])s(?=[aeiouyéèêëàâîïôûù])", "Z"),
        ("ss", "S"),
        ("an(?![aeiouyéèêëàâîïôûùn])", "AN"), ("am(?![aeiouyéèêëàâîïôûùm])", "AN"),
        ("en(?![aeiouyéèêëàâîïôûùn])", "AN"), ("em(?![aeiouyéèêëàâîïôûùm])", "AN"),
        ("on(?![aeiouyéèêëàâîïôûùn])", "ON"), ("om(?![aeiouyéèêëàâîïôûùm])", "ON"),
        ("in(?![aeiouyéèêëàâîïôûùn])", "IN"), ("im(?![aeiouyéèêëàâîïôûùm])", "IN"),
        ("un(?![aeiouyéèêëàâîïôûùn])", "IN"), ("yn(?![aeiouyéèêëàâîïôûùn])", "IN"),
        ("h", ""),
        ("[éèêë]", "E"), ("[àâä]", "A"), ("[îïy]", "I"), ("[ôö]", "O"), ("[ùûü]", "Y"),
    ]
    for pat, rep in reps:
        w = re.sub(pat, rep, w)

    # Retrait des consonnes / e muets finaux (mots de >= 3 chars)
    if len(w) >= 3:
        w = re.sub(r"[sxtpdgz]+$", "", w)
    if len(w) >= 3 and w.endswith("e"):
        w = w[:-1]
    # Réduction des consonnes doublées
    w = re.sub(r"([a-zA-Z])\1+", r"\1", w)
    return w.upper()


def align_words(ref: list[str], hyp: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Alignement Levenshtein mot-à-mot -> liste de ('ok'|'sub'|'del'|'ins', ref_w, hyp_w)."""
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    bt = [[0] * (n + 1) for _ in range(m + 1)]  # 0=diag, 1=up(del), 2=left(ins)
    for i in range(1, m + 1):
        dp[i][0] = i
        bt[i][0] = 1
    for j in range(1, n + 1):
        dp[0][j] = j
        bt[0][j] = 2
    for i in range(1, m + 1):
        ri = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            d = dp[i - 1][j - 1] + cost
            u = dp[i - 1][j] + 1
            l = dp[i][j - 1] + 1
            if d <= u and d <= l:
                dp[i][j] = d
                bt[i][j] = 0
            elif u <= l:
                dp[i][j] = u
                bt[i][j] = 1
            else:
                dp[i][j] = l
                bt[i][j] = 2
    out = []
    i, j = m, n
    while i > 0 or j > 0:
        b = bt[i][j]
        if i > 0 and j > 0 and b == 0:
            op = "ok" if ref[i - 1] == hyp[j - 1] else "sub"
            out.append((op, ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or b == 1):
            out.append(("del", ref[i - 1], None))
            i -= 1
        else:
            out.append(("ins", None, hyp[j - 1]))
            j -= 1
    out.reverse()
    return out


def char_edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        ai = a[i - 1]
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev = cur
    return prev[n]


def load_lexicon(words_path: Path | None) -> set[str]:
    if not words_path or not words_path.exists():
        return set()
    opener = gzip.open if words_path.suffix == ".gz" else open
    vocab = set()
    with opener(words_path, "rt", encoding="utf-8") as f:
        for line in f:
            tok = line.strip().split("\t", 1)[0].strip().lower()
            if tok:
                vocab.add(unicodedata.normalize("NFC", tok))
    return vocab


def analyze_records(records: list[dict], system: str, lexicon: set[str]) -> dict:
    def empty_bucket():
        return {
            "clips": 0, "ref_words": 0, "ref_chars": 0, "char_errs": 0,
            "sub": 0, "del": 0, "ins": 0,
            "sub_homophone": 0, "sub_near_phon": 0, "sub_oov_ref": 0, "sub_acoustic": 0,
            "del_oov_ref": 0,
            "oracle8_top1_errs": 0, "oracle8_best_errs": 0,
            "oracle8_recovered_total": 0, "oracle8_recovered_homophone": 0,
            "top_homophone_pairs": collections.Counter(),
        }

    buckets = collections.defaultdict(empty_bucket)
    overall = empty_bucket()

    for rec in records:
        sp = rec["split"]
        ref_str = unicodedata.normalize("NFC", rec["ref_lexical"].strip())
        hyp_str = unicodedata.normalize("NFC", rec["preds"][system].strip())
        ref_w = ref_str.split() if ref_str else []
        hyp_w = hyp_str.split() if hyp_str else []
        ops = align_words(ref_w, hyp_w)
        cerr = char_edit_distance(ref_str, hyp_str)

        o8_top1 = rec.get("oracle8_top1")
        o8_best = rec.get("oracle8_best")
        o8_rec_tot = 0
        o8_rec_hom = 0
        o8_t1_e = 0
        o8_b_e = 0
        if o8_top1 is not None and o8_best is not None:
            t1_w = unicodedata.normalize("NFC", o8_top1.strip()).split()
            b_w = unicodedata.normalize("NFC", o8_best.strip()).split()
            t1_ops = align_words(ref_w, t1_w)
            b_ops = align_words(ref_w, b_w)
            o8_t1_e = sum(1 for op, _, _ in t1_ops if op != "ok")
            o8_b_e = sum(1 for op, _, _ in b_ops if op != "ok")
            o8_rec_tot = max(0, o8_t1_e - o8_b_e)
            if o8_rec_tot > 0:
                t1_hom = sum(1 for op, rw, hw in t1_ops if op == "sub" and fr_phonetic_key(rw) == fr_phonetic_key(hw))
                b_hom = sum(1 for op, rw, hw in b_ops if op == "sub" and fr_phonetic_key(rw) == fr_phonetic_key(hw))
                o8_rec_hom = max(0, t1_hom - b_hom)

        for b in (buckets[sp], overall):
            b["clips"] += 1
            b["ref_words"] += len(ref_w)
            b["ref_chars"] += len(ref_str)
            b["char_errs"] += cerr
            b["oracle8_top1_errs"] += o8_t1_e
            b["oracle8_best_errs"] += o8_b_e
            b["oracle8_recovered_total"] += o8_rec_tot
            b["oracle8_recovered_homophone"] += o8_rec_hom
            for op, rw, hw in ops:
                if op == "del":
                    b["del"] += 1
                    if lexicon and rw not in lexicon:
                        b["del_oov_ref"] += 1
                elif op == "ins":
                    b["ins"] += 1
                elif op == "sub":
                    b["sub"] += 1
                    rk, hk = fr_phonetic_key(rw), fr_phonetic_key(hw)
                    if rk and rk == hk:
                        b["sub_homophone"] += 1
                        b["top_homophone_pairs"][f"{rw} -> {hw}"] += 1
                    elif lexicon and rw not in lexicon:
                        b["sub_oov_ref"] += 1
                    elif rk and hk and char_edit_distance(rk, hk) <= 1 and max(len(rk), len(hk)) >= 3:
                        b["sub_near_phon"] += 1
                    else:
                        b["sub_acoustic"] += 1

    def finalize(b: dict) -> dict:
        w = max(1, b["ref_words"])
        tot_err = b["sub"] + b["del"] + b["ins"]
        e_denom = max(1, tot_err)
        out = {
            "clips": b["clips"],
            "ref_words": b["ref_words"],
            "wer_pct": round(100.0 * tot_err / w, 3),
            "cer_pct": round(100.0 * b["char_errs"] / max(1, b["ref_chars"]), 3),
            "sub_pct": round(100.0 * b["sub"] / w, 3),
            "del_pct": round(100.0 * b["del"] / w, 3),
            "ins_pct": round(100.0 * b["ins"] / w, 3),
            "error_share_pct": {
                "sub_homophone": round(100.0 * b["sub_homophone"] / e_denom, 2),
                "sub_near_phon": round(100.0 * b["sub_near_phon"] / e_denom, 2),
                "sub_oov_ref": round(100.0 * b["sub_oov_ref"] / e_denom, 2),
                "sub_acoustic": round(100.0 * b["sub_acoustic"] / e_denom, 2),
                "del": round(100.0 * b["del"] / e_denom, 2),
                "ins": round(100.0 * b["ins"] / e_denom, 2),
            },
            "homophone_wer_pp": round(100.0 * b["sub_homophone"] / w, 3),
            "near_phon_wer_pp": round(100.0 * b["sub_near_phon"] / w, 3),
            "oov_err_wer_pp": round(100.0 * (b["sub_oov_ref"] + b["del_oov_ref"]) / w, 3),
            "top_homophones": b["top_homophone_pairs"].most_common(15),
        }
        if b["oracle8_top1_errs"] > 0:
            gap_pp = 100.0 * (b["oracle8_top1_errs"] - b["oracle8_best_errs"]) / w
            out["oracle8_diag"] = {
                "gap_pp": round(gap_pp, 3),
                "recovered_errors": b["oracle8_recovered_total"],
                "recovered_homophone_errors": b["oracle8_recovered_homophone"],
                "recovered_homophone_share_pct": round(
                    100.0 * b["oracle8_recovered_homophone"] / max(1, b["oracle8_recovered_total"]), 2
                ),
            }
        return out

    by_split = {sp: finalize(b) for sp, b in sorted(buckets.items())}
    macro_wer = round(sum(v["wer_pct"] for v in by_split.values()) / max(1, len(by_split)), 3)
    macro_cer = round(sum(v["cer_pct"] for v in by_split.values()) / max(1, len(by_split)), 3)
    macro_hom = round(sum(v["homophone_wer_pp"] for v in by_split.values()) / max(1, len(by_split)), 3)
    macro_oov = round(sum(v["oov_err_wer_pp"] for v in by_split.values()) / max(1, len(by_split)), 3)
    return {
        "system": system,
        "macro": {
            "wer_pct": macro_wer,
            "cer_pct": macro_cer,
            "homophone_wer_pp": macro_hom,
            "oov_err_wer_pp": macro_oov,
        },
        "micro_overall": finalize(overall),
        "by_split": by_split,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-clip", type=Path, required=True, help="JSONL from eval_s2_decoder_ablation.mjs")
    ap.add_argument("--systems", nargs="+", default=["greedy_ctc", "head2_c0"])
    ap.add_argument("--words", type=Path, default=None, help="Optional words.tsv.gz for OOV share")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    records = [json.loads(line) for line in args.per_clip.read_text(encoding="utf-8").splitlines() if line.strip()]
    lex = load_lexicon(args.words)
    report = {
        "per_clip": str(args.per_clip),
        "lexicon_size": len(lex),
        "systems": {s: analyze_records(records, s, lex) for s in args.systems},
    }
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
