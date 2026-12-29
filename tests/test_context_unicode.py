"""Tests for S0.2 section 4.1: Unicode context table, NFC/NFD lookup, and context_ids.u16le annex."""
import gzip
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "context"))

from build_context_ids import ABSENT_ID, build_context_ids  # noqa: E402
from build_table import count as build_count, make as build_make, parse as build_parse  # noqa: E402
from table import WordContext as PyWordContext  # noqa: E402

FR_WORDS = ["ami", "cœur", "déjà", "français", "parle", "à", "été", "œuf"]
EXTRA_LISTED_NOT_IN_TABLE = ["ornithorynque", "l'haÿ"]


def build_mini_french_bundle(tmp_path: pathlib.Path):
    """Build a real ECOCTX01 context.bin via context/build_table.py with 8 French words + <s>."""
    words_gz = tmp_path / "words.tsv.gz"
    all_words = [(w, 1000 - i * 10) for i, w in enumerate(FR_WORDS)] + [
        (w, 5) for w in EXTRA_LISTED_NOT_IN_TABLE
    ]
    with gzip.open(words_gz, "wt", encoding="utf-8") as f:
        for w, cnt in all_words:
            f.write(f"{w}\t{cnt}\n")

    counts_json = tmp_path / "counts.json"
    counts_json.write_text(
        json.dumps({w.upper(): 1000 - i * 10 for i, w in enumerate(FR_WORDS)}, ensure_ascii=False),
        encoding="utf-8",
    )

    # Valid small 3-gram ARPA (log10 probabilities summing cleanly < 1).
    # Unigram probs: each of 8 words has prob 0.08 (-1.096910), </s> has 0.10 (-1.0), <unk> has 0.26 (-0.585027)
    # <s> has 0.0 (-99.0 in ARPA convention; use -2.0 so 10**p1 stays small).
    arpa_lines = [
        "\\data\\",
        "ngram 1=11",
        "ngram 2=4",
        "ngram 3=2",
        "",
        "\\1-grams:",
        "-0.5850267\t<unk>\t0.0",
        "-2.0000000\t<s>\t-0.1000000",
        "-1.0000000\t</s>\t0.0",
    ]
    for w in FR_WORDS:
        arpa_lines.append(f"-1.0969100\t{w.upper()}\t-0.1000000")
    arpa_lines += [
        "",
        "\\2-grams:",
        "-0.5000000\t<s> AMI\t-0.1500000",
        "-0.4500000\tAMI PARLE\t-0.1500000",
        "-0.5500000\tDÉJÀ ÉTÉ\t0.0",
        "-0.6000000\tCŒUR ŒUF\t0.0",
        "",
        "\\3-grams:",
        "-0.3000000\t<s> AMI PARLE",
        "-0.3500000\tAMI PARLE FRANÇAIS",
        "",
        "\\end\\",
        "",
    ]
    arpa_path = tmp_path / "mini.arpa"
    arpa_path.write_text("\n".join(arpa_lines), encoding="utf-8")

    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(
        "\n".join(
            [
                "AMI PARLE FRANÇAIS",
                "AMI PARLE À CŒUR",
                "DÉJÀ ÉTÉ CŒUR ŒUF",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    work = tmp_path / "work"
    ctx_bin = tmp_path / "context.bin"
    build_parse(str(arpa_path), str(words_gz), str(counts_json), str(work))
    build_count(str(work), [str(corpus_path)])
    build_make(str(work), str(ctx_bin), 0)

    annex = tmp_path / "context_ids.u16le"
    meta = build_context_ids(words_gz, ctx_bin, annex)
    return words_gz, ctx_bin, annex, meta


class TestUnicodeContextTable(unittest.TestCase):
    def test_python_and_js_lookup_parity_nfc_nfd_prefixes_and_last_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            words_gz, ctx_bin, annex, meta = build_mini_french_bundle(tmp_path)

            py_table = PyWordContext(ctx_bin)
            # 8 French words + <s> = 9 entries
            self.assertEqual(py_table.words, 9)
            self.assertGreaterEqual(py_table.bos, 0)
            self.assertLess(py_table.bos, py_table.words)

            # Check Python lookup on all 8 NFC + NFD + absent + strict prefix + last ID
            py_ids = {w: py_table.id(w) for w in FR_WORDS}
            for w, idx in py_ids.items():
                self.assertGreaterEqual(idx, 0, f"Python failed to find {w}")
                self.assertEqual(py_table.word(idx), w)

            # NFD forms must map to exact same IDs
            nfd_pairs = [
                ("e\u0301te\u0301", "été"),
                ("de\u0301ja\u0300", "déjà"),
                ("franc\u0327ais", "français"),
                ("a\u0300", "à"),
            ]
            for nfd, nfc in nfd_pairs:
                self.assertEqual(py_table.id(nfd), py_ids[nfc])

            # Absent words & strict prefixes
            for missing in ("absent", "ornithorynque", "am", "cœu", "déj", "fran", "œu"):
                self.assertEqual(py_table.id(missing), -1)

            # Last ID (V - 1)
            last_word = py_table.word(py_table.words - 1)
            self.assertEqual(py_table.id(last_word), py_table.words - 1)

            # Check annex metadata
            self.assertEqual(meta["words_count"], len(FR_WORDS) + len(EXTRA_LISTED_NOT_IN_TABLE))
            self.assertEqual(meta["matched"], len(FR_WORDS))
            self.assertEqual(meta["absent"], len(EXTRA_LISTED_NOT_IN_TABLE))
            self.assertEqual(meta["bos_id"], py_table.bos)

            # Build test walk scores in Python
            walk = ["ami", "parle", "français", "ornithorynque", "déjà", "été", "cœur", "œuf", "à"]
            w, p = py_table.bos, -1
            py_scores = []
            for word in walk:
                u, w, p = py_table.score(w, p, py_table.id(word))
                py_scores.append([u, w, p])

            # Now test JS WordContext against the EXACT same context.bin and annex!
            js_script = """
import fs from "node:fs";
import zlib from "node:zlib";
import { WordContext } from "./js/word_context.mjs";
import { WordList } from "./js/listhead.mjs";

const [ctxPath, wordsPath, annexPath, payloadJson] = process.argv.slice(1);
const payload = JSON.parse(payloadJson);
const bytes = fs.readFileSync(ctxPath);
const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
const table = new WordContext(buf);

const found = {};
for (const w of payload.words) found[w] = table.id(w);
const nfdFound = {};
for (const [nfd] of payload.nfdPairs) nfdFound[nfd] = table.id(nfd);
const missingFound = {};
for (const m of payload.missing) missingFound[m] = table.id(m);
const lastId = table.id(payload.lastWord);

let w = table.bos, p = -1;
const walkScores = [];
for (const word of payload.walk) {
  const u = table.score(w, p, table.id(word));
  w = table.w;
  p = table.p;
  walkScores.push([u, w, p]);
}

// Also test WordList + context_ids.u16le annex
const tsv = zlib.gunzipSync(fs.readFileSync(wordsPath)).toString("utf8");
const annexBytes = fs.readFileSync(annexPath);
const annexU16 = new Uint16Array(annexBytes.buffer, annexBytes.byteOffset, annexBytes.byteLength / 2);
const wl = new WordList(tsv, annexU16);
const annexIds = {};
for (const word of [...payload.words, ...payload.extraListed]) {
  const node = wl.findNode(word);
  annexIds[word] = { has: wl.has(word), ctxId: wl.contextIdAt(node) };
}

console.log(JSON.stringify({
  bos: table.bos,
  found,
  nfdFound,
  missingFound,
  lastId,
  walkScores,
  annexIds,
  memoryBytes: wl.memoryBytes(),
}));
"""
            payload = {
                "words": FR_WORDS,
                "nfdPairs": nfd_pairs,
                "missing": ["absent", "ornithorynque", "am", "cœu", "déj", "fran", "œu"],
                "lastWord": last_word,
                "walk": walk,
                "extraListed": EXTRA_LISTED_NOT_IN_TABLE,
            }
            proc = subprocess.run(
                [
                    "node",
                    "--input-type=module",
                    "-e",
                    js_script,
                    str(ctx_bin),
                    str(words_gz),
                    str(annex),
                    json.dumps(payload, ensure_ascii=False),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            js_out = json.loads(proc.stdout)
            self.assertEqual(js_out["bos"], py_table.bos)
            self.assertEqual(js_out["found"], py_ids)
            for nfd, nfc in nfd_pairs:
                self.assertEqual(js_out["nfdFound"][nfd], py_ids[nfc])
            for m in payload["missing"]:
                self.assertEqual(js_out["missingFound"][m], -1)
            self.assertEqual(js_out["lastId"], py_table.words - 1)
            self.assertEqual(js_out["walkScores"], py_scores)

            # Annex IDs match table IDs for present words, and -1 while still lexically known for extraListed
            for word in FR_WORDS:
                self.assertTrue(js_out["annexIds"][word]["has"])
                self.assertEqual(js_out["annexIds"][word]["ctxId"], py_ids[word])
            for word in EXTRA_LISTED_NOT_IN_TABLE:
                self.assertTrue(js_out["annexIds"][word]["has"])
                self.assertEqual(js_out["annexIds"][word]["ctxId"], -1)
            self.assertGreater(js_out["memoryBytes"], 0)

    def test_annex_rejects_duplicate_and_three_column_tsv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            _, ctx_bin, _, _ = build_mini_french_bundle(tmp_path)

            dup_tsv = tmp_path / "dup.tsv.gz"
            with gzip.open(dup_tsv, "wt", encoding="utf-8") as f:
                f.write("ami\t10\nami\t5\n")
            with self.assertRaises(ValueError):
                build_context_ids(dup_tsv, ctx_bin, tmp_path / "out1.u16le")

            col3_tsv = tmp_path / "col3.tsv.gz"
            with gzip.open(col3_tsv, "wt", encoding="utf-8") as f:
                f.write("ami\t10\t99\n")
            with self.assertRaises(ValueError):
                build_context_ids(col3_tsv, ctx_bin, tmp_path / "out2.u16le")


if __name__ == "__main__":
    unittest.main()
