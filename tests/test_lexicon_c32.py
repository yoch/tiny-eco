"""Tests for S0.3: French 2-column lexicon, C0 vs C0-reduced vs C32 classes, and no double-counting."""
import gzip
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "context"))

from build_fr_lexicon import build_lexicon  # noqa: E402
from build_table import count as build_count, make as build_make, parse as build_parse  # noqa: E402
from c32_classes import (  # noqa: E402
    C0_CAP,
    C32_CLASSES,
    C32_EXPLICIT_CAP,
    C32_MAX_CLASSES,
    assert_no_pseudo_symbols_emitted,
    assign_c32_class,
    is_c32_pseudo_symbol,
    map_word_for_c32,
    transform_corpus_for_c32,
)
from table import WordContext as PyWordContext  # noqa: E402


class TestLexiconAndC32(unittest.TestCase):
    def test_lexicon_strictly_two_columns_and_coverage(self):
        train_lines = [
            "l' homme a un cœur",
            "l' ami parle français",
            "les ornithorynques nagent",
            "il porte une lourde charge",
        ]
        dev_lines = ["l' homme parle à un inconnu"]
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "words.tsv.gz"
            rep = build_lexicon(train_lines, out, max_words=150_000, dev_lines=dev_lines)
            self.assertFalse(rep["artificially_padded"])
            self.assertEqual(rep["kept_words"], rep["observed_types"])
            self.assertGreater(rep["dev_coverage"]["token_coverage"], 0.5)
            self.assertLess(rep["dev_coverage"]["token_coverage"], 1.0)

            with gzip.open(out, "rt", encoding="utf-8") as f:
                lines = [line.rstrip("\n") for line in f if line.strip()]
            self.assertEqual(len(lines), rep["kept_words"])
            seen = set()
            for line in lines:
                parts = line.split("\t")
                self.assertEqual(len(parts), 2, f"Expected strictly 2 columns: {line!r}")
                self.assertNotIn(parts[0], seen)
                seen.add(parts[0])
                self.assertTrue(parts[1].isdigit())

    def test_c32_budget_manual_cases_and_pseudo_symbol_guard(self):
        self.assertEqual(C0_CAP, 65534)
        self.assertEqual(C32_EXPLICIT_CAP, 65502)
        self.assertLessEqual(len(C32_CLASSES), C32_MAX_CLASSES)

        # Manual verification cases required by Cahier Section 5:
        explicit = {"les", "nagent", "il", "la", "une"}
        lexicon = explicit | {"ornithorynques", "myrmécophages", "porte"}

        # 1. "les ornithorynques nagent": explicit words stay explicit, rare listed noun gets class!
        s1 = transform_corpus_for_c32(["les ornithorynques nagent"], explicit_words=explicit, lexicon_words=lexicon)[0]
        toks1 = s1.split()
        self.assertEqual(toks1[0], "les")
        self.assertTrue(is_c32_pseudo_symbol(toks1[1]))
        self.assertEqual(toks1[1], "__c32_noun_pl_s__")
        self.assertEqual(toks1[2], "nagent")

        # 2. Ambiguous form ("porte") -> __c32_ambig__
        self.assertEqual(assign_c32_class("porte"), "__c32_ambig__")

        # 3. Two consecutive rare listed words ("ornithorynques myrmécophages")
        s3 = transform_corpus_for_c32(["ornithorynques myrmécophages"], explicit_words=explicit, lexicon_words=lexicon)[0]
        toks3 = s3.split()
        self.assertEqual(toks3, ["__c32_noun_pl_s__", "__c32_noun_m_pl__"])

        # 4. Truly OOV word (not in lexicon) receives None -> stays absent (-1), NOT mapped to class!
        self.assertIsNone(map_word_for_c32("xyzblabla", explicit_words=explicit, lexicon_words=lexicon))

        # 5. Pseudo-symbols forbidden in ASR text emission
        assert_no_pseudo_symbols_emitted("les ornithorynques nagent")
        with self.assertRaises(ValueError):
            assert_no_pseudo_symbols_emitted("les __c32_noun_pl_s__ nagent")

    def test_c32_table_build_and_js_reader_lookup_without_double_counting(self):
        """Build a real C32 ECOCTX01 table via build_table.py and verify pseudo-symbols survive sort & JS lookup."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            # Lexicon for build_table includes explicit words + C32 class pseudo-symbols
            words_gz = tmp_path / "words_c32_build.tsv.gz"
            c32_vocab = ["les", "nagent", "__c32_noun_pl_s__", "__c32_ambig__", "__c32_noun_m_pl__"]
            with gzip.open(words_gz, "wt", encoding="utf-8") as f:
                for i, w in enumerate(c32_vocab):
                    f.write(f"{w}\t{500 - i * 10}\n")

            counts_json = tmp_path / "counts.json"
            counts_json.write_text(json.dumps({w.upper(): 500 - i * 10 for i, w in enumerate(c32_vocab)}), encoding="utf-8")

            arpa_lines = [
                "\\data\\",
                "ngram 1=8",
                "ngram 2=3",
                "ngram 3=1",
                "",
                "\\1-grams:",
                "-0.6000000\t<unk>\t0.0",
                "-2.0000000\t<s>\t-0.1000000",
                "-1.0000000\t</s>\t0.0",
                "-1.1000000\tLES\t-0.1000000",
                "-1.2000000\tNAGENT\t-0.1000000",
                "-1.2500000\t__C32_NOUN_PL_S__\t-0.1000000",
                "-1.3000000\t__C32_AMBIG__\t-0.1000000",
                "-1.3500000\t__C32_NOUN_M_PL__\t-0.1000000",
                "",
                "\\2-grams:",
                "-0.4500000\tLES __C32_NOUN_PL_S__\t-0.1200000",
                "-0.5000000\t__C32_NOUN_PL_S__ NAGENT\t0.0",
                "-0.5500000\t__C32_NOUN_PL_S__ __C32_NOUN_M_PL__\t0.0",
                "",
                "\\3-grams:",
                "-0.3000000\tLES __C32_NOUN_PL_S__ NAGENT",
                "",
                "\\end\\",
                "",
            ]
            arpa = tmp_path / "c32.arpa"
            arpa.write_text("\n".join(arpa_lines), encoding="utf-8")
            corpus = tmp_path / "c32.txt"
            corpus.write_text("LES __C32_NOUN_PL_S__ NAGENT\n__C32_NOUN_PL_S__ __C32_NOUN_M_PL__\n", encoding="utf-8")

            work = tmp_path / "work"
            ctx_bin = tmp_path / "c32.bin"
            build_parse(str(arpa), str(words_gz), str(counts_json), str(work))
            build_count(str(work), [str(corpus)])
            build_make(str(work), str(ctx_bin), 0)

            t = PyWordContext(ctx_bin)
            # Verify pseudo-symbols survived filtering and have valid sorted IDs (not colliding with BOS)
            for sym in ("__c32_noun_pl_s__", "__c32_ambig__", "__c32_noun_m_pl__"):
                sid = t.id(sym)
                self.assertGreaterEqual(sid, 0, f"Class symbol {sym} lost in build_table")
                self.assertNotEqual(sid, t.bos)
                self.assertEqual(t.word(sid), sym)

            # Verify triple score for "les" -> __c32_noun_pl_s__ -> "nagent" is positive!
            u1, w, p = t.score(t.bos, -1, t.id("les"))
            u2, w, p = t.score(w, p, t.id("__c32_noun_pl_s__"))
            u3, w, p = t.score(w, p, t.id("nagent"))
            self.assertGreater(u2, 0)
            self.assertGreater(u3, 0)

            # Also verify C0-reduced (cap=2) builds cleanly and strictly limits words to <= 2 + bos
            work_red = tmp_path / "work_red"
            ctx_red = tmp_path / "c0_red.bin"
            build_parse(str(arpa), str(words_gz), str(counts_json), str(work_red), cap=2)
            build_count(str(work_red), [str(corpus)])
            build_make(str(work_red), str(ctx_red), 0)
            t_red = PyWordContext(ctx_red)
            self.assertLessEqual(t_red.words, 3)  # at most 2 words + <s>

            # Verify in JS LivePrefixReader: C32 classMapper scores "les ornithorynques nagent" via class ID,
            # emits NO pseudo-symbol, and does NOT add wl.word[node] (no double-counting of unigram log-prob)!
            js_code = """
import fs from "node:fs";
import { WordContext } from "./js/word_context.mjs";
import { WordList } from "./js/listhead.mjs";
import { LivePrefixReader } from "./js/live_prefix.mjs";
import { makeZeroHead } from "./tests/js/helpers.mjs";

const bytes = fs.readFileSync(process.argv[1]);
const table = new WordContext(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const wl = new WordList("les\\t1000\\nnagent\\t500\\nornithorynques\\t2\\n");
const pieces = ["<blank>", "<unk>", "▁les", "▁ornithorynques", "▁nagent"];
while (pieces.length < 256) pieces.push(`p${pieces.length}`);
const { meta, buffer } = makeZeroHead(256, 160);
const reader = new LivePrefixReader(meta, buffer, pieces, wl, {});
reader.useContext(table, {
  weight: 0.2,
  word_cost: -0.5,
  unlisted: -5,
  partial: -5,
  width: 8,
  prune: 12,
  use_annex_ids: false,
  classMapper: (w) => (w === "ornithorynques" ? "__c32_noun_pl_s__" : null),
});

const root = { id: 0, parent: null, units: 0, count: 0, off: 0, tw: table.bos, tp: -1, open: "", node: 0, rank: 0 };
const p1 = { id: 2, parent: root };
reader.contextRank(p1);
const p2 = { id: 3, parent: p1 };
reader.contextRank(p2);
const p3 = { id: 4, parent: p2 };
reader.contextRank(p3);
const done = reader.finishWord(p3);

// Expected rank with NO unigram double-counting: purely unit * units + wordCost * count + unlisted * off
const c = reader.wordContext;
const expectedFinalRank = c.unit * done.units + c.wordCost * done.count + c.unlisted * done.off;
console.log(JSON.stringify({
  classFallbacks: c.stats.classFallbacks,
  units: done.units,
  count: done.count,
  off: done.off,
  expectedFinalRank,
  p3RankBeforeClose: p3.rank,
  p3WordLogpNotAdded: Math.abs(p3.rank - (c.unit * p3.units + c.wordCost * p3.count)) < 1e-12,
  text: reader.piecesToText([2, 3, 4]),
}));
"""
            proc = subprocess.run(
                ["node", "--input-type=module", "-e", js_code, str(ctx_bin)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            out = json.loads(proc.stdout)
            self.assertEqual(out["classFallbacks"], 1)
            self.assertEqual(out["off"], 0)
            self.assertEqual(out["count"], 3)
            self.assertEqual(out["units"], u1 + u2 + u3)
            self.assertTrue(out["p3WordLogpNotAdded"])
            self.assertEqual(out["text"], "les ornithorynques nagent")
            assert_no_pseudo_symbols_emitted(out["text"])


if __name__ == "__main__":
    unittest.main()
