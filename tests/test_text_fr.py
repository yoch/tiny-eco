import json
import pathlib
import subprocess
import unittest

from tiny_eco.text import normalise_text
from tiny_eco.text_fr import (
    CONTRACT_VERSION,
    acoustic_to_lexical,
    normalise_batch_fr,
    normalise_fr,
)

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures" / "cas-fr.jsonl"


def load_cases():
    return [json.loads(line) for line in FIXTURES.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestEnglishPreserved(unittest.TestCase):
    def test_upstream_english_normaliser_unchanged(self):
        self.assertEqual(normalise_text("Hello, world!"), "hello world")
        self.assertEqual(normalise_text("Don’t stop."), "don't stop")
        self.assertIsNone(normalise_text("En 1998"))
        self.assertIsNone(normalise_text("été à noël"))


class TestFrenchNormalisation(unittest.TestCase):
    def test_contract_version(self):
        self.assertEqual(CONTRACT_VERSION, "fr-v1")

    def test_all_28_acceptance_cases(self):
        cases = load_cases()
        self.assertEqual(len(cases), 28)
        for case in cases:
            with self.subTest(case_id=case["id"], raw=case["raw"]):
                res = normalise_fr(case["raw"])
                self.assertEqual(res.normalizer, "fr-v1")
                self.assertEqual(res.raw, case["raw"])
                self.assertEqual(res.status, case["status"])
                if case["status"] == "OK":
                    self.assertEqual(res.orth, case["orth"])
                    self.assertEqual(res.acoustic, case["acoustic"])
                    self.assertEqual(res.lexical, case["lexical"])
                    self.assertIsNone(res.reason)
                else:
                    self.assertIsNone(res.orth)
                    self.assertIsNone(res.acoustic)
                    self.assertIsNone(res.lexical)
                    self.assertTrue(res.reason, f"Non-OK case {case['id']} must carry a rejection reason")

    def test_idempotence_on_canonical_forms(self):
        for case in load_cases():
            if case["status"] != "OK":
                continue
            with self.subTest(case_id=case["id"]):
                first = normalise_fr(case["raw"])
                again_orth = normalise_fr(first.orth)
                self.assertEqual(again_orth.status, "OK")
                self.assertEqual(again_orth.orth, first.orth)
                self.assertEqual(again_orth.acoustic, first.acoustic)
                self.assertEqual(again_orth.lexical, first.lexical)

                again_lex = normalise_fr(first.lexical)
                self.assertEqual(again_lex.status, "OK")
                self.assertEqual(again_lex.lexical, first.lexical)
                self.assertEqual(again_lex.acoustic, first.acoustic)

                self.assertEqual(acoustic_to_lexical(first.acoustic), first.lexical)

    def test_nfd_nfc_equivalence(self):
        nfd = "De\u0301ja\u0300 franc\u0327ais a\u0300 Noe\u0308l"
        nfc = "Déjà français à Noël"
        r1 = normalise_fr(nfd)
        r2 = normalise_fr(nfc)
        self.assertEqual(r1.status, "OK")
        self.assertEqual((r1.orth, r1.acoustic, r1.lexical), (r2.orth, r2.acoustic, r2.lexical))
        self.assertEqual(r1.orth, "déjà français à noël")

    def test_consecutive_clitics_and_lexicalised_words(self):
        r1 = normalise_fr("J’m’en vais")
        self.assertEqual(r1.status, "OK")
        self.assertEqual(r1.orth, "j'm'en vais")
        self.assertEqual(r1.acoustic, "j' m' en vais")
        self.assertEqual(r1.lexical, "j'm'en vais")

        r2 = normalise_fr("Qu’aujourd’hui d’une presqu’île")
        self.assertEqual(r2.status, "OK")
        self.assertEqual(r2.orth, "qu'aujourd'hui d'une presqu'île")
        self.assertEqual(r2.acoustic, "qu' aujourd'hui d' une presqu'île")
        self.assertEqual(r2.lexical, "qu'aujourd'hui d'une presqu'île")

        r3 = normalise_fr("Un prud’homme à l’entr’acte")
        self.assertEqual(r3.status, "OK")
        self.assertEqual(r3.orth, "un prud'homme à l'entr'acte")
        self.assertEqual(r3.acoustic, "un prud'homme à l' entr'acte")
        self.assertEqual(r3.lexical, "un prud'homme à l'entr'acte")

    def test_isolated_apostrophes_and_dialogue_dashes(self):
        r_iso = normalise_fr(" '  ’ ")
        self.assertEqual(r_iso.status, "EMPTY")
        self.assertIsNotNone(r_iso.reason)

        r_quote = normalise_fr("— 'Bonjour' — dit-il -- vite !")
        self.assertEqual(r_quote.status, "OK")
        self.assertEqual(r_quote.orth, "bonjour dit-il vite")
        self.assertEqual(r_quote.acoustic, "bonjour dit il vite")
        self.assertEqual(r_quote.lexical, "bonjour dit il vite")

    def test_unknown_letters_never_silently_dropped(self):
        for bad in ("Привет", "αβγ", "bonjour 世界", "straße"):
            with self.subTest(raw=bad):
                res = normalise_fr(bad)
                self.assertEqual(res.status, "REVIEW")
                self.assertIsNone(res.orth)
                self.assertEqual(res.reason, "unknown_letter")

        # Documented proper-noun extension option
        ext = normalise_fr("García à München", allow_extended_latin=True)
        self.assertEqual(ext.status, "OK")
        self.assertEqual(ext.orth, "garcía à münchen")
        self.assertEqual(ext.acoustic, "garcía à münchen")

    def test_batch_rejection_counts_by_reason_corpus_split(self):
        records = [
            {"corpus": "mls", "split": "train", "raw": "L’homme a un cœur."},
            {"corpus": "mls", "split": "train", "raw": "En 1998"},
            {"corpus": "mls", "split": "dev", "raw": "Cinq €"},
            {"corpus": "cv", "split": "dev", "raw": "… !"},
            {"corpus": "cv", "split": "train", "raw": "Привет"},
        ]
        results, report = normalise_batch_fr(records)
        self.assertEqual(len(results), 5)
        self.assertEqual(report["total"], 5)
        self.assertEqual(report["accepted"], 1)
        self.assertEqual(report["rejected"], 4)
        self.assertEqual(report["rejected_without_reason"], 0)
        self.assertEqual(report["by_reason"]["digits"], 1)
        self.assertEqual(report["by_reason"]["spoken_symbol"], 1)
        self.assertEqual(report["by_reason"]["empty"], 1)
        self.assertEqual(report["by_reason"]["unknown_letter"], 1)
        self.assertEqual(report["by_corpus"]["mls"]["accepted"], 1)
        self.assertEqual(report["by_corpus"]["mls"]["rejected"], 2)
        self.assertEqual(report["by_split"]["dev"]["rejected"], 2)

    def test_python_js_exact_parity(self):
        extra = [
            "J’m’en vais",
            "Qu’aujourd’hui d’une presqu’île",
            "— 'Bonjour' — dit-il -- vite !",
            " ' ’ ",
            "Привет",
            "De\u0301ja\u0300 franc\u0327ais a\u0300 Noe\u0308l",
        ]
        inputs = [c["raw"] for c in load_cases()] + extra
        script = (
            "import { normaliseFr } from './js/text_fr.mjs';"
            "const inputs = JSON.parse(process.argv[1]);"
            "console.log(JSON.stringify(inputs.map(s => normaliseFr(s))));"
        )
        root = pathlib.Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script, json.dumps(inputs, ensure_ascii=False)],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        js_rows = json.loads(proc.stdout)
        self.assertEqual(len(js_rows), len(inputs))
        for raw, js_r in zip(inputs, js_rows):
            py_r = normalise_fr(raw)
            with self.subTest(raw=raw):
                self.assertEqual(py_r.status, js_r["status"])
                self.assertEqual(py_r.orth, js_r["orth"])
                self.assertEqual(py_r.acoustic, js_r["acoustic"])
                self.assertEqual(py_r.lexical, js_r["lexical"])
                self.assertEqual(py_r.reason, js_r["reason"])
                self.assertEqual(py_r.normalizer, js_r["normalizer"])


if __name__ == "__main__":
    unittest.main()
