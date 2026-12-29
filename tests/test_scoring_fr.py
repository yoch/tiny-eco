import unittest

from tiny_eco.scoring_fr import (
    edit_counts,
    score_corpus,
    score_multi_ref,
    score_orth_vs_lexical,
    score_per,
)


class TestEditCounts(unittest.TestCase):
    def test_exact_match(self):
        c = edit_counts(["l'homme", "a", "un", "cœur"], ["l'homme", "a", "un", "cœur"])
        self.assertEqual((c.substitutions, c.deletions, c.insertions, c.hits, c.ref_len), (0, 0, 0, 4, 4))

    def test_substitution_deletion_insertion_manual(self):
        # ref: a b c d (4)
        # hyp: a x c d e (5) -> 1 sub (b->x), 0 del, 1 ins (e)
        c1 = edit_counts(["a", "b", "c", "d"], ["a", "x", "c", "d", "e"])
        self.assertEqual((c1.substitutions, c1.deletions, c1.insertions, c1.hits, c1.ref_len), (1, 0, 1, 3, 4))
        self.assertEqual(c1.errors, 2)

        # ref: a b c (3), hyp: a c (2) -> 1 del (b)
        c2 = edit_counts(["a", "b", "c"], ["a", "c"])
        self.assertEqual((c2.substitutions, c2.deletions, c2.insertions, c2.hits, c2.ref_len), (0, 1, 0, 2, 3))

        # empty ref (silence), 2 hallucinated words -> 2 insertions
        c3 = edit_counts([], ["euh", "bonjour"])
        self.assertEqual((c3.substitutions, c3.deletions, c3.insertions, c3.hits, c3.ref_len), (0, 0, 2, 0, 0))


class TestFrenchScoring(unittest.TestCase):
    def test_micro_macro_wer_cer_and_silence(self):
        records = [
            # Corpus A: 4 ref words, 1 error -> 25% WER
            {"corpus": "mls", "ref": "je vois un chat", "hyp": "je vois un chien", "tags": ["homophones"]},
            # Corpus B: 2 ref words, 0 errors -> 0% WER
            {"corpus": "cv", "ref": "e\u0301te\u0301 chaud", "hyp": "été chaud", "tags": ["accent"]},
            # Silence segment: 36 seconds (0.01 h), 2 insertions -> 200 false detections / hour
            {"corpus": "silence", "ref": "", "hyp": "euh oui", "duration_s": 36.0, "tags": ["bruit"]},
            {"corpus": "silence", "ref": "", "hyp": "", "duration_s": 36.0, "tags": ["bruit"]},
        ]
        res = score_corpus(records, cer_include_spaces=True)
        # Non-empty refs have 4 + 2 = 6 words. Total errors = 1 (sub in mls) + 2 (ins in silence) = 3.
        # Micro WER = (S + D + I) / total_ref_words = 3 / 6 = 0.5
        self.assertEqual(res["wer"]["substitutions"], 1)
        self.assertEqual(res["wer"]["deletions"], 0)
        self.assertEqual(res["wer"]["insertions"], 2)
        self.assertEqual(res["wer"]["ref_words"], 6)
        self.assertAlmostEqual(res["wer"]["micro"], 0.5)

        # Per corpus: mls = 1/4 = 0.25, cv = 0/2 = 0.0 -> unweighted macro across corpora with ref_words > 0 = 0.125
        self.assertAlmostEqual(res["by_corpus"]["mls"]["wer"], 0.25)
        self.assertAlmostEqual(res["by_corpus"]["cv"]["wer"], 0.0)
        self.assertAlmostEqual(res["wer"]["macro_by_corpus"], 0.125)

        # CER on NFC with spaces declared
        self.assertTrue(res["cer"]["include_spaces"])
        # NFD "e\u0301te\u0301 chaud" == NFC "été chaud" -> 0 char errors in cv
        self.assertEqual(res["by_corpus"]["cv"]["cer"], 0.0)

        # Silence false detections
        self.assertEqual(res["silence"]["segments"], 2)
        self.assertEqual(res["silence"]["insertions"], 2)
        self.assertAlmostEqual(res["silence"]["hours"], 0.02)
        self.assertAlmostEqual(res["silence"]["false_detections_per_hour"], 100.0)

        # Subscores with sample & word counts
        self.assertEqual(res["by_tag"]["homophones"]["segments"], 1)
        self.assertEqual(res["by_tag"]["homophones"]["ref_words"], 4)
        self.assertAlmostEqual(res["by_tag"]["homophones"]["wer"], 0.25)

    def test_orth_vs_lexical_and_hyphen_cost(self):
        items = [
            {
                "orth": "peut-être qu'est-ce qu'il dit",
                "lexical": "peut être qu'est ce qu'il dit",
                "hyp": "peut être qu'est ce qu'il dit",
            }
        ]
        res = score_orth_vs_lexical(items)
        # Lexical WER is 0 (exact match)
        self.assertEqual(res["lexical_wer"], 0.0)
        # Orthographic WER compares hyp ("peut être qu'est ce qu'il dit", 6 words)
        # against orth ("peut-être qu'est-ce qu'il dit", 4 words) WITHOUT injecting hyphens into hyp!
        # Ref: [peut-être, qu'est-ce, qu'il, dit] -> peut-être->peut(sub)+être(ins), qu'est-ce->qu'est(sub)+ce(ins) = 4 errors / 4 = 1.0
        self.assertAlmostEqual(res["orth_wer"], 1.0)
        self.assertAlmostEqual(res["hyphen_cost_wer"], 1.0)

    def test_multi_reference_diagnostic(self):
        items = [
            {"refs": ["il chante", "ils chantent"], "hyp": "ils chantent", "ambiguous": True},
            {"refs": ["un verre", "un vert", "un ver"], "hyp": "un vers", "ambiguous": True},
        ]
        res = score_multi_ref(items)
        self.assertEqual(res["ambiguous_segments"], 2)
        # First segment: 0 errors / 2 words; second segment: 1 sub / 2 words -> 1 / 4 = 0.25
        self.assertAlmostEqual(res["wer"], 0.25)

    def test_per_reports_unavailability_honestly(self):
        res = score_per([("bonjour", "bonjour")], backend="nonexistent-phonemizer-binary")
        self.assertIsNone(res["per"])
        self.assertTrue(res["unavailable_reason"])


if __name__ == "__main__":
    unittest.main()
