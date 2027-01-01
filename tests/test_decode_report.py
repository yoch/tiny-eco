"""eval_decode_report.py on invented candidates: the candidate set is the product's, and tuning never sees a clip's own cluster."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_decode_report as rep  # noqa: E402


def cand(text, score, errors, final=0, gen=0.0, fixed=None):
    return {"t": text, "s": score, "p": [score, 0.0, 3, 2, 0], "f": final, "e": [errors, 0, 0], "c": errors, "lex": {"L": [0.0, gen, [fixed or 0]]}}


class DecodeReport(unittest.TestCase):
    def test_cut_list_keeps_the_final_reading_with_the_top_score(self):
        rows = [{"ref_lexical": "a b", "cands": [cand("x", -1.0, 2), cand("y", -2.0, 1), cand("a b", -3.0, 0, final=1)]}]
        full, cut = rep.Table(rows, "L", 3, [2.5]), rep.Table(rows, "L", 2, [2.5])
        self.assertEqual(full.beam[0].tolist(), [-1.0, -2.0, -3.0])
        self.assertEqual(cut.beam[0].tolist(), [-1.0, -2.0, -1.0])  # outside the list: scored as the best beam, as in JavaScript
        self.assertEqual(cut.pick([0, 0, 0.3, 0, 0, 0]).tolist(), [2])
        self.assertEqual(full.pick([0, 0, 0.3, 0, 0, 0]).tolist(), [0])

    def test_homophone_pass_replaces_text_and_errors(self):
        rows = [{"ref_lexical": "a b", "cands": [cand("a d", -1.0, 1, final=1, fixed=["a b", 0, 0, 0, 0])]}]
        t = rep.Table(rows, "L", 8, [2.5])
        self.assertEqual((int(t.edits[0, 0]), int(t.fix_edits[0, 0, 0]), t.text(0, 0, 0), t.text(0, 0, None)), (1, 0, "a b", "a d"))

    def test_tuning_finds_the_useful_weight_only_on_the_given_clips(self):
        # The sentence score points to the right text in the first half and to the wrong one in the second half.
        rows = [{"ref_lexical": "a b", "cands": [cand("x", -1.0, 1, final=1, gen=0.0 if i < 20 else 1.0), cand("a b", -1.2, 0, gen=1.0 if i < 20 else 0.0)]} for i in range(40)]
        t = rep.Table(rows, "L", 8, [2.5])
        words, dom = np.full(40, 2), np.zeros(40, int)
        w, _, best = rep.tune(t, np.arange(20), words, dom, [0, 1, 2])
        self.assertEqual(best, 0.0)
        self.assertEqual(t.edits[t.idx, t.pick(w)][:20].sum(), 0)
        self.assertEqual(t.edits[t.idx, t.pick(w)][20:].sum(), 20)


if __name__ == "__main__":
    unittest.main()
