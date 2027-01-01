"""LOT G.1, G.3 and G.4: clip identity, clustering, stratified bootstrap and deployed Bi-GRU vocabulary."""
import gzip
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_common import ClipIdentityError, StratifiedBootstrap, canonical_cluster_key, check_index, pair_by_clip, resolve_clips  # noqa: E402
from eval_s2_bootstrap import paired_bootstrap  # noqa: E402
from tiny_eco.homophone_fr import HomophoneVocab, check_same_tables  # noqa: E402

INDEX = [
    {"id": 7, "off": 0, "n": 10, "text": "l' été arrive"},
    {"id": 9, "off": 10, "n": 12, "text": "bonjour"},
    {"id": 7, "off": 22, "n": 15, "text": "l' été arrive"},
]


def row(i, **extra):
    return {"split": "fleursval-dev", "id": str(i), "ref_lexical": {7: "l'été arrive", 9: "bonjour"}[i], **extra}


class TestClipIdentity(unittest.TestCase):
    def offs(self, rows, **kw):
        return [it["off"] for it in resolve_clips(rows, INDEX, split="fleursval-dev", **kw)]

    def refuse(self, pattern, rows, **kw):
        with self.assertRaisesRegex(ClipIdentityError, pattern):
            self.offs(rows, **kw)

    def test_swapped_speakers_of_one_sentence(self):
        rows = [row(7, row_offset=22), row(7, row_offset=0)]
        self.assertEqual(self.offs(rows), [22, 0])
        self.assertEqual(self.offs(rows[::-1]), [0, 22])
        said = [row(7, systems={"s": {"final_text": t}}) for t in ("un", "deux")]
        comp = [row(7, row_offset=22, preds={"s": "un"}), row(7, row_offset=0, preds={"s": "deux"})]
        self.assertEqual(self.offs(said, companion=comp), [22, 0])
        self.refuse("prediction differs", said, companion=comp[::-1])

    def test_missing_contradictory_duplicated_offsets(self):
        self.assertEqual(self.offs([row(9)]), [10])
        self.refuse("row_offset is required", [row(7)])
        self.refuse("no common prediction", [row(7)], companion=[row(7, row_offset=0)])
        self.refuse("contradicts companion", [row(7, row_offset=0)], companion=[row(7, row_offset=22)])
        self.refuse("used twice", [row(7, row_offset=0), row(7, row_offset=0)])
        self.refuse("no clip starts", [row(7, row_offset=4)])
        self.refuse("belongs to id 9", [row(7, row_offset=10)])
        self.refuse("length 3 differs", [row(7, row_offset=0, n_frames=3)])
        self.refuse("reference differs", [row(7, row_offset=0, ref_acoustic="autre")])

    def test_index_bounds(self):
        with self.assertRaisesRegex(ClipIdentityError, "features have 30 rows"):
            check_index(INDEX, split="x", mel_rows=30)
        with self.assertRaisesRegex(ClipIdentityError, "overlaps"):
            check_index([{"id": 1, "off": 0, "n": 5}, {"id": 2, "off": 4, "n": 5}], split="x")

    def test_result_files_are_paired_by_recording_not_by_position(self):
        a = [row(7, row_offset=0, v=1), row(7, row_offset=22, v=2)]
        b = [row(7, row_offset=22, v=20), row(7, row_offset=0, v=10)]
        self.assertEqual([(x["v"], y["v"]) for x, y in pair_by_clip(a, b)], [(1, 10), (2, 20)])
        for bad in ([b[0], row(7)], [b[0], b[0]], b[:1]):
            with self.assertRaises(ClipIdentityError):
                pair_by_clip(a, bad)

    def test_every_evaluator_writes_row_offset_and_shares_the_cluster_rule(self):
        for name in ("eval_p2_homophone_stack.py", "eval_p3_mvq_gate.py", "eval_encoder_per_clip.py"):
            self.assertIn('"row_offset":', (ROOT / "scripts" / name).read_text(encoding="utf-8"), name)
        for name in ("eval_p2_baselines.mjs", "eval_p2_k4_head.mjs", "eval_s2_decoder_ablation.mjs", "eval_audit_lots_bc.mjs", "eval_audit_phase.mjs"):
            src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            self.assertEqual(len(re.findall(r"\bid: (?:it|c)\.id,(?!.*mismatch)", src)) - src.count("mismatches.push"), len(re.findall(r"\brow_offset: ", src)), name)
        owners = [p.name for p in (ROOT / "scripts").glob("*.py") if "def canonical_cluster_key" in p.read_text(encoding="utf-8")]
        self.assertEqual(owners, ["eval_common.py"])


class TestClustersAndBootstrap(unittest.TestCase):
    def test_cluster_keys_with_and_without_speaker_id(self):
        key = canonical_cluster_key
        clean, noisy = "vibravox_clean_dev_00-dev", "vibravox_noisy_dev_00-dev"
        self.assertEqual(key(clean, None, "Xg4_123"), key(noisy, "Xg4", "Xg4_9"))
        self.assertEqual(key(clean, "a", "a_1"), key(noisy, None, "a_2"))
        self.assertEqual(key("fleursval-dev", "spk1", "1524"), key("fleursval-dev", "spk2", "1524", 99))
        self.assertEqual(key("mlsdev-dev", "1591", "1591_1028_000000"), key("mlsdev-dev", None, "1591_1028_000007"))
        self.assertEqual(key("cv_fr_dev-dev", "s", "c1"), key("cv_fr_dev-dev", "s", "c2"))
        self.assertNotEqual(key("cv_fr_dev-dev", None, "c1", 0), key("cv_fr_dev-dev", None, "c1", 5))

    def records(self):
        rng = np.random.default_rng(0)
        out = [{"split": "mlsdev-dev", "id": f"{s}_1_{i}"} for s in (1, 2, 3) for i in range(4)]
        out += [{"split": "cv_fr_dev-dev", "id": f"c{i}", "speaker_id": f"s{i}"} for i in range(60)]
        out += [{"split": f"vibravox_{c}_dev_00-dev", "id": f"v{s}_{i}"} for c in ("clean", "noisy") for s in range(6) for i in range(3)]
        out.append({"split": "vibravox_noisy_dev_00-dev", "id": "only_1"})  # a speaker without clean clips
        return out, rng.integers(3, 12, size=len(out))

    def test_every_replicate_keeps_all_domains_and_shares_vibravox_speakers(self):
        recs, words = self.records()
        b = StratifiedBootstrap(recs, words, n_resamples=3000, seed=1)
        self.assertEqual(len(b.splits), 4)
        self.assertTrue((b.Wb > 0).all())
        self.assertEqual(sorted(s["clusters"] for s in b.strata), [3, 7, 60])
        mls = next(s for s in b.strata if s["domains"] == ["mlsdev-dev"])
        self.assertTrue(mls["few_clusters"])
        joint = next(s for s in b.strata if len(s["domains"]) == 2)
        self.assertTrue(all(d.startswith("vibravox") for d in joint["domains"]))
        per_stratum = b.draws @ (b.W > 0)  # each stratum always draws its own number of clusters
        self.assertTrue((per_stratum[:, b.splits.index("mlsdev-dev")] == 3).all())

    def test_compare_is_paired_exact_and_seeded(self):
        recs, words = self.records()
        errs = np.arange(len(recs)) % 3
        b = StratifiedBootstrap(recs, words, n_resamples=500, seed=1)
        same = b.compare(errs, errs)
        self.assertEqual(same["macro"]["ci95_pp"], [0.0, 0.0])
        worse = b.compare(errs, errs + 1)
        self.assertGreater(worse["macro"]["ci95_pp"][0], 0)
        by = [100 * sum(e for e, r in zip(errs, recs) if r["split"] == s) / sum(w for w, r in zip(words, recs) if r["split"] == s) for s in b.splits]
        self.assertAlmostEqual(worse["macro"]["wer_a_pct"], sum(by) / len(by), places=12)
        again = StratifiedBootstrap(recs, words, n_resamples=500, seed=1).compare(errs, errs + 1)
        self.assertEqual(worse, again)

    def test_paired_bootstrap_reports_all_levels(self):
        recs, words = self.records()
        for r, n in zip(recs, words):
            r["ref_lexical"] = " ".join(["mot"] * int(n))
            r["preds"] = {"a": r["ref_lexical"], "b": r["ref_lexical"] + " trop"}
        out = paired_bootstrap(recs, "a", "b", n_resamples=200)
        self.assertEqual((out["errors_a"], out["errors_b"]), (0, len(recs)))
        self.assertEqual(set(out["by_split"]), {r["split"] for r in recs})


class TestDeployedVocabulary(unittest.TestCase):
    def test_tables_must_match_the_binary_and_lexicon_must_be_lexical(self):
        words, sufs = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "est", "et"], ["", "s"]
        with tempfile.TemporaryDirectory() as tmp:
            lexical, acoustic = Path(tmp) / "l.gz", Path(tmp) / "a.gz"
            lexical.write_bytes(gzip.compress("c'est\t900\nses\t100\net\t50\nest\t60\n".encode()))
            acoustic.write_bytes(gzip.compress("c'\t900\nest\t100\n".encode()))
            v = HomophoneVocab.from_deployed(words, sufs, lexical)
            self.assertEqual(v.candidates_for("ses"), ["c'est", "ses"])
            self.assertEqual(v.candidates_for("et"), ["est", "et"])
            with self.assertRaisesRegex(ValueError, "acoustic"):
                HomophoneVocab.from_deployed(words, sufs, acoustic)
        check_same_tables(v, list(words), list(sufs))
        with self.assertRaisesRegex(ValueError, "word tables .*at 5"):
            check_same_tables(v, words[:5] + ["es"], sufs)
        with self.assertRaisesRegex(ValueError, "suffix tables"):
            check_same_tables(v, words, sufs + ["t"])

    def test_stack_evaluator_has_no_silent_vocabulary_fallback(self):
        src = (ROOT / "scripts" / "eval_p2_homophone_stack.py").read_text(encoding="utf-8")
        self.assertNotIn("from_words_tsv", src)
        self.assertIn("check_same_tables(vocab, bin_words, bin_suffixes)", src)
        self.assertIn("add_mutually_exclusive_group(required=True)", src)


if __name__ == "__main__":
    unittest.main()
