import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


class TestAuditEvalAndWorker(unittest.TestCase):
    def test_eval_p2_preserves_rank2_score_and_joint_oof_present(self):
        src = (ROOT / "scripts" / "eval_p2_homophone_stack.py").read_text(encoding="utf-8")
        # Must track collisions explicitly and run joint outer-fold OOF optimization
        self.assertIn("fin_collides_rank2plus", src)
        self.assertIn("joint_full_stack", src)
        self.assertIn("collision_audit", src)
        # Must iterate raw_cands before checking fin_matched_rank (never insert fin_txt with top_beam_score first)
        idx_raw = src.index("for rank, c in enumerate(raw_cands):")
        idx_not_in = src.index('collision_stats["fin_not_in_beam"] += 1')
        self.assertLess(idx_raw, idx_not_in)

    def test_worker_js_handles_pure_ctc_without_card_head_crash(self):
        wsrc = (ROOT / "web" / "public" / "worker.js").read_text(encoding="utf-8")
        self.assertIn("const hasHead = Boolean(card.head && card.head.file);", wsrc)
        self.assertIn("if (hasHead) entries.push([\"head\", card.head.file, card.head.bytes]);", wsrc)
        self.assertIn("useHead: hasHead", wsrc)
        self.assertIn("refusing silent fallback to greedy", wsrc)
        self.assertIn("openCardBigru(card.homophone_bigru, fetched.bigru, lexGz", wsrc)

    def test_fetch_assets_copies_wasm_beam_and_bigru(self):
        fsrc = (ROOT / "web" / "fetch_assets.sh").read_text(encoding="utf-8")
        for req in ("beam_decoder.mjs", "beam_decoder.wasm", "homophone_bigru.mjs", "homophone_bigru.wasm", "c.homophone_bigru?.file", "c.homophone_bigru?.lexicon?.file", "c.files?.int8"):
            self.assertIn(req, fsrc)

    def test_export_bigru_card_needs_a_lexical_list(self):
        import gzip
        import hashlib
        import tempfile

        sys.path.insert(0, str(ROOT / "train"))
        from export import BIGRU_WEIGHTS, bigru_card

        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src", Path(tmp) / "out"
            src.mkdir(), out.mkdir()
            (src / "w.bin").write_bytes(b"weights")
            (src / "lexical.gz").write_bytes(gzip.compress("c'est\t9\nest\t8\n".encode()))
            (src / "acoustic.gz").write_bytes(gzip.compress("c'\t9\nest\t8\naujourd'hui\t3\n".encode()))
            (src / "no_elision.gz").write_bytes(gzip.compress("est\t8\n".encode()))
            card = bigru_card(out, src / "w.bin", src / "lexical.gz")
            self.assertEqual(card["lexicon"]["words"], 2)
            self.assertEqual({k: card[k] for k in BIGRU_WEIGHTS}, BIGRU_WEIGHTS)
            for entry in (card, card["lexicon"]):
                data = (out / entry["file"]).read_bytes()
                self.assertEqual((len(data), hashlib.sha256(data).hexdigest()), (entry["bytes"], entry["sha256"]))
            for bad in ("acoustic.gz", "no_elision.gz"):
                with self.assertRaises(SystemExit):
                    bigru_card(out, src / "w.bin", src / bad)


if __name__ == "__main__":
    unittest.main()
