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
        self.assertIn("HomophoneBiGRU", wsrc)

    def test_fetch_assets_copies_wasm_beam_and_bigru(self):
        fsrc = (ROOT / "web" / "fetch_assets.sh").read_text(encoding="utf-8")
        for req in ("beam_decoder.mjs", "beam_decoder.wasm", "homophone_bigru.mjs", "c.homophone_bigru?.file", "c.files?.int8"):
            self.assertIn(req, fsrc)


if __name__ == "__main__":
    unittest.main()
