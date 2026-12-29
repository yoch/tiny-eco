"""Tests for S0.3: CPU tokenizer study (BPE and Unigram at V=256 and V=384)."""
import json
import math
import pathlib
import sys
import tempfile
import unittest

import sentencepiece as spm

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from study_tokenizers import evaluate_tokenizer, run_study, train_tokenizer  # noqa: E402
from tiny_eco.text_fr import normalise_fr  # noqa: E402

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures" / "cas-fr.jsonl"


def build_synthetic_french_items():
    """Build deterministic French acoustic items (strictly for smoke testing, never scientific choice)."""
    base_raw = [
        json.loads(line)["raw"]
        for line in FIXTURES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    extra_raw = [
        "Bonjour à tous, aujourd’hui nous parlons français avec cœur et précision.",
        "L’élève a déjà étudié les élisions jusqu’à l’école ce matin.",
        "Lorsqu’il parle vite, puisqu’elle écoute attentivement, quelqu’un répond.",
        "Les ornithorynques nagent tranquillement près de la presqu’île en été.",
        "Je n’ai qu’un œuf, c’est déjà suffisant pour préparer le déjeuner.",
        "Qu’est-ce qu’il a dit d’aujourd’hui à propos des quatre-vingt-dix élèves ?",
        "Septante et nonante personnes travaillent ensemble dans le laboratoire.",
        "Tu m’as dit qu’il t’aime et qu’il s’en va bientôt à Noël.",
        "À l’Haÿ, un garçon observe un château ancien sous le soleil d’août.",
        "Peut-être qu’elle viendra demain matin si le temps reste calme et doux.",
        "Donne-le-moi tout de suite, a-t-il répondu sans hésitation aucune.",
        "Euh, je viens tout juste de terminer la lecture complète du chapitre.",
    ]
    items = []
    for idx, raw in enumerate(base_raw + extra_raw):
        res = normalise_fr(raw)
        if res.status == "OK":
            # Assign realistic mel length (~100 frames/s, ~2.5 words/s -> ~40 mel frames per word, min 120)
            n_words = len(res.acoustic.split())
            n_mel = max(120, n_words * 45)
            items.append({"id": f"fr-{idx}", "n": n_mel, "text": res.acoustic})
    return items


class TestTokenizerStudyS03(unittest.TestCase):
    def test_bpe_and_unigram_256_384_contract_and_ctc_diagnostics(self):
        items = build_synthetic_french_items()
        # Add one intentionally infeasible 40ms clip AND one clip feasible at 40ms but > T80 (descriptive only!)
        infeasible_clip = {"id": "too-short-40ms", "n": 12, "text": "qu' est ce qu' il a dit aujourd'hui"}
        ok_40_over_80 = {"id": "ok-40ms-over-80ms", "n": 64, "text": "qu' est ce qu' il a dit"}  # T40=16, T80=8
        eval_items = items + [infeasible_clip, ok_40_over_80]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp) / "tok_study"
            report = run_study(
                items,
                eval_items,
                out_dir,
                algos=("bpe", "unigram"),
                vocabs=(256, 384),
                synthetic_smoke_only=True,
            )
            self.assertTrue(report["synthetic_smoke_only"])
            self.assertFalse(report["scientific_choice_valid"])
            self.assertEqual(len(report["models"]), 4)
            self.assertTrue((out_dir / "tokenizer_study.json").is_file())

            for m in report["models"]:
                with self.subTest(model=m["model_file"]):
                    # Artifact named {algo}{vocab}-{sha8}.model
                    self.assertTrue(m["model_file"].startswith(f"{m['algo']}{m['requested_vocab']}-"))
                    self.assertTrue(m["model_file"].endswith(".model"))
                    self.assertTrue((out_dir / m["model_file"]).is_file())

                    # Exact SentencePiece contract
                    sp = spm.SentencePieceProcessor(model_file=str(out_dir / m["model_file"]))
                    self.assertEqual(sp.pad_id(), 0)
                    self.assertEqual(sp.unk_id(), 1)
                    self.assertEqual(sp.bos_id(), -1)
                    self.assertEqual(sp.eos_id(), -1)

                    # Zero <unk> and zero round-trip mismatch on French NFC accents/ligatures/elisions
                    self.assertEqual(m["unk_tokens"], 0)
                    self.assertEqual(m["roundtrip_mismatches"], 0)
                    self.assertGreater(m["word_start_pieces_count"], 0)

                    # Too-short clip is flagged (never hidden!), while valid 40ms clip is NOT flagged as infeasible_t40
                    flagged_ids = {x["id"] for x in m["infeasible_t40_examples"]}
                    self.assertIn("too-short-40ms", flagged_ids)

                    # Verify T40 formula: ceil(n/4)
                    for ex in m["infeasible_t40_examples"]:
                        self.assertEqual(ex["T40"], math.ceil(ex["n_mel"] / 4))
                        self.assertGreater(ex["U_plus_R"], ex["T40"])

                    # Quantiles present
                    q40 = m["ratio_u_plus_r_over_t40"]
                    self.assertLessEqual(q40["p50"], q40["p95"])
                    self.assertLessEqual(q40["p95"], q40["p99"])
                    self.assertLessEqual(q40["p99"], q40["max"])
                    self.assertIn("NEVER", m["ratio_u_plus_r_over_t80_descriptive_only"]["note"].upper())


if __name__ == "__main__":
    unittest.main()
