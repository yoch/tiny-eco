import unittest
from tiny_eco.ipa_fr import IPA_SYMBOLS, IPA_VOCAB_SIZE, text_to_ipa_ids, word_to_ipa


class TestFrenchIPA(unittest.TestCase):
    def test_vocab_and_homophones_match_phonemically(self):
        self.assertEqual(IPA_SYMBOLS[0], "<BLK>")
        self.assertEqual(IPA_VOCAB_SIZE, len(IPA_SYMBOLS))
        self.assertEqual(word_to_ipa("a"), word_to_ipa("à"))
        self.assertEqual(word_to_ipa("son"), word_to_ipa("sont"))
        self.assertEqual(word_to_ipa("parlé"), word_to_ipa("parler"))
        self.assertEqual(word_to_ipa("parlé"), word_to_ipa("parlée"))
        self.assertEqual(word_to_ipa("parle"), word_to_ipa("parlent"))
        self.assertNotEqual(word_to_ipa("le"), word_to_ipa("les"))
        self.assertNotEqual(word_to_ipa("bon"), word_to_ipa("bonne"))

    def test_text_to_ipa_ids_clitics_and_nonzero_ids(self):
        ids = text_to_ipa_ids("c' est l' archipel aujourd'hui")
        self.assertTrue(ids)
        self.assertTrue(all(1 <= i < IPA_VOCAB_SIZE for i in ids))


if __name__ == "__main__":
    unittest.main()
