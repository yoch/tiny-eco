import unittest
import torch

from tiny_eco.model import N_MELS
from tiny_eco.model_v2 import build_v2_encoder


class TestModelV2(unittest.TestCase):
    def test_u5_and_cisaille_shapes_taps_and_padding_invariance(self):
        for arch in ("u5", "cisaille"):
            m = build_v2_encoder(arch, vocab=256, dropout=0.0, ipa_vocab=48)
            params = sum(p.numel() for p in m.parameters())
            # Both iso-parameter v2 architectures stay <= 14.0M params (INT8 <= 14.6 MB)
            self.assertGreater(params, 12_000_000, arch)
            self.assertLess(params, 14_000_000, arch)

            m.eval()
            mel = torch.randn(2, 600, N_MELS)
            lens = torch.tensor([600, 311])
            with torch.no_grad():
                y_batch = m(mel, lens)
                y_alone = m(mel[1:2, :311], lens[1:2])
            self.assertEqual(tuple(y_batch.shape), (2, 150, 256))
            out_short = int(m.output_lengths(lens[1:2]).item())
            max_pad_diff = float((y_batch[1, :out_short] - y_alone[0, :out_short]).abs().max())
            self.assertLess(max_pad_diff, 1e-4, f"{arch} padding leakage: {max_pad_diff}")

            m.train()
            logits, inter, tapped, ipa_logits = m(mel, lens, taps=[0, 1])
            self.assertEqual(tuple(logits.shape), (2, 150, 256))
            self.assertEqual(len(inter), 1)
            self.assertEqual(len(tapped), 2)
            # Both KD taps align strictly on the 80 ms grid (T0 // 2 = 75 frames);
            # training-only IPA aux CTC head sits on 40 ms grid (T0 = 150 frames -> >99.9% clip fit; 0 B at export).
            self.assertEqual(tapped[0].shape[1], 75)
            self.assertEqual(tapped[1].shape[1], 75)
            self.assertEqual(tuple(ipa_logits.shape), (2, 150, 48))


if __name__ == "__main__":
    unittest.main()
