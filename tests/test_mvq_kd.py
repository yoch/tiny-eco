import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tiny_eco.mvq_kd import (
    BYTES_PER_HOUR_2LAYERS,
    KD_DIMS,
    MVQ_STAGES,
    MVQDecoder,
    encode_u8_to_mvq,
    fit_rvq_codebooks,
)


class TestMVQKD(unittest.TestCase):
    def test_bytes_per_hour_under_phase3_gate(self):
        self.assertLessEqual(BYTES_PER_HOUR_2LAYERS / 1e6, 1.6)
        self.assertAlmostEqual(BYTES_PER_HOUR_2LAYERS / 1e6, 1.44, places=2)

    def test_rvq_fit_encode_decode_roundtrip(self):
        rng = np.random.default_rng(7)
        # Create structured low-rank speech-like 256-D targets with decaying PCA variance
        scales = np.exp(-np.linspace(0.0, 2.5, KD_DIMS)).astype(np.float32)
        kd_w = scales / np.sqrt(np.mean(scales**2))
        latents = rng.standard_normal((2048, 24)).astype(np.float32)
        proj = rng.standard_normal((24, KD_DIMS)).astype(np.float32) * 0.2
        raw_z = np.clip(latents @ proj, -3.5, 3.5)
        u8 = np.clip(np.round(32.0 * raw_z) + 128.0, 0, 255).astype(np.uint8)
        weighted = ((u8.astype(np.float32) - 128.0) / 32.0) * kd_w[None, :]

        cb, st = fit_rvq_codebooks(weighted, stages=MVQ_STAGES, iters=10, seed=42, device="cpu")
        self.assertEqual(cb.shape, (MVQ_STAGES, 256, KD_DIMS))
        self.assertGreater(st["progression"][-1]["wCos"], 0.85)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            u8_p = tdp / "s.t8.u8"
            mvq_p = tdp / "s.t8.mvq"
            cb_p = tdp / "mvq_codebooks.npz"
            u8.tofile(u8_p)
            np.savez(cb_p, stages=np.int32(MVQ_STAGES), k=np.int32(256), codebook8=cb.astype(np.float16), codebook16=cb.astype(np.float16))
            rep = encode_u8_to_mvq(u8_p, mvq_p, cb, kd_w, device="cpu")
            self.assertEqual(rep["compression_ratio"], 16.0)
            self.assertGreater(rep["weighted_cos"], 0.85)

            codes = np.memmap(mvq_p, dtype=np.uint8, mode="r").reshape(-1, MVQ_STAGES)
            dec = MVQDecoder(cb_p, layers=(8, 16))
            batch_codes = torch.from_numpy(np.concatenate([codes[:16], codes[:16]], axis=-1)).unsqueeze(0)  # (1, 16, 32)
            recon = dec.decode_all(batch_codes)
            self.assertEqual(tuple(recon.shape), (1, 16, 512))
            cos = torch.nn.functional.cosine_similarity(recon[0, :, :256], torch.from_numpy(weighted[:16]), dim=-1).mean()
            self.assertGreater(float(cos), 0.85)


if __name__ == "__main__":
    unittest.main()
