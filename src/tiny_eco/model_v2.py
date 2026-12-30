"""Phase 4 asymmetric tiny-eco-fr v2 encoders: `U5` (default) and `Cisaille` (challenger).

Shared SOTA-for-tiny CPU/WASM architectural upgrades (council-locked in docs/ACTION_PLAN_V2.md):
  1. `RMSNorm` replacing `LayerNorm` (fewer reductions, faster ONNX Runtime Web WASM & MPS).
  2. `ConvModuleV2` using `nn.Linear` for `pw1`/`pw2` (eliminates 2 layout transposes per block).
  3. Shared `RoPE` tables computed ONCE per temporal resolution (40 ms, 80 ms, 160 ms).
  4. Banded local attention (`window=16`, +-640 ms) on `40 ms` outer stages (O(T*W) on 30 s clips),
     full global attention on `80 ms` and `160 ms` deep stages.
  5. Optional training-only auxiliary IPA/phoneme CTC head (`ipa_vocab > 0`), stripped at ONNX export (0 B).

Architectures:
  - `u5`       : 160 (2b, 40ms) -> 224 (3b, 80ms, tap0) -> 320 (4b, 160ms) -> 224 (3b, 80ms, tap1) -> 160 (2b, 40ms)
                 14 blocks total, ~13.3M params, 0.75-0.85x MACs of uniform, INT8 <= 14 MB.
  - `cisaille` : 160 (3b, 40ms) -> 256 (10b, 80ms, tap0@4, tap1@9) -> 160 (3b, 40ms)
                 16 blocks total, ~14.2M params (ff_mult=3.0 on 256-D middle, exact rank 256 for Granite KD).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tiny_eco.model import N_MELS, Subsample, pair_mean, rotary_tables, rotate, subsampled_length


class RMSNorm(nn.Module):
    """ONNX-friendly RMSNorm (standard Mul/Mean/Add/Sqrt/Div ops, zero custom kernels)."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def build_attention_mask(
    valid: torch.Tensor | None,
    t: int,
    *,
    window: int | None = None,
    chunk: int | None = None,
    device: torch.device,
) -> torch.Tensor | None:
    """Boolean mask (True = attend) combining optional banded local window, streaming chunk, and padding."""
    mask = None
    if window is not None:
        idx = torch.arange(t, device=device)
        mask = ((idx[:, None] - idx[None, :]).abs() <= window)[None, None]
    if chunk:
        idx = torch.arange(t, device=device)
        end = (torch.div(idx, chunk, rounding_mode="floor") + 1) * chunk
        cm = (idx[None, :] < end[:, None])[None, None]
        mask = cm if mask is None else (mask & cm)
    if valid is not None:
        pad = valid[:, None, None, :]
        mask = pad if mask is None else (mask & pad)
    return mask


class AttentionV2(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        assert d % heads == 0, f"d={d} must be divisible by heads={heads}"
        self.h = heads
        self.dh = d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        b, t, d = x.shape
        cos, sin = rope
        qkv = self.qkv(x).view(b, t, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = rotate(qkv[0], cos, sin), rotate(qkv[1], cos, sin), qkv[2]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(b, t, d))


class ConvModuleV2(nn.Module):
    """Depthwise Conformer conv with Linear pw1/pw2 (eliminates outer transposes for WASM/CPU speed)."""

    def __init__(self, d: int, k: int = 9, causal: bool = False):
        super().__init__()
        self.left = k - 1 if causal else 0
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, padding=0 if causal else k // 2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.pw2 = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        # x: (B, T, D)
        x = F.glu(self.pw1(x), dim=-1)
        if valid is not None:
            x = x * valid[:, :, None]
        xt = x.transpose(1, 2)
        if self.left:
            xt = F.pad(xt, (self.left, 0))
        xt = F.silu(self.bn(self.dw(xt)))
        return self.pw2(xt.transpose(1, 2))


class FeedForwardV2(nn.Module):
    def __init__(self, d: int, dropout: float, mult: float = 4.0):
        super().__init__()
        hidden = int(round(mult * d))
        self.a = nn.Linear(d, hidden)
        self.b = nn.Linear(hidden, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.drop(F.silu(self.a(x))))


class BlockV2(nn.Module):
    def __init__(self, d: int, heads: int, k: int, dropout: float, causal: bool = False, ff_mult: float = 4.0):
        super().__init__()
        self.n1, self.n2, self.n3, self.n4, self.n5 = (RMSNorm(d) for _ in range(5))
        self.ff1 = FeedForwardV2(d, dropout, ff_mult)
        self.att = AttentionV2(d, heads, dropout)
        self.conv = ConvModuleV2(d, k, causal)
        self.ff2 = FeedForwardV2(d, dropout, ff_mult)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, valid: torch.Tensor | None, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + 0.5 * self.drop(self.ff1(self.n1(x)))
        x = x + self.drop(self.att(self.n2(x), mask, rope))
        x = x + self.drop(self.conv(self.n3(x), valid))
        x = x + 0.5 * self.drop(self.ff2(self.n4(x)))
        return self.n5(x)


def _scale_branches(blocks: nn.ModuleList, scale: float) -> None:
    if scale == 1.0:
        return
    with torch.no_grad():
        for block in blocks:
            for last in (block.ff1.b, block.att.o, block.conv.pw2, block.ff2.b):
                last.weight.mul_(scale)
                last.bias.zero_()


class TinyEcoU5(nn.Module):
    """5-stage asymmetric U-Net Conformer: 160(2b,40ms) -> 224(3b,80ms) -> 320(4b,160ms) -> 224(3b,80ms) -> 160(2b,40ms).

    Exact 80 ms KD taps at end of stage 1 (d=224) and end of stage 3 (d=224).
    """

    arch_name = "u5"

    def __init__(
        self,
        vocab: int = 256,
        *,
        dims: tuple[int, int, int] = (160, 224, 320),
        depths: tuple[int, int, int, int, int] = (2, 3, 4, 3, 2),
        heads: tuple[int, int, int] = (4, 4, 8),
        ff_mults: tuple[float, float, float] = (2.5, 2.25, 2.0),
        factor: int = 4,
        k: int = 9,
        local_window_40ms: int = 16,
        dropout: float = 0.1,
        branch_scale: float = 0.1,
        causal: bool = False,
        ipa_vocab: int = 0,
    ):
        super().__init__()
        d0, d1, d2 = dims
        self.d = d0
        self.dims = dims
        self.tap_dims = (d1, d1)
        self.local_window_40ms = local_window_40ms
        self.sub = Subsample(d0, factor)
        self.drop = nn.Dropout(dropout)

        self.s0 = nn.ModuleList(BlockV2(d0, heads[0], k, dropout, causal, ff_mults[0]) for _ in range(depths[0]))
        self.down01 = nn.Linear(d0, d1)
        self.s1 = nn.ModuleList(BlockV2(d1, heads[1], k, dropout, causal, ff_mults[1]) for _ in range(depths[1]))
        self.down12 = nn.Linear(d1, d2)
        self.s2 = nn.ModuleList(BlockV2(d2, heads[2], k, dropout, causal, ff_mults[2]) for _ in range(depths[2]))
        self.up21 = nn.Linear(d2, d1)
        self.s3 = nn.ModuleList(BlockV2(d1, heads[1], k, dropout, causal, ff_mults[1]) for _ in range(depths[3]))
        self.up10 = nn.Linear(d1, d0)
        self.s4 = nn.ModuleList(BlockV2(d0, heads[0], k, dropout, causal, ff_mults[0]) for _ in range(depths[4]))

        for st in (self.s0, self.s1, self.s2, self.s3, self.s4):
            _scale_branches(st, branch_scale)

        self.head = nn.Linear(d0, vocab)
        # Optional training-only auxiliary French IPA CTC head at 40 ms (d0, 25 frames/s -> >99.9% clip fit; 0 B at export)
        self.ipa_head = nn.Linear(d0, ipa_vocab) if ipa_vocab > 0 else None

    def output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return subsampled_length(lengths, self.sub.stages)

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor | None = None, chunk: int | None = None, taps=None):
        x0 = self.drop(self.sub(mel, lengths))  # (B, T0, d0) @ 40 ms
        t0 = x0.shape[1]
        v0 = None if lengths is None else (torch.arange(t0, device=x0.device)[None, :] < self.output_lengths(lengths)[:, None])
        m0 = build_attention_mask(v0, t0, window=self.local_window_40ms, chunk=chunk, device=x0.device)
        r0 = rotary_tables(t0, self.s0[0].att.dh, x0.device, x0.dtype)
        for blk in self.s0:
            x0 = blk(x0, m0, v0, r0)
        skip0 = x0

        # Stage 1 @ 80 ms
        x1 = self.down01(pair_mean(x0, v0))
        t1 = x1.shape[1]
        v1 = None if v0 is None else v0[:, ::2]
        m1 = build_attention_mask(v1, t1, window=None, chunk=max(1, chunk // 2) if chunk else None, device=x1.device)
        r1 = rotary_tables(t1, self.s1[0].att.dh, x1.device, x1.dtype)
        for blk in self.s1:
            x1 = blk(x1, m1, v1, r1)
        tap0 = x1
        skip1 = x1

        # Stage 2 @ 160 ms
        x2 = self.down12(pair_mean(x1, v1))
        t2 = x2.shape[1]
        v2 = None if v1 is None else v1[:, ::2]
        m2 = build_attention_mask(v2, t2, window=None, chunk=max(1, chunk // 4) if chunk else None, device=x2.device)
        r2 = rotary_tables(t2, self.s2[0].att.dh, x2.device, x2.dtype)
        for blk in self.s2:
            x2 = blk(x2, m2, v2, r2)

        # Stage 3 @ 80 ms (upsample + skip1)
        x1 = self.up21(x2.repeat_interleave(2, dim=1)[:, :t1]) + skip1
        for blk in self.s3:
            x1 = blk(x1, m1, v1, r1)
        tap1 = x1

        # Stage 4 @ 40 ms (upsample + skip0)
        x0 = self.up10(x1.repeat_interleave(2, dim=1)[:, :t0]) + skip0
        inter = [self.head(x0)] if self.training else []
        ipa_logits = self.ipa_head(x0) if (self.training and self.ipa_head is not None) else None
        for blk in self.s4:
            x0 = blk(x0, m0, v0, r0)

        logits = self.head(x0)
        if self.training:
            tapped = [tap0, tap1] if taps else None
            if taps and ipa_logits is not None:
                return logits, inter, tapped, ipa_logits
            if taps:
                return logits, inter, tapped
            if ipa_logits is not None:
                return logits, inter, ipa_logits
            return logits, inter
        return logits

    def forward_export(self, mel_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ONNX-safe single-utterance export path returning (logits, final_rows); strips training-only ipa_head."""
        x0 = self.sub(mel_norm)
        t0 = x0.shape[1]
        m0 = build_attention_mask(None, t0, window=self.local_window_40ms, device=x0.device)
        r0 = rotary_tables(t0, self.s0[0].att.dh, x0.device, x0.dtype)
        for blk in self.s0:
            x0 = blk(x0, m0, None, r0)
        skip0 = x0

        p0 = F.avg_pool1d(torch.cat((x0, x0[:, -1:]), 1).transpose(1, 2), 2, 2).transpose(1, 2)
        x1 = self.down01(p0)
        t1 = x1.shape[1]
        r1 = rotary_tables(t1, self.s1[0].att.dh, x1.device, x1.dtype)
        for blk in self.s1:
            x1 = blk(x1, None, None, r1)
        skip1 = x1

        p1 = F.avg_pool1d(torch.cat((x1, x1[:, -1:]), 1).transpose(1, 2), 2, 2).transpose(1, 2)
        x2 = self.down12(p1)
        t2 = x2.shape[1]
        r2 = rotary_tables(t2, self.s2[0].att.dh, x2.device, x2.dtype)
        for blk in self.s2:
            x2 = blk(x2, None, None, r2)

        x1 = self.up21(torch.stack((x2, x2), 2).flatten(1, 2)[:, :t1]) + skip1
        for blk in self.s3:
            x1 = blk(x1, None, None, r1)

        x0 = self.up10(torch.stack((x1, x1), 2).flatten(1, 2)[:, :t0]) + skip0
        for blk in self.s4:
            x0 = blk(x0, m0, None, r0)
        return self.head(x0), x0


class TinyEcoCisaille(nn.Module):
    """Asymmetric 3-stage Conformer challenger: 160(3b,40ms) -> 256(10b,80ms) -> 160(3b,40ms).

    Exact 256-D middle rank aligning directly with Granite 5.0 256-D KD targets (taps @ blocks 4 & 9 of 80ms stage).
    """

    arch_name = "cisaille"

    def __init__(
        self,
        vocab: int = 256,
        *,
        dims: tuple[int, int] = (160, 256),
        depths: tuple[int, int, int] = (3, 10, 3),
        heads: tuple[int, int] = (4, 4),
        ff_mults: tuple[float, float] = (2.75, 2.125),
        factor: int = 4,
        k: int = 9,
        local_window_40ms: int = 16,
        dropout: float = 0.1,
        branch_scale: float = 0.1,
        causal: bool = False,
        ipa_vocab: int = 0,
    ):
        super().__init__()
        d0, d1 = dims
        self.d = d0
        self.dims = dims
        self.tap_dims = (d1, d1)
        self.local_window_40ms = local_window_40ms
        self.sub = Subsample(d0, factor)
        self.drop = nn.Dropout(dropout)

        self.s0 = nn.ModuleList(BlockV2(d0, heads[0], k, dropout, causal, ff_mults[0]) for _ in range(depths[0]))
        self.down01 = nn.Linear(d0, d1)
        self.s1 = nn.ModuleList(BlockV2(d1, heads[1], k, dropout, causal, ff_mults[1]) for _ in range(depths[1]))
        self.up10 = nn.Linear(d1, d0)
        self.s2 = nn.ModuleList(BlockV2(d0, heads[0], k, dropout, causal, ff_mults[0]) for _ in range(depths[2]))

        for st in (self.s0, self.s1, self.s2):
            _scale_branches(st, branch_scale)

        self.head = nn.Linear(d0, vocab)
        # Optional training-only auxiliary French IPA CTC head at 40 ms (d0, 25 frames/s -> >99.9% clip fit; 0 B at export)
        self.ipa_head = nn.Linear(d0, ipa_vocab) if ipa_vocab > 0 else None

    def output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return subsampled_length(lengths, self.sub.stages)

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor | None = None, chunk: int | None = None, taps=None):
        x0 = self.drop(self.sub(mel, lengths))  # (B, T0, d0) @ 40 ms
        t0 = x0.shape[1]
        v0 = None if lengths is None else (torch.arange(t0, device=x0.device)[None, :] < self.output_lengths(lengths)[:, None])
        m0 = build_attention_mask(v0, t0, window=self.local_window_40ms, chunk=chunk, device=x0.device)
        r0 = rotary_tables(t0, self.s0[0].att.dh, x0.device, x0.dtype)
        for blk in self.s0:
            x0 = blk(x0, m0, v0, r0)
        skip0 = x0

        # Stage 1 @ 80 ms (10 blocks, d=256)
        x1 = self.down01(pair_mean(x0, v0))
        t1 = x1.shape[1]
        v1 = None if v0 is None else v0[:, ::2]
        m1 = build_attention_mask(v1, t1, window=None, chunk=max(1, chunk // 2) if chunk else None, device=x1.device)
        r1 = rotary_tables(t1, self.s1[0].att.dh, x1.device, x1.dtype)
        tap0, tap1 = None, None
        mid_tap = len(self.s1) // 2 - 1  # block 4 for depth=10
        for idx, blk in enumerate(self.s1):
            x1 = blk(x1, m1, v1, r1)
            if idx == mid_tap:
                tap0 = x1
        tap1 = x1

        # Stage 2 @ 40 ms (upsample + skip0)
        x0 = self.up10(x1.repeat_interleave(2, dim=1)[:, :t0]) + skip0
        inter = [self.head(x0)] if self.training else []
        ipa_logits = self.ipa_head(x0) if (self.training and self.ipa_head is not None) else None
        for blk in self.s2:
            x0 = blk(x0, m0, v0, r0)

        logits = self.head(x0)
        if self.training:
            tapped = [tap0, tap1] if taps else None
            if taps and ipa_logits is not None:
                return logits, inter, tapped, ipa_logits
            if taps:
                return logits, inter, tapped
            if ipa_logits is not None:
                return logits, inter, ipa_logits
            return logits, inter
        return logits

    def forward_export(self, mel_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ONNX-safe single-utterance export path returning (logits, final_rows); strips training-only ipa_head."""
        x0 = self.sub(mel_norm)
        t0 = x0.shape[1]
        m0 = build_attention_mask(None, t0, window=self.local_window_40ms, device=x0.device)
        r0 = rotary_tables(t0, self.s0[0].att.dh, x0.device, x0.dtype)
        for blk in self.s0:
            x0 = blk(x0, m0, None, r0)
        skip0 = x0

        p0 = F.avg_pool1d(torch.cat((x0, x0[:, -1:]), 1).transpose(1, 2), 2, 2).transpose(1, 2)
        x1 = self.down01(p0)
        t1 = x1.shape[1]
        r1 = rotary_tables(t1, self.s1[0].att.dh, x1.device, x1.dtype)
        for blk in self.s1:
            x1 = blk(x1, None, None, r1)

        x0 = self.up10(torch.stack((x1, x1), 2).flatten(1, 2)[:, :t0]) + skip0
        for blk in self.s2:
            x0 = blk(x0, m0, None, r0)
        return self.head(x0), x0


def build_v2_encoder(
    arch: str, vocab: int = 256, *, dropout: float = 0.1, branch_scale: float = 0.1, causal: bool = False, ipa_vocab: int = 0
) -> nn.Module:
    if arch == "u5":
        return TinyEcoU5(vocab=vocab, dropout=dropout, branch_scale=branch_scale, causal=causal, ipa_vocab=ipa_vocab)
    if arch == "cisaille":
        return TinyEcoCisaille(vocab=vocab, dropout=dropout, branch_scale=branch_scale, causal=causal, ipa_vocab=ipa_vocab)
    raise ValueError(f"Unknown v2 architecture: {arch!r}")


if __name__ == "__main__":
    for name in ("u5", "cisaille"):
        m = build_v2_encoder(name, vocab=256).eval()
        p = sum(x.numel() for x in m.parameters())
        mel = torch.randn(2, 1000, N_MELS)
        lens = torch.tensor([1000, 623])
        with torch.no_grad():
            y = m(mel, lens)
        m.train()
        y_tr, inter, tapped = m(mel, lens, taps=[0, 1])
        print(f"{name:10s}: params={p/1e6:.2f}M | out={tuple(y.shape)} | taps={[tuple(t.shape) for t in tapped]} | int8_est~{p/1e6:.1f}MB")
