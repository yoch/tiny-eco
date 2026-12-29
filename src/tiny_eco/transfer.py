"""S1.1 · Acoustic transfer loader and differentiated learning-rate groups.

Transfers ONLY allowlisted compatible acoustic weights (front-end `sub.*`, Conformer `blocks.*`,
optional `out_norms.*`) from an upstream English checkpoint into a French TinyEco encoder:
  - Always leaves `head.*` freshly initialised (even when V is identical!)
  - Never copies English tokenizer or overwrites French feature statistics
  - Leaves `cond.*` (self-conditioning) absent unless explicitly enabled; if enabled, verifies
    weight & bias are zero-initialised (zero initial contribution)
  - Fails explicitly on any unexpected omission or shape mismatch
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

ALLOWED_PREFIXES = ("sub.", "blocks.", "out_norms.")
EXCLUDED_PREFIXES = ("head.", "cond.")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_encoder_state(source_path: Path) -> tuple[dict[str, torch.Tensor], dict | None, str]:
    """Load encoder state_dict and optional config from a model dir (`tiny-eco.pt`) or checkpoint (`last.pt`)."""
    p = Path(source_path)
    if p.is_dir():
        if (p / "tiny-eco.pt").is_file():
            ckpt_file = p / "tiny-eco.pt"
        elif (p / "last.pt").is_file():
            ckpt_file = p / "last.pt"
        else:
            raise FileNotFoundError(f"No tiny-eco.pt or last.pt found in {p}")
    else:
        ckpt_file = p
    digest = sha256_file(ckpt_file)
    saved = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    if "encoder" in saved:
        return saved["encoder"], saved.get("config", {}).get("encoder"), digest
    if "model" in saved:
        return saved["model"], saved.get("args"), digest
    raise ValueError(f"Unrecognised checkpoint layout in {ckpt_file}")


def transfer_acoustic_weights(
    model: torch.nn.Module,
    source_state: dict[str, torch.Tensor],
    *,
    source_label: str = "in-memory",
    source_sha256: str | None = None,
    allow_partial_blocks: bool = False,
) -> dict:
    """Transfer compatible acoustic weights into `model`, resetting `head.*` and auditing every key."""
    dst_state = model.state_dict()
    transferred_keys: list[str] = []
    reset_keys: list[str] = []
    shape_mismatches: list[dict] = []
    unexpected_missing: list[str] = []
    source_only_ignored: list[str] = []

    transferred_params = 0
    total_params = sum(v.numel() for v in dst_state.values())

    with torch.no_grad():
        for key, dst_tensor in dst_state.items():
            if key.startswith(EXCLUDED_PREFIXES):
                reset_keys.append(key)
                continue
            if not key.startswith(ALLOWED_PREFIXES):
                unexpected_missing.append(key)
                continue
            if key not in source_state:
                unexpected_missing.append(key)
                continue
            src_tensor = source_state[key]
            if tuple(src_tensor.shape) != tuple(dst_tensor.shape):
                shape_mismatches.append({
                    "key": key,
                    "source_shape": list(src_tensor.shape),
                    "target_shape": list(dst_tensor.shape),
                })
                continue
            dst_tensor.copy_(src_tensor.to(device=dst_tensor.device, dtype=dst_tensor.dtype))
            transferred_keys.append(key)
            transferred_params += dst_tensor.numel()

        # Explicit reset of CTC head (and zero-init of selfcond if explicitly present).
        model.head.reset_parameters()
        if getattr(model, "cond", None) is not None:
            torch.nn.init.zeros_(model.cond.weight)
            torch.nn.init.zeros_(model.cond.bias)

    for key in source_state:
        if key not in dst_state or key.startswith(EXCLUDED_PREFIXES):
            source_only_ignored.append(key)

    if unexpected_missing and not allow_partial_blocks:
        raise ValueError(f"Unexpected missing acoustic keys during transfer: {unexpected_missing[:10]}")
    if shape_mismatches and not allow_partial_blocks:
        raise ValueError(f"Incompatible acoustic tensor shapes during transfer: {shape_mismatches[:5]}")

    return {
        "source": source_label,
        "source_sha256": source_sha256,
        "total_parameters": total_params,
        "transferred_parameters": transferred_params,
        "transferred_ratio": round(transferred_params / max(1, total_params), 6),
        "transferred_keys_count": len(transferred_keys),
        "reset_keys": reset_keys,
        "unexpected_missing": unexpected_missing,
        "shape_mismatches": shape_mismatches,
        "source_only_ignored": source_only_ignored,
        "selfcond_enabled": getattr(model, "cond", None) is not None,
    }


def layerwise_lr_multiplier(param_name: str, mode: str = "uniform") -> float:
    """Return LR multiplier for `param_name` under 'uniform' or 'differentiated' schedule.

    Differentiated schedule (Cahier Section 6.1):
      - front-end (sub.*): 0.1
      - blocks 0..5  (1-6):  0.2
      - blocks 6..11 (7-12): 0.5
      - blocks 12..15 (13-16) / out_norms: 1.0
      - CTC head / cond: 3.0
    """
    if mode == "uniform":
        return 1.0
    if mode != "differentiated":
        raise ValueError(f"Unknown lr_schedule_mode {mode!r}")
    if param_name.startswith("sub."):
        return 0.1
    if param_name.startswith(("head.", "cond.")):
        return 3.0
    if param_name.startswith("blocks."):
        parts = param_name.split(".")
        idx = int(parts[1])
        if idx < 6:
            return 0.2
        if idx < 12:
            return 0.5
        return 1.0
    return 1.0


def build_optimizer_param_groups(
    model: torch.nn.Module,
    *,
    base_lr: float,
    weight_decay: float,
    lr_mode: str = "uniform",
    exclude_param_ids: set[int] | None = None,
) -> list[dict]:
    """Create AdamW parameter groups preserving exact `lr_mult` ratios across scheduler updates."""
    excluded = exclude_param_ids or set()
    buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in excluded:
            continue
        mult = layerwise_lr_multiplier(name, mode=lr_mode)
        wd = weight_decay if p.ndim > 1 else 0.0
        buckets.setdefault((mult, wd), []).append(p)
    groups = []
    for (mult, wd), params in sorted(buckets.items()):
        groups.append({
            "params": params,
            "lr": base_lr * mult,
            "lr_mult": mult,
            "weight_decay": wd,
        })
    return groups


def apply_base_lr(optimizer, base_lr: float) -> None:
    """Update every param group's lr while preserving its `lr_mult` ratio."""
    for g in optimizer.param_groups:
        g["lr"] = base_lr * float(g.get("lr_mult", 1.0))
