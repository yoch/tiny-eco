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
    buckets: dict[tuple[float, bool], list[torch.nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in excluded:
            continue
        mult = layerwise_lr_multiplier(name, mode=lr_mode)
        is_decay = p.ndim > 1
        buckets.setdefault((mult, is_decay), []).append(p)
    groups = []
    # Sort by (lr_mult asc, is_decay desc) so decay params always precede no-decay params
    # (preserving upstream main's 2-group layout even when weight_decay == 0.0).
    for (mult, is_decay), params in sorted(buckets.items(), key=lambda kv: (kv[0][0], not kv[0][1])):
        groups.append({
            "params": params,
            "lr": base_lr * mult,
            "lr_mult": mult,
            "weight_decay": weight_decay if is_decay else 0.0,
        })
    return groups


def apply_base_lr(optimizer, base_lr: float) -> None:
    """Update every param group's lr while preserving its `lr_mult` ratio."""
    for g in optimizer.param_groups:
        g["lr"] = base_lr * float(g.get("lr_mult", 1.0))


def _align_single_optimizer_state(opt: torch.optim.Optimizer, saved: dict) -> dict:
    """Reorder saved AdamW param_groups/state indices when group ordering differs (e.g., decay vs no-decay)."""
    cur_groups = opt.param_groups
    saved_groups = saved.get("param_groups", [])
    if len(cur_groups) != len(saved_groups):
        return saved
    # Fast path: positions already match (count, weight_decay, lr_mult)
    def sig(g):
        return (len(g["params"]), round(float(g.get("weight_decay", 0.0)), 8), round(float(g.get("lr_mult", 1.0)), 6))

    cur_sigs = [sig(g) for g in cur_groups]
    sav_sigs = [sig(g) for g in saved_groups]
    if cur_sigs == sav_sigs:
        return saved

    # Match uniquely by (len, weight_decay, lr_mult) so legacy checkpoints with swapped decay/no-decay resume cleanly.
    if sorted(cur_sigs) != sorted(sav_sigs) or len(set(cur_sigs)) != len(cur_sigs):
        return saved

    sav_by_sig = {sig(g): i for i, g in enumerate(saved_groups)}
    order = [sav_by_sig[s] for s in cur_sigs]

    # Build mapping from old global parameter index -> new global parameter index
    new_groups = []
    old_to_new_id: dict[int, int] = {}
    next_id = 0
    for sav_idx in order:
        sg = dict(saved_groups[sav_idx])
        old_ids = list(sg["params"])
        new_ids = list(range(next_id, next_id + len(old_ids)))
        for oid, nid in zip(old_ids, new_ids):
            old_to_new_id[oid] = nid
        sg["params"] = new_ids
        new_groups.append(sg)
        next_id += len(old_ids)

    new_state = {old_to_new_id[k]: v for k, v in saved.get("state", {}).items() if k in old_to_new_id}
    return {"state": new_state, "param_groups": new_groups}


def load_optimizer_state_compat(opt, saved_state) -> None:
    """Load optimizer state for AdamW or Pair, aligning legacy group ordering safely."""
    if hasattr(opt, "opts") and isinstance(saved_state, list):
        aligned = [_align_single_optimizer_state(sub_opt, st) for sub_opt, st in zip(opt.opts, saved_state)]
        opt.load_state_dict(aligned)
    elif isinstance(saved_state, dict):
        opt.load_state_dict(_align_single_optimizer_state(opt, saved_state))
    else:
        opt.load_state_dict(saved_state)
