"""S1.2 · Granite Speech KD feature extractor, French PCA fitter, and disk contract verifier.

Modes:
  - fit:       Fit 256-D centered PCA per teacher layer (8 and 16) on non-padded train frames,
               save `teacher_pca.npz` (mean8/16, components8/16, scale8/16 + versioned metadata).
  - transform: Project & quantize teacher hidden states to uint8 (`clip(round(32*z)+128, 0, 255)`)
               and write contiguous `NAME.t8.u8`, `NAME.t16.u8` + updated `NAME.index.json`
               atomically (write .tmp then rename), checking saturation rate (< 0.5%).
  - verify:    Strictly verify disk contract (offsets in rows not bytes, contiguous 256 bytes/row,
               no overlaps, valid `tn <= floor(n/8)`, zero missing layers, saturation report).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

KD_DIMS = 256
KD_LAYERS = (8, 16)
KD_TAPS = (7, 11)
QUANT_SCALE = 32.0
QUANT_BIAS = 128.0
DEFAULT_SCALE_FLOOR = 1e-4
SATURATION_THRESHOLD = 0.005  # 0.5%


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def fit_layer_pca(
    features: np.ndarray,
    *,
    dims: int = KD_DIMS,
    scale_floor: float = DEFAULT_SCALE_FLOOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered PCA of dimension `dims` on (N, H) unpadded frames in float64."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < dims:
        raise ValueError(f"Expected 2D array with at least {dims} frames, got shape {x.shape}")
    mean = x.mean(axis=0)
    centered = x - mean
    # Compute top-dims right singular vectors via covariance eigendecomposition for stability & speed.
    cov = (centered.T @ centered) / max(1, x.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:dims]
    components = eigvecs[:, order].T.copy()  # (dims, H)
    # Deterministic sign convention: largest-magnitude entry per component is positive.
    for i in range(dims):
        j = int(np.argmax(np.abs(components[i])))
        if components[i, j] < 0:
            components[i] = -components[i]
    projected = centered @ components.T
    std = projected.std(axis=0)
    scale = np.maximum(std, scale_floor)
    return mean.astype(np.float32), components.astype(np.float32), scale.astype(np.float32)


def save_pca(
    out_path: Path,
    pca_by_layer: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    metadata: dict,
) -> Path:
    arrays = {}
    for layer, (mean, comp, scale) in pca_by_layer.items():
        arrays[f"mean{layer}"] = mean.astype(np.float32)
        arrays[f"components{layer}"] = comp.astype(np.float32)
        arrays[f"scale{layer}"] = scale.astype(np.float32)
    arrays["metadata_json"] = np.array(json.dumps(metadata, ensure_ascii=False))
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, out_path)
    return out_path


def quantize_layer(
    hidden: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Project `hidden` (T, H) -> z -> uint8 clip(round(32*z)+128, 0, 255) and report saturation."""
    h64 = np.asarray(hidden, dtype=np.float64)
    z = ((h64 - mean.astype(np.float64)) @ components.astype(np.float64).T) / scale.astype(np.float64)
    q = np.clip(np.rint(QUANT_SCALE * z) + QUANT_BIAS, 0.0, 255.0).astype(np.uint8)
    at_low = int((q == 0).sum())
    at_high = int((q == 255).sum())
    total = int(q.size)
    sat_rate = (at_low + at_high) / max(1, total)
    stats = {
        "frames": int(q.shape[0]),
        "dims": int(q.shape[1]),
        "at_0": at_low,
        "at_255": at_high,
        "saturation_rate": round(sat_rate, 6),
        "exceeds_threshold": sat_rate > SATURATION_THRESHOLD,
    }
    return q, stats


def dequantize_layer(q: np.ndarray) -> np.ndarray:
    """Inverse of uint8 quantization: (q - 128) / 32 in float32 (128 -> exact 0.0)."""
    return (np.asarray(q, dtype=np.float32) - np.float32(QUANT_BIAS)) / np.float32(QUANT_SCALE)


def write_kd_shard(
    data_dir: Path,
    name: str,
    index_items: list[dict],
    hidden_by_layer: dict[int, list[np.ndarray]],
    pca_path: Path,
    *,
    layers: tuple[int, ...] = KD_LAYERS,
    fail_on_saturation: bool = True,
) -> dict:
    """Project, quantize, and atomically write NAME.t{L}.u8 and updated NAME.index.json."""
    pca = np.load(pca_path)
    data_dir.mkdir(parents=True, exist_ok=True)
    updated_index: list[dict] = []
    buffers = {layer: bytearray() for layer in layers}
    sat_totals = {layer: {"at_0": 0, "at_255": 0, "total": 0} for layer in layers}

    row_offset = 0
    for idx, it in enumerate(index_items):
        max_valid_tn = int(it["n"]) // 8
        tn_per_layer = {}
        for layer in layers:
            h = hidden_by_layer[layer][idx]
            if h.shape[0] > max_valid_tn:
                # Never blindly stretch; truncate trailing padded teacher frames to floor(n/8).
                h = h[:max_valid_tn]
            tn_per_layer[layer] = int(h.shape[0])
        if len(set(tn_per_layer.values())) != 1:
            raise ValueError(f"Mismatched teacher lengths across layers for clip {it.get('id')}: {tn_per_layer}")
        tn = next(iter(tn_per_layer.values()))
        if tn <= 0:
            raise ValueError(f"Clip {it.get('id')} has invalid teacher length tn={tn} (n_mel={it['n']})")

        for layer in layers:
            h = hidden_by_layer[layer][idx][:tn]
            q, st = quantize_layer(h, pca[f"mean{layer}"], pca[f"components{layer}"], pca[f"scale{layer}"])
            buffers[layer].extend(q.tobytes())
            sat_totals[layer]["at_0"] += st["at_0"]
            sat_totals[layer]["at_255"] += st["at_255"]
            sat_totals[layer]["total"] += int(q.size)

        rec = dict(it)
        rec["toff"] = row_offset
        rec["tn"] = tn
        updated_index.append(rec)
        row_offset += tn

    layer_report = {}
    for layer in layers:
        st = sat_totals[layer]
        rate = (st["at_0"] + st["at_255"]) / max(1, st["total"])
        layer_report[str(layer)] = {
            "rows": row_offset,
            "bytes": len(buffers[layer]),
            "at_0": st["at_0"],
            "at_255": st["at_255"],
            "saturation_rate": round(rate, 6),
            "exceeds_threshold": rate > SATURATION_THRESHOLD,
        }
        if fail_on_saturation and rate > SATURATION_THRESHOLD:
            raise ValueError(f"Layer {layer} saturation {rate:.4%} exceeds {SATURATION_THRESHOLD:.2%} threshold")

    # Atomic writes (.tmp -> rename)
    hashes = {}
    for layer in layers:
        p = data_dir / f"{name}.t{layer}.u8"
        atomic_write_bytes(p, bytes(buffers[layer]))
        hashes[p.name] = sha256_file(p)
    idx_path = data_dir / f"{name}.index.json"
    atomic_write_text(idx_path, json.dumps(updated_index, ensure_ascii=False))
    hashes[idx_path.name] = sha256_file(idx_path)

    return {
        "name": name,
        "clips": len(updated_index),
        "total_teacher_rows": row_offset,
        "layers": layer_report,
        "sha256": hashes,
    }


def verify_kd_shard(
    data_dir: Path,
    name: str,
    *,
    layers: tuple[int, ...] = KD_LAYERS,
    require_full_coverage: bool = True,
) -> dict:
    """Strictly verify the KD disk contract for a shard."""
    idx_path = data_dir / f"{name}.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing index file: {idx_path}")
    items = json.loads(idx_path.read_text(encoding="utf-8"))

    layer_files = {}
    layer_rows = {}
    for layer in layers:
        p = data_dir / f"{name}.t{layer}.u8"
        if not p.is_file():
            raise FileNotFoundError(f"Missing required KD layer file: {p}")
        size = p.stat().st_size
        if size % KD_DIMS != 0:
            raise ValueError(f"KD file {p.name} size ({size}) is not a multiple of {KD_DIMS} bytes/row")
        layer_files[layer] = p
        layer_rows[layer] = size // KD_DIMS

    if len(set(layer_rows.values())) != 1:
        raise ValueError(f"KD layer row counts differ across layers: {layer_rows}")
    total_rows = next(iter(layer_rows.values()))

    intervals: list[tuple[int, int, str]] = []
    seen_ids: set[str] = set()
    covered = 0
    for it in items:
        cid = str(it.get("id", ""))
        if cid in seen_ids:
            raise ValueError(f"Duplicate clip id in index: {cid!r}")
        seen_ids.add(cid)

        has_kd = "toff" in it and "tn" in it
        if not has_kd:
            if require_full_coverage:
                raise ValueError(f"Clip {cid!r} missing toff/tn under 100% KD coverage requirement")
            continue
        toff = int(it["toff"])
        tn = int(it["tn"])
        max_tn = int(it["n"]) // 8
        if toff < 0 or tn <= 0 or toff + tn > total_rows:
            raise ValueError(f"Clip {cid!r} has out-of-bounds teacher range [{toff}, {toff + tn}) vs {total_rows} rows")
        if tn > max_tn:
            raise ValueError(f"Clip {cid!r} has tn={tn} > floor(n/8)={max_tn}")
        intervals.append((toff, toff + tn, cid))
        covered += 1

    intervals.sort()
    for (a0, a1, id0), (b0, b1, id1) in zip(intervals, intervals[1:]):
        if b0 < a1:
            raise ValueError(f"Overlapping teacher offsets between {id0!r} [{a0},{a1}) and {id1!r} [{b0},{b1})")
        if require_full_coverage and b0 != a1:
            raise ValueError(f"Gap in teacher offsets between {id0!r} end={a1} and {id1!r} start={b0}")
    if require_full_coverage:
        if not intervals:
            if total_rows != 0:
                raise ValueError(f"Unreferenced teacher rows: 0 clips cover {total_rows} rows")
        else:
            if intervals[0][0] != 0:
                raise ValueError(f"Unreferenced leading teacher rows: first clip {intervals[0][2]!r} starts at {intervals[0][0]} != 0")
            if intervals[-1][1] != total_rows:
                raise ValueError(f"Unreferenced trailing teacher rows: last clip {intervals[-1][2]!r} ends at {intervals[-1][1]} != {total_rows}")

    saturation = {}
    for layer, p in layer_files.items():
        arr = np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, KD_DIMS)
        at_0 = int((arr == 0).sum())
        at_255 = int((arr == 255).sum())
        rate = (at_0 + at_255) / max(1, arr.size)
        saturation[str(layer)] = {
            "rows": int(arr.shape[0]),
            "at_0": at_0,
            "at_255": at_255,
            "saturation_rate": round(rate, 6),
            "within_threshold": rate <= SATURATION_THRESHOLD,
        }

    return {
        "ok": True,
        "name": name,
        "clips": len(items),
        "covered_clips": covered,
        "coverage_ratio": round(covered / max(1, len(items)), 6),
        "total_rows": total_rows,
        "saturation": saturation,
    }


def main():
    ap = argparse.ArgumentParser(description="Granite KD PCA fitter and disk contract verifier.")
    sub = ap.add_subparsers(dest="mode", required=True)

    p_verify = sub.add_parser("verify", help="Verify KD shard disk contract and saturation")
    p_verify.add_argument("--data", required=True, type=Path)
    p_verify.add_argument("--name", required=True)
    p_verify.add_argument("--allow-partial", action="store_true")

    p_fit = sub.add_parser("fit", help="Fit French 256-D PCA from extracted .npy layer dumps")
    p_fit.add_argument("--layer8-npy", required=True, type=Path)
    p_fit.add_argument("--layer16-npy", required=True, type=Path)
    p_fit.add_argument("--out", required=True, type=Path)
    p_fit.add_argument("--seed", type=int, default=0)
    p_fit.add_argument("--scale-floor", type=float, default=DEFAULT_SCALE_FLOOR)

    p_tr = sub.add_parser("transform", help="Project & quantize Granite teacher states (requires mounted teacher or .npz states)")
    p_tr.add_argument("--data", required=True, type=Path)
    p_tr.add_argument("--name", required=True)
    p_tr.add_argument("--pca", required=True, type=Path)
    p_tr.add_argument("--states-npz", required=True, type=Path, help="NPZ holding layer8_i / layer16_i arrays per clip")

    args = ap.parse_args()
    if args.mode == "verify":
        rep = verify_kd_shard(args.data, args.name, require_full_coverage=not args.allow_partial)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    elif args.mode == "fit":
        h8 = np.load(args.layer8_npy)
        h16 = np.load(args.layer16_npy)
        p8 = fit_layer_pca(h8, scale_floor=args.scale_floor)
        p16 = fit_layer_pca(h16, scale_floor=args.scale_floor)
        meta = {"schema": "fr-kd-pca-v1", "dims": KD_DIMS, "layers": list(KD_LAYERS), "seed": args.seed, "scale_floor": args.scale_floor}
        save_pca(args.out, {8: p8, 16: p16}, metadata=meta)
        print(json.dumps({"out": str(args.out), "sha256": sha256_file(args.out), **meta}, ensure_ascii=False, indent=2))
    elif args.mode == "transform":
        items = json.loads((args.data / f"{args.name}.index.json").read_text(encoding="utf-8"))
        st = np.load(args.states_npz)
        hidden = {
            8: [st[f"layer8_{i}"] for i in range(len(items))],
            16: [st[f"layer16_{i}"] for i in range(len(items))],
        }
        rep = write_kd_shard(args.data, args.name, items, hidden, args.pca)
        print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
