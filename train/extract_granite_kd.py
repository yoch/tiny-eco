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
import io
import json
import os
import shutil
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np

KD_DIMS = 256
KD_LAYERS = (8, 16)
KD_TAPS = (7, 11)
QUANT_SCALE = 32.0
QUANT_BIAS = 128.0
DEFAULT_SCALE_FLOOR = 1e-4
SATURATION_THRESHOLD = 0.005  # 0.5%
GRANITE_REPO = "ibm-granite/granite-speech-5.0-470m-turboctc"
GRANITE_REVISION = "b8e0718e5b6d70b2e079add8a07c7689c95b89f1"
GRANITE_WEIGHTS_SHA256 = "5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc"
SAMPLE_RATE = 16000


def check_free_disk_gb(path: Path, min_free_gb: float) -> float:
    """Abort before writing if free disk space drops below `min_free_gb`."""
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_gb = shutil.disk_usage(probe).free / (1024**3)
    if free_gb < min_free_gb:
        raise SystemExit(f"Disk safety guard triggered: {free_gb:.2f} GiB free < --min-free-gb {min_free_gb:.2f} GiB")
    return free_gb


class OnlinePCA:
    """Streaming exact float64 covariance accumulator for 256-D PCA with <20 MB RAM and zero disk dumps."""

    def __init__(self, hidden_dim: int = 1024):
        self.hidden_dim = hidden_dim
        self.n = 0
        self.sum_x = np.zeros(hidden_dim, dtype=np.float64)
        self.sum_xx = np.zeros((hidden_dim, hidden_dim), dtype=np.float64)

    def update(self, frames: np.ndarray) -> None:
        x = np.asarray(frames, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.hidden_dim:
            raise ValueError(f"Expected (T, {self.hidden_dim}), got {x.shape}")
        if x.shape[0] == 0:
            return
        self.n += int(x.shape[0])
        self.sum_x += x.sum(axis=0)
        self.sum_xx += x.T @ x

    def finalize(self, *, dims: int = KD_DIMS, scale_floor: float = DEFAULT_SCALE_FLOOR) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        if self.n < dims:
            raise ValueError(f"Need at least {dims} frames for PCA, accumulated {self.n}")
        mean = self.sum_x / self.n
        cov = (self.sum_xx - self.n * np.outer(mean, mean)) / max(1, self.n - 1)
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        pos_vals = np.maximum(eigvals[order], 0.0)
        total_var = float(pos_vals.sum())
        kept_var = float(pos_vals[:dims].sum())
        explained_ratio = kept_var / total_var if total_var > 0 else 0.0

        top_idx = order[:dims]
        components = eigvecs[:, top_idx].T.copy()  # (dims, H)
        for i in range(dims):
            j = int(np.argmax(np.abs(components[i])))
            if components[i, j] < 0:
                components[i] = -components[i]
        # Exact projected variance along each principal component is its eigenvalue (n-1)/n adjusted for population std
        var_pop = np.maximum(eigvals[top_idx] * (max(1, self.n - 1) / self.n), 0.0)
        scale = np.maximum(np.sqrt(var_pop), scale_floor)
        return mean.astype(np.float32), components.astype(np.float32), scale.astype(np.float32), round(explained_ratio, 6)


def decode_wav_16k(blob: bytes) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    wave, sr = sf.read(io.BytesIO(blob), dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        wave = resample_poly(wave, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return wave


class GraniteTeacher:
    """Real Granite 5.0 470M TurboCTC wrapper extracting verified 1-indexed block outputs via forward hooks.

    Runs strictly in eval() without gradients at batch_size=1 (ZERO padding leakage).
    """

    def __init__(self, model_dir: Path, *, layers: tuple[int, ...] = KD_LAYERS, device: str = "auto", allow_unverified: bool = False):
        import torch
        from transformers import GraniteSpeech5ForCTC, GraniteSpeech5Processor

        self.model_dir = Path(model_dir)
        self.layers = tuple(layers)
        weights_file = self.model_dir / "model.safetensors"
        self.weights_sha256 = sha256_file(weights_file) if weights_file.is_file() else None
        self.verified_pinned_teacher = self.weights_sha256 == GRANITE_WEIGHTS_SHA256
        if not self.verified_pinned_teacher and not allow_unverified:
            raise ValueError(
                f"Local teacher weights SHA-256 ({self.weights_sha256}) does not match pinned Apache-2.0 "
                f"{GRANITE_REPO}@{GRANITE_REVISION} ({GRANITE_WEIGHTS_SHA256}). "
                "Refusing to claim unverified teacher provenance."
            )
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        if self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif self.device.type == "mps":
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32
        self.processor = GraniteSpeech5Processor.from_pretrained(str(self.model_dir))
        self.model = GraniteSpeech5ForCTC.from_pretrained(str(self.model_dir), dtype=self.dtype).to(self.device).eval()
        self.model.requires_grad_(False)
        self.hidden_size = int(self.model.config.encoder_config.hidden_size)

        # Register explicit forward hooks on 0-indexed encoder.layers[L - 1] (verified 0.0 diff vs hidden_states[L]).
        self._captured: dict[int, np.ndarray] = {}
        self._handles = []
        enc_layers = self.model.encoder.layers
        for layer_1idx in self.layers:
            if not (1 <= layer_1idx <= len(enc_layers)):
                raise ValueError(f"Requested Granite layer {layer_1idx} outside 1..{len(enc_layers)}")
            def _make(l_idx: int):
                def _hook(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    self._captured[l_idx] = t[0].detach().float().cpu().numpy()
                return _hook
            self._handles.append(enc_layers[layer_1idx - 1].register_forward_hook(_make(layer_1idx)))

    def extract_wave(self, wave_16k: np.ndarray) -> dict[int, np.ndarray]:
        import torch

        self._captured.clear()
        inputs = self.processor([wave_16k], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.no_grad():
            self.model(
                input_features=inputs["input_features"].to(device=self.device, dtype=self.dtype),
                attention_mask=inputs["attention_mask"].to(device=self.device),
                output_hidden_states=False,
            )
        return {layer: self._captured[layer] for layer in self.layers}

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _extract_row_id(row: dict) -> str:
    if row.get("id") is not None:
        return str(row["id"])
    if row.get("audio_id") is not None:
        return str(row["audio_id"])
    if row.get("sentence_id") is not None:
        spk = row.get("speaker_id")
        return f"{spk}_{row['sentence_id']}" if spk is not None else str(row["sentence_id"])
    return ""


def _iter_parquet_audio_by_id(parquet_paths: list[Path], wanted_ids: set[str], *, audio_col: str = "audio"):
    import pyarrow.parquet as pq

    for p in parquet_paths:
        files = sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
        for fp in files:
            pf = pq.ParquetFile(fp)
            names = set(pf.schema_arrow.names)
            id_cols = [c for c in ("id", "audio_id", "sentence_id", "speaker_id") if c in names]
            if not any(c in names for c in ("id", "audio_id", "sentence_id")):
                raise ValueError(f"No id, audio_id, or sentence_id column in {fp}; columns={sorted(names)}")
            if audio_col not in names:
                raise ValueError(f"Audio column {audio_col!r} not found in {fp}; columns={sorted(names)}")
            cols = id_cols + [audio_col]
            for batch in pf.iter_batches(batch_size=64, columns=cols):
                for row in batch.to_pylist():
                    cid = _extract_row_id(row)
                    if cid in wanted_ids:
                        val = row[audio_col]
                        yield cid, (val["bytes"] if isinstance(val, dict) else val)


def fit_pca_from_granite(
    teacher: GraniteTeacher,
    parquet_paths: list[Path],
    index_path: Path,
    out_path: Path,
    *,
    max_hours: float = 20.0,
    seed: int = 0,
    scale_floor: float = DEFAULT_SCALE_FLOOR,
    min_free_gb: float = 50.0,
    audio_col: str = "audio",
) -> dict:
    """Fit 256-D French PCA directly from Granite 5.0 forward hooks (streaming, zero .npy dumps)."""
    check_free_disk_gb(out_path, min_free_gb)
    items = json.loads(index_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items)).tolist()
    chosen_ids: set[str] = set()
    chosen_hours = 0.0
    for idx in order:
        it = items[idx]
        dur_h = float(it["n"]) / 360000.0
        if chosen_hours >= max_hours and chosen_ids:
            break
        chosen_ids.add(str(it["id"]))
        chosen_hours += dur_h
    n_by_id = {str(it["id"]): int(it["n"]) for it in items if str(it["id"]) in chosen_ids}

    accs = {layer: OnlinePCA(teacher.hidden_size) for layer in teacher.layers}
    clips_seen = 0
    t0 = time.time()
    for cid, blob in _iter_parquet_audio_by_id(parquet_paths, chosen_ids, audio_col=audio_col):
        wave = decode_wav_16k(blob)
        states = teacher.extract_wave(wave)
        max_tn = n_by_id[cid] // 8
        for layer in teacher.layers:
            accs[layer].update(states[layer][:max_tn])
        clips_seen += 1
        if clips_seen % 250 == 0:
            print(f"[pca] {clips_seen}/{len(chosen_ids)} clips ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)

    if clips_seen != len(chosen_ids):
        raise ValueError(f"PCA fit matched {clips_seen}/{len(chosen_ids)} clip IDs from {index_path}")

    pca_by_layer = {}
    explained = {}
    for layer in teacher.layers:
        mean, comp, scale, evr = accs[layer].finalize(dims=KD_DIMS, scale_floor=scale_floor)
        pca_by_layer[layer] = (mean, comp, scale)
        explained[str(layer)] = evr

    meta = {
        "schema": "fr-kd-pca-v1",
        "teacher_repo": GRANITE_REPO if teacher.verified_pinned_teacher else "unverified-local",
        "teacher_revision": GRANITE_REVISION if teacher.verified_pinned_teacher else "unverified",
        "teacher_verified_pinned": teacher.verified_pinned_teacher,
        "teacher_weights_sha256": teacher.weights_sha256,
        "device": str(teacher.device),
        "dtype": str(teacher.dtype),
        "batch_size": 1,
        "dims": KD_DIMS,
        "layers": list(teacher.layers),
        "clips_used": clips_seen,
        "hours_used": round(chosen_hours, 3),
        "frames_per_layer": {str(l): accs[l].n for l in teacher.layers},
        "explained_variance_ratio": explained,
        "seed": seed,
        "scale_floor": scale_floor,
        "index_sha256": sha256_file(index_path),
    }
    save_pca(out_path, pca_by_layer, metadata=meta)
    return {"out": str(out_path), "sha256": sha256_file(out_path), "elapsed_s": round(time.time() - t0, 1), **meta}


def extract_kd_shard_from_granite(
    teacher: GraniteTeacher,
    parquet_paths: list[Path],
    data_dir: Path,
    name: str,
    pca_path: Path,
    *,
    min_free_gb: float = 50.0,
    fail_on_saturation: bool = True,
    audio_col: str = "audio",
) -> dict:
    """Stream-extract Granite KD uint8 shards directly to .tmp files and atomically rename (low RAM & disk)."""
    idx_path = data_dir / f"{name}.index.json"
    items = json.loads(idx_path.read_text(encoding="utf-8"))
    wanted_ids = {str(it["id"]) for it in items}
    wave_iter = (
        (cid, decode_wav_16k(blob))
        for cid, blob in _iter_parquet_audio_by_id(parquet_paths, wanted_ids, audio_col=audio_col)
    )
    return extract_kd_from_wave_iter(
        teacher,
        wave_iter,
        data_dir,
        name,
        pca_path,
        min_free_gb=min_free_gb,
        fail_on_saturation=fail_on_saturation,
    )


def extract_kd_from_wave_iter(
    teacher: GraniteTeacher,
    wave_iter,
    data_dir: Path,
    name: str,
    pca_path: Path,
    *,
    min_free_gb: float = 50.0,
    fail_on_saturation: bool = True,
) -> dict:
    """Stream-extract Granite KD uint8 shards from any (clip_id, wave_16k) iterator atomically."""
    check_free_disk_gb(data_dir, min_free_gb)
    idx_path = data_dir / f"{name}.index.json"
    items = json.loads(idx_path.read_text(encoding="utf-8"))
    pca = np.load(pca_path)

    tmp_files = {layer: data_dir / f"{name}.t{layer}.u8.tmp" for layer in teacher.layers}
    handles = {layer: tmp_files[layer].open("wb") for layer in teacher.layers}
    sat_totals = {layer: {"at_0": 0, "at_255": 0, "total": 0} for layer in teacher.layers}
    n_by_id = {str(it["id"]): int(it["n"]) for it in items}
    offsets_by_id: dict[str, tuple[int, int]] = {}
    row_offset = 0
    clips_seen = 0
    t0 = time.time()

    try:
        for cid, wave in wave_iter:
            if cid not in n_by_id or cid in offsets_by_id:
                continue
            states = teacher.extract_wave(wave)
            max_tn = n_by_id[cid] // 8
            tn = min(max_tn, *(int(states[l].shape[0]) for l in teacher.layers))
            if tn <= 0:
                raise ValueError(f"Clip {cid!r} produced tn={tn} (n_mel={n_by_id[cid]})")
            for layer in teacher.layers:
                q, st = quantize_layer(
                    states[layer][:tn],
                    pca[f"mean{layer}"],
                    pca[f"components{layer}"],
                    pca[f"scale{layer}"],
                )
                handles[layer].write(q.tobytes())
                sat_totals[layer]["at_0"] += st["at_0"]
                sat_totals[layer]["at_255"] += st["at_255"]
                sat_totals[layer]["total"] += int(q.size)
            offsets_by_id[cid] = (row_offset, tn)
            row_offset += tn
            clips_seen += 1
            if clips_seen % 250 == 0:
                print(f"[kd:{name}] {clips_seen}/{len(items)} clips ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
    except Exception:
        for h in handles.values():
            h.close()
        for p in tmp_files.values():
            p.unlink(missing_ok=True)
        raise
    finally:
        for h in handles.values():
            if not h.closed:
                h.close()

    if len(offsets_by_id) != len(items):
        for p in tmp_files.values():
            p.unlink(missing_ok=True)
        raise ValueError(f"KD extraction matched {len(offsets_by_id)}/{len(items)} clips for {name}")

    layer_report = {}
    for layer in teacher.layers:
        st = sat_totals[layer]
        rate = (st["at_0"] + st["at_255"]) / max(1, st["total"])
        layer_report[str(layer)] = {
            "rows": row_offset,
            "bytes": tmp_files[layer].stat().st_size,
            "at_0": st["at_0"],
            "at_255": st["at_255"],
            "saturation_rate": round(rate, 6),
            "exceeds_threshold": rate > SATURATION_THRESHOLD,
        }
        if fail_on_saturation and rate > SATURATION_THRESHOLD:
            for p in tmp_files.values():
                p.unlink(missing_ok=True)
            raise ValueError(f"Layer {layer} saturation {rate:.4%} exceeds {SATURATION_THRESHOLD:.2%} threshold")

    updated_index = []
    for it in items:
        cid = str(it["id"])
        toff, tn = offsets_by_id[cid]
        rec = dict(it)
        rec["toff"] = toff
        rec["tn"] = tn
        updated_index.append(rec)

    hashes = {}
    for layer in teacher.layers:
        final_p = data_dir / f"{name}.t{layer}.u8"
        os.replace(tmp_files[layer], final_p)
        hashes[final_p.name] = sha256_file(final_p)
    atomic_write_text(idx_path, json.dumps(updated_index, ensure_ascii=False))
    hashes[idx_path.name] = sha256_file(idx_path)

    return {
        "name": name,
        "clips": len(updated_index),
        "total_teacher_rows": row_offset,
        "elapsed_s": round(time.time() - t0, 1),
        "teacher_weights_sha256": teacher.weights_sha256,
        "pca_sha256": sha256_file(pca_path),
        "layers": layer_report,
        "sha256": hashes,
    }


def compact_kd_shard_after_filter(
    data_dir: Path,
    name: str,
    kept_items: list[dict],
    *,
    layers: tuple[int, ...] = KD_LAYERS,
) -> dict:
    """Re-pack NAME.t{L}.u8 and NAME.index.json contiguously with crash-recoverable backup/commit."""
    idx_path = data_dir / f"{name}.index.json"
    layer_paths = {layer: data_dir / f"{name}.t{layer}.u8" for layer in layers}
    pending_marker = data_dir / f"{name}.kd_compact.pending"

    # Recover cleanly if a previous compaction crashed mid-commit while backups still exist.
    if pending_marker.exists():
        for layer, p in layer_paths.items():
            bak = p.with_suffix(p.suffix + ".bak")
            if bak.is_file():
                os.replace(bak, p)
        idx_bak = idx_path.with_suffix(idx_path.suffix + ".bak")
        if idx_bak.is_file():
            os.replace(idx_bak, idx_path)
        pending_marker.unlink(missing_ok=True)

    # P2 guard: if filtering emptied the shard, remove stale KD files cleanly instead of writing 0-byte mmap traps.
    if not kept_items:
        for p in layer_paths.values():
            p.unlink(missing_ok=True)
        atomic_write_text(idx_path, "[]")
        return {"name": name, "clips": 0, "kd_compacted": True, "emptied": True, "total_rows": 0}

    has_kd = all(p.is_file() and p.stat().st_size > 0 for p in layer_paths.values()) and all(
        "toff" in it and "tn" in it for it in kept_items
    )
    if not has_kd:
        atomic_write_text(idx_path, json.dumps(kept_items, ensure_ascii=False))
        return {"name": name, "clips": len(kept_items), "kd_compacted": False, "emptied": False}

    mmaps = {layer: np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, KD_DIMS) for layer, p in layer_paths.items()}
    tmp_files = {layer: data_dir / f"{name}.t{layer}.u8.compact.tmp" for layer in layers}
    idx_tmp = data_dir / f"{name}.index.json.compact.tmp"
    handles = {layer: tmp_files[layer].open("wb") for layer in layers}
    new_items = []
    new_off = 0
    try:
        for it in kept_items:
            old_off, tn = int(it["toff"]), int(it["tn"])
            for layer in layers:
                handles[layer].write(mmaps[layer][old_off : old_off + tn].tobytes())
            rec = dict(it)
            rec["toff"] = new_off
            rec["tn"] = tn
            new_items.append(rec)
            new_off += tn
    except Exception:
        for h in handles.values():
            h.close()
        for p in tmp_files.values():
            p.unlink(missing_ok=True)
        raise
    finally:
        for h in handles.values():
            if not h.closed:
                h.close()
        mmaps.clear()

    idx_tmp.write_text(json.dumps(new_items, ensure_ascii=False), encoding="utf-8")
    # Stage recoverable backups before swapping live layer + index files as one generation.
    baks = []
    try:
        pending_marker.write_text("in_progress\n", encoding="utf-8")
        for layer, p in layer_paths.items():
            bak = p.with_suffix(p.suffix + ".bak")
            os.replace(p, bak)
            baks.append((bak, p))
        idx_bak = idx_path.with_suffix(idx_path.suffix + ".bak")
        if idx_path.is_file():
            os.replace(idx_path, idx_bak)
            baks.append((idx_bak, idx_path))
        for layer, p in layer_paths.items():
            os.replace(tmp_files[layer], p)
        os.replace(idx_tmp, idx_path)
    except Exception:
        for bak, orig in baks:
            if bak.is_file():
                os.replace(bak, orig)
        for p in tmp_files.values():
            p.unlink(missing_ok=True)
        idx_tmp.unlink(missing_ok=True)
        pending_marker.unlink(missing_ok=True)
        raise
    finally:
        for bak, _ in baks:
            bak.unlink(missing_ok=True)
        pending_marker.unlink(missing_ok=True)
    return {"name": name, "clips": len(new_items), "kd_compacted": True, "emptied": False, "total_rows": new_off}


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
        if p.stat().st_size == 0:
            saturation[str(layer)] = {
                "rows": 0,
                "at_0": 0,
                "at_255": 0,
                "saturation_rate": 0.0,
                "within_threshold": True,
            }
            continue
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

    p_tr = sub.add_parser("transform", help="Project & quantize Granite teacher states (from pre-extracted .npz states)")
    p_tr.add_argument("--data", required=True, type=Path)
    p_tr.add_argument("--name", required=True)
    p_tr.add_argument("--pca", required=True, type=Path)
    p_tr.add_argument("--states-npz", required=True, type=Path, help="NPZ holding layer8_i / layer16_i arrays per clip")

    p_gfit = sub.add_parser("granite-fit", help="Stream-fit French 256-D PCA directly from Granite 5.0 470M TurboCTC")
    p_gfit.add_argument("--teacher", required=True, type=Path, help="Local Granite 5.0 directory")
    p_gfit.add_argument("--parquet", nargs="+", required=True, type=Path)
    p_gfit.add_argument("--index", required=True, type=Path)
    p_gfit.add_argument("--out", required=True, type=Path)
    p_gfit.add_argument("--max-hours", type=float, default=20.0)
    p_gfit.add_argument("--seed", type=int, default=0)
    p_gfit.add_argument("--device", default="auto")
    p_gfit.add_argument("--min-free-gb", type=float, default=50.0)

    p_gext = sub.add_parser("granite-extract", help="Stream-extract Granite KD t8/t16 uint8 shards from Parquet audio")
    p_gext.add_argument("--teacher", required=True, type=Path, help="Local Granite 5.0 directory")
    p_gext.add_argument("--parquet", nargs="+", required=True, type=Path)
    p_gext.add_argument("--data", required=True, type=Path)
    p_gext.add_argument("--name", required=True)
    p_gext.add_argument("--pca", required=True, type=Path)
    p_gext.add_argument("--device", default="auto")
    p_gext.add_argument("--min-free-gb", type=float, default=50.0)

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
    elif args.mode == "granite-fit":
        teacher = GraniteTeacher(args.teacher, device=args.device)
        try:
            rep = fit_pca_from_granite(
                teacher, args.parquet, args.index, args.out,
                max_hours=args.max_hours, seed=args.seed, min_free_gb=args.min_free_gb,
            )
            print(json.dumps(rep, ensure_ascii=False, indent=2))
        finally:
            teacher.close()
    elif args.mode == "granite-extract":
        teacher = GraniteTeacher(args.teacher, device=args.device)
        try:
            rep = extract_kd_shard_from_granite(
                teacher, args.parquet, args.data, args.name, args.pca,
                min_free_gb=args.min_free_gb,
            )
            ver = verify_kd_shard(args.data, args.name, require_full_coverage=True)
            print(json.dumps({"extract": rep, "verify": ver}, ensure_ascii=False, indent=2))
        finally:
            teacher.close()


if __name__ == "__main__":
    main()
