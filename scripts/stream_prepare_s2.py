#!/usr/bin/env python3
"""Disk-safe, resumable, shard-by-shard streaming preparation pipeline for S2.1 (French multi-domain).

Guarantees:
  - Never downloads or mounts any `test` split (hard refusal).
  - Downloads at most ONE raw Parquet shard at a time into a temporary file, extracts compact
    `.mel.u8` (28.8 MB/h, 50% smaller than FP16) + optional Granite 5.0 KD `t8.u8`/`t16.u8`
    (23.0 MB/h), and IMMEDIATELY deletes the raw Parquet shard in a `finally:` block.
  - Enforces strict disk guards before every shard:
      * free disk >= --min-free-gb (default 150 GiB)
      * output features dir <= --max-feats-gb (default 12 GiB)
  - Filters corrupted LibriVox chapters (<50% accented rows) explicitly and removes any
    8-gram overlap with provided dev indexes before finalizing a train shard.

Usage (dry-run to inspect disk budget first):
  .venv/bin/python scripts/stream_prepare_s2.py --out feats/s2_fr --mls-hours 100 --voxpopuli-hours 60 --dry-run

Usage (live streaming execution):
  .venv/bin/python scripts/stream_prepare_s2.py --out feats/s2_fr --mls-hours 40 --voxpopuli-hours 40 \
      --dev-indexes feats/pilot/mlsdev-dev.index.json feats/pilot/fleursval-dev.index.json \
      --teacher data/teachers/granite5 --pca feats/pilot/teacher_pca.npz --min-free-gb 150 --max-feats-gb 12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from tiny_eco.partitions import build_ngram_fingerprints
from extract_granite_kd import (
    GraniteTeacher,
    check_free_disk_gb,
    compact_kd_shard_after_filter,
    decode_wav_16k,
    extract_kd_shard_from_granite,
    sha256_file,
    verify_kd_shard,
)

OPENSLR28_URL = "https://openslr.elda.org/resources/28/rirs_noises.zip"
OPENSLR28_FALLBACK_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"
OPENSLR28_APPROX_BYTES = 1_312_000_000  # ~1.22 GiB

SOURCES = {
    "mls_fr": {
        "dataset": "facebook/multilingual_librispeech",
        "config": "french",
        "train_split": "train",
        "dev_split": "dev",
        "text_col": "transcript",
        "audio_col": "audio",
        "filter_corrupt_chapters": True,
        "approx_hours_per_shard": 31.6,
    },
    "voxpopuli_fr": {
        "dataset": "facebook/voxpopuli",
        "config": "fr",
        "train_split": "train",
        "dev_split": "validation",
        "text_col": "raw_text",
        "audio_col": "audio",
        "filter_corrupt_chapters": False,
        "approx_hours_per_shard": 14.0,
    },
    "vibravox_noisy": {
        "dataset": "Cnam-LMSSC/vibravox",
        "config": "speech_noisy",
        "train_split": "train",
        "dev_split": "validation",
        "text_col": "raw_text",
        "audio_col": "audio.headset_microphone",
        "filter_corrupt_chapters": False,
        "approx_hours_per_shard": 0.25,
    },
    "vibravox_clean": {
        "dataset": "Cnam-LMSSC/vibravox",
        "config": "speech_clean",
        "train_split": "train",
        "dev_split": "validation",
        "text_col": "raw_text",
        "audio_col": "audio.headset_microphone",
        "filter_corrupt_chapters": False,
        "approx_hours_per_shard": 0.22,
    },
}


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())
    return total / (1024**3)


def list_hf_parquets(dataset: str, config: str, split: str) -> list[dict]:
    if split.lower() == "test":
        raise SystemExit("HARD REFUSAL: streaming pipeline must never fetch sealed test splits.")
    url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset}&config={config}"
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-eco-fr/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    files = [
        f for f in payload.get("parquet_files", [])
        if f.get("config") == config and f.get("split") == split
    ]
    files.sort(key=lambda f: f.get("filename", ""))
    return files


def download_file(url: str, dst: Path) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-eco-fr/1.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
        os.replace(tmp, dst)
        return written
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def load_dev_8grams(dev_indexes: list[Path]) -> set[str]:
    fps: set[str] = set()
    for p in dev_indexes:
        if not p.is_file():
            raise FileNotFoundError(f"Dev index not found: {p}")
        rows = json.loads(p.read_text(encoding="utf-8"))
        fps.update(build_ngram_fingerprints([r.get("text", "") for r in rows]))
    return fps


def filter_shard_index_leakage(index_path: Path, dev_fps: set[str]) -> int:
    if not dev_fps:
        return 0
    rows = json.loads(index_path.read_text(encoding="utf-8"))
    kept = []
    removed = 0
    for r in rows:
        if build_ngram_fingerprints([r.get("text", "")]) & dev_fps:
            removed += 1
        else:
            kept.append(r)
    if removed:
        tmp = index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, index_path)
    return removed


def compute_combined_stats(out_dir: Path, shard_names: list[str]) -> Path:
    """Compute exact training mean/std over all compact uint8 or fp16 train shards (streaming, low RAM)."""
    import numpy as np
    from tiny_eco.features import N_MELS, mel_from_u8

    total = np.zeros(N_MELS, dtype=np.float64)
    total_sq = np.zeros(N_MELS, dtype=np.float64)
    count = 0
    for name in shard_names:
        items = json.loads((out_dir / f"{name}.index.json").read_text(encoding="utf-8"))
        u8_path = out_dir / f"{name}.mel.u8"
        f16_path = out_dir / f"{name}.mel.f16"
        compact = u8_path.is_file()
        arr = np.memmap(u8_path if compact else f16_path, dtype=np.uint8 if compact else np.float16, mode="r").reshape(-1, N_MELS)
        for it in items:
            part = arr[it["off"] : it["off"] + it["n"]]
            m = (mel_from_u8(part) if compact else part).astype(np.float64)
            total += m.sum(axis=0)
            total_sq += (m**2).sum(axis=0)
            count += len(m)
    if count == 0:
        raise ValueError("Cannot compute stats over 0 training frames")
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 1e-8))
    stats_path = out_dir / "stats.json"
    stats_path.write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist()}), encoding="utf-8")
    return stats_path


def build_openslr28_noise_bank(out_dir: Path, *, max_hours: float, min_free_gb: float, max_feats_gb: float) -> dict:
    """Download OpenSLR 28 (Apache-2.0) into temp dir, stream real noise WAVs into noise.mel.f16, delete zip immediately."""
    import numpy as np
    from tiny_eco.features import log_mel

    noise_path = out_dir / "noise.mel.f16"
    manifest_path = out_dir / "noise.manifest.json"
    if noise_path.is_file() and manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    est_persist_gib = max_hours * 0.0576
    raw_gib = OPENSLR28_APPROX_BYTES / (1024**3)
    free_now = check_free_disk_gb(out_dir, min_free_gb)
    if free_now - (raw_gib + est_persist_gib) < min_free_gb:
        raise SystemExit(
            f"Disk safety guard (OpenSLR 28): {free_now:.2f} - ({raw_gib:.2f} + {est_persist_gib:.2f}) < {min_free_gb:.2f} GiB"
        )
    out_now = dir_size_gb(out_dir)
    if out_now + est_persist_gib > max_feats_gb:
        raise SystemExit(f"Disk budget ceiling (OpenSLR 28): {out_now:.2f} + {est_persist_gib:.2f} > {max_feats_gb:.2f} GiB")

    tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp_slr28_", dir=str(out_dir)))
    zip_path = tmp_dir / "rirs_noises.zip"
    tmp_mel = out_dir / "noise.mel.f16.tmp"
    t0 = time.time()
    max_frames = int(round(max_hours * 360000))
    frames_written = 0
    files_used: list[str] = []
    try:
        print(f"[download] OpenSLR 28 rirs_noises.zip (~1.22 GiB Apache-2.0, free={free_now:.1f} GiB)...", flush=True)
        try:
            raw_bytes = download_file(OPENSLR28_URL, zip_path)
        except Exception as exc:
            print(f"[warn] OpenSLR ELDA mirror failed ({exc}); falling back to openslr.org", file=sys.stderr, flush=True)
            raw_bytes = download_file(OPENSLR28_FALLBACK_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf, tmp_mel.open("wb") as out_f:
            # Select ONLY real recorded noise WAVs (pointsource_noises + real_rirs_isotropic_noises/*noise*).
            members = sorted(
                m for m in zf.namelist()
                if m.lower().endswith(".wav")
                and (
                    "pointsource_noises/" in m.lower()
                    or ("real_rirs_isotropic_noises/" in m.lower() and "noise" in os.path.basename(m).lower())
                )
            )
            for name in members:
                if frames_written >= max_frames:
                    break
                blob = zf.read(name)
                try:
                    wave = decode_wav_16k(blob)
                except Exception:
                    continue
                if len(wave) < 1600:
                    continue
                mel = log_mel(wave).astype(np.float16)
                keep = min(len(mel), max_frames - frames_written)
                out_f.write(mel[:keep].tobytes())
                frames_written += keep
                files_used.append(name)
        os.replace(tmp_mel, noise_path)
        manifest = {
            "source": "OpenSLR 28 (RIRS_NOISES)",
            "url": OPENSLR28_URL,
            "license": "Apache-2.0",
            "raw_zip_bytes_streamed_and_deleted": raw_bytes,
            "files_used": len(files_used),
            "frames": frames_written,
            "hours": round(frames_written / 360000.0, 3),
            "bytes": noise_path.stat().st_size,
            "sha256": sha256_file(noise_path),
            "elapsed_s": round(time.time() - t0, 1),
            "sample_files": files_used[:10],
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[done] noise.mel.f16: {manifest['hours']}h ({manifest['bytes']/1e6:.1f} MB) from {len(files_used)} Apache-2.0 WAVs", flush=True)
        return manifest
    except Exception:
        tmp_mel.unlink(missing_ok=True)
        raise
    finally:
        zip_path.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Disk-safe shard-by-shard streaming preparation for S2.1 French ASR.")
    ap.add_argument("--out", required=True, type=Path, help="Output features directory (e.g. feats/s2_fr)")
    ap.add_argument("--mls-hours", type=float, default=0.0, help="Target unique MLS FR train hours")
    ap.add_argument("--voxpopuli-hours", type=float, default=0.0, help="Target unique VoxPopuli FR train hours")
    ap.add_argument("--vibravox-noisy-hours", type=float, default=0.0, help="Target unique VibraVox speech_noisy train hours")
    ap.add_argument("--vibravox-clean-hours", type=float, default=0.0, help="Target unique VibraVox speech_clean train hours")
    ap.add_argument("--include-voxpopuli-dev", action="store_true", help="Also stream-prepare VoxPopuli FR validation split")
    ap.add_argument("--include-vibravox-noisy-dev", action="store_true", help="Also stream-prepare VibraVox speech_noisy validation split")
    ap.add_argument("--include-vibravox-clean-dev", action="store_true", help="Also stream-prepare VibraVox speech_clean validation subset")
    ap.add_argument("--max-vibravox-clean-dev-shards", type=int, default=4, help="Cap VibraVox clean validation shards (500 MB each)")
    ap.add_argument("--build-openslr28-noise", action="store_true", help="Stream Apache-2.0 OpenSLR 28 real noises into noise.mel.f16 and delete zip")
    ap.add_argument("--max-noise-hours", type=float, default=2.5, help="Cap noise.mel.f16 duration in hours (~57.6 MB/h)")
    ap.add_argument("--dev-indexes", nargs="*", type=Path, default=[], help="Dev .index.json files for 8-gram leakage screening")
    ap.add_argument("--teacher", type=Path, default=None, help="Local Granite 5.0 dir for on-the-fly KD extraction")
    ap.add_argument("--pca", type=Path, default=None, help="Fitted French teacher_pca.npz for KD extraction")
    ap.add_argument("--device", default="auto", help="Device for Granite KD extraction")
    ap.add_argument("--workers", type=int, default=6, help="Workers for train/prepare.py")
    ap.add_argument("--min-free-gb", type=float, default=150.0, help="Abort before any shard if free disk < this GiB")
    ap.add_argument("--max-feats-gb", type=float, default=12.0, help="Abort before any shard if --out exceeds this GiB")
    ap.add_argument("--dry-run", action="store_true", help="Print shard plan and projected disk budget without downloading")
    args = ap.parse_args()

    if (args.teacher is None) != (args.pca is None):
        raise SystemExit("--teacher and --pca must be provided together (or both omitted)")

    args.out.mkdir(parents=True, exist_ok=True)
    free_gb = check_free_disk_gb(args.out, args.min_free_gb)
    cur_gb = dir_size_gb(args.out)

    plan = []
    dev_requests = [
        (args.include_voxpopuli_dev, "voxpopuli_fr", "voxpopuli_dev", None),
        (args.include_vibravox_noisy_dev, "vibravox_noisy", "vibravox_noisy_dev", None),
        (args.include_vibravox_clean_dev, "vibravox_clean", "vibravox_clean_dev", args.max_vibravox_clean_dev_shards),
    ]
    for enabled, src_key, prefix, cap in dev_requests:
        if not enabled:
            continue
        spec = SOURCES[src_key]
        dev_files = list_hf_parquets(spec["dataset"], spec["config"], spec["dev_split"])
        if cap is not None:
            dev_files = dev_files[:cap]
        for i, f in enumerate(dev_files):
            plan.append({
                "source": src_key,
                "split": "dev",
                "shard_name": f"{prefix}_{i:02d}",
                "url": f["url"],
                "raw_bytes": f.get("size", 0),
                "text_col": spec["text_col"],
                "audio_col": spec["audio_col"],
                "filter_corrupt_chapters": False,
                "target_hours": None,
                "est_hours": spec["approx_hours_per_shard"],
            })

    train_requests = [
        ("mls_fr", args.mls_hours),
        ("voxpopuli_fr", args.voxpopuli_hours),
        ("vibravox_noisy", args.vibravox_noisy_hours),
        ("vibravox_clean", args.vibravox_clean_hours),
    ]
    for src_key, target_h in train_requests:
        if target_h <= 0:
            continue
        spec = SOURCES[src_key]
        files = list_hf_parquets(spec["dataset"], spec["config"], spec["train_split"])
        # Keep all available shards in the plan and stop dynamically once accepted hours reach target_h.
        for i, f in enumerate(files):
            plan.append({
                "source": src_key,
                "split": "train",
                "shard_name": f"{src_key}_s{i:02d}",
                "url": f["url"],
                "raw_bytes": f.get("size", 0),
                "text_col": spec["text_col"],
                "audio_col": spec["audio_col"],
                "filter_corrupt_chapters": spec["filter_corrupt_chapters"],
                "target_hours": target_h,
                "est_hours": spec["approx_hours_per_shard"],
            })

    est_train_h = args.mls_hours + args.voxpopuli_hours + args.vibravox_noisy_hours + args.vibravox_clean_hours
    est_mel_u8_gb = est_train_h * 0.0288
    est_kd_gb = est_train_h * 0.02304 if args.teacher else 0.0
    est_noise_gb = args.max_noise_hours * 0.0576 if args.build_openslr28_noise else 0.0
    max_single_raw_gb = max(
        [p["raw_bytes"] for p in plan] + ([OPENSLR28_APPROX_BYTES] if args.build_openslr28_noise else [0])
    ) / (1024**3)
    summary = {
        "out": str(args.out),
        "free_disk_gib": round(free_gb, 2),
        "current_out_gib": round(cur_gb, 3),
        "min_free_gb_guard": args.min_free_gb,
        "max_feats_gb_guard": args.max_feats_gb,
        "planned_shards": len(plan),
        "build_openslr28_noise": args.build_openslr28_noise,
        "max_transient_single_download_gib": round(max_single_raw_gb, 2),
        "est_persistent_mel_u8_gib": round(est_mel_u8_gb, 2),
        "est_persistent_kd_u8_gib": round(est_kd_gb, 2),
        "est_persistent_noise_f16_gib": round(est_noise_gb, 2),
        "est_persistent_total_gib": round(est_mel_u8_gb + est_kd_gb + est_noise_gb, 2),
        "shards_preview": [{k: v for k, v in p.items() if k != "url"} for p in plan[:25]],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return

    # Install or validate the exact extraction PCA inside args.out/teacher_pca.npz so train_encoder.py reads it.
    pca_sha = None
    if args.pca is not None:
        pca_sha = sha256_file(args.pca)
        dst_pca = args.out / "teacher_pca.npz"
        if dst_pca.exists():
            if sha256_file(dst_pca) != pca_sha:
                raise SystemExit(
                    f"Conflicting teacher_pca.npz already present in {args.out}; "
                    "refusing to mix KD shards quantized with different PCAs."
                )
        else:
            shutil.copyfile(args.pca, dst_pca)

    state_path = args.out / "stream_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {"completed": {}, "hours_by_source": {}}
    # Recompute live hours_by_source from actual index files on resume so external re-screening stays in sync!
    live_hours: dict[str, float] = {}
    for sname_k, info in state.get("completed", {}).items():
        if info.get("split") == "train":
            ip = args.out / f"{info['index_name']}.index.json"
            if ip.is_file():
                live_rows = json.loads(ip.read_text(encoding="utf-8"))
                h_live = sum(r["n"] for r in live_rows) / 360000.0
                info["clips"] = len(live_rows)
                info["hours"] = round(h_live, 3)
                src_k = info["source"]
                live_hours[src_k] = round(live_hours.get(src_k, 0.0) + h_live, 3)
    state["hours_by_source"] = live_hours
    dev_fps = load_dev_8grams(args.dev_indexes)

    def current_dev_fps_digest() -> str:
        return hashlib.sha256("\n".join(sorted(dev_fps)).encode("utf-8")).hexdigest()[:16]

    teacher = GraniteTeacher(args.teacher, device=args.device) if args.teacher else None
    # Stage raw Parquet on the SAME volume as --out so free-space checks apply to the staging volume!
    tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp_shard_", dir=str(args.out)))
    try:
        for item in plan:
            sname = item["shard_name"]
            src = item["source"]
            # Always process/re-screen already-completed shards BEFORE checking target_hours so newly added dev splits
            # screen previously completed train shards and update retained hours accurately.
            if sname not in state["completed"] and item["split"] == "train" and state["hours_by_source"].get(src, 0.0) >= item["target_hours"]:
                continue

            expected_cfg = {
                "source": src,
                "split": item["split"],
                "compact": True,
                "filter_corrupt_chapters": item["filter_corrupt_chapters"],
                "kd_extracted": bool(teacher is not None and item["split"] == "train"),
                "pca_sha256": pca_sha if (teacher is not None and item["split"] == "train") else None,
                "dev_fps_digest": current_dev_fps_digest() if item["split"] == "train" else None,
            }
            if sname in state["completed"]:
                prev = state["completed"][sname]
                prev_cfg = prev.get("config")
                # Allow safe incremental dev-set expansion: if ONLY dev_fps_digest changed on a completed train shard,
                # re-screen that existing shard against current dev_fps and compact KD atomically before skipping!
                if (
                    item["split"] == "train"
                    and isinstance(prev_cfg, dict)
                    and {k: v for k, v in prev_cfg.items() if k != "dev_fps_digest"}
                    == {k: v for k, v in expected_cfg.items() if k != "dev_fps_digest"}
                    and prev_cfg.get("dev_fps_digest") != expected_cfg["dev_fps_digest"]
                ):
                    idx_p = args.out / f"{prev['index_name']}.index.json"
                    rows_old = json.loads(idx_p.read_text(encoding="utf-8"))
                    kept = [r for r in rows_old if not (build_ngram_fingerprints([r.get("text", "")]) & dev_fps)]
                    removed = len(rows_old) - len(kept)
                    if removed > 0:
                        comp = compact_kd_shard_after_filter(args.out, prev["index_name"], kept)
                        if prev.get("kd_extracted") and not comp.get("emptied"):
                            verify_kd_shard(args.out, prev["index_name"], require_full_coverage=True)
                        new_h = sum(r["n"] for r in kept) / 360000.0
                        old_h = float(prev.get("hours", 0.0))
                        prev["clips"] = len(kept)
                        prev["hours"] = round(new_h, 3)
                        prev["leaked_8gram_removed"] = int(prev.get("leaked_8gram_removed", 0)) + removed
                        state["hours_by_source"][src] = round(max(0.0, state["hours_by_source"].get(src, 0.0) - old_h + new_h), 3)
                    prev["config"] = expected_cfg
                    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    print(f"[skip+rescreen] {sname}: removed={removed} new 8-gram overlaps", flush=True)
                    continue
                if prev_cfg != expected_cfg:
                    raise SystemExit(
                        f"Existing completed shard {sname!r} has incompatible preparation settings "
                        f"({prev_cfg} != {expected_cfg}); refusing stale reuse."
                    )
                if item["split"] == "dev":
                    # Make sure skipped dev shard fingerprints are also in dev_fps!
                    dev_rows = json.loads((args.out / f"{prev['index_name']}.index.json").read_text(encoding="utf-8"))
                    dev_fps.update(build_ngram_fingerprints([r.get("text", "") for r in dev_rows]))
                print(f"[skip] already completed shard {sname}", flush=True)
                continue

            # Reserve incoming transient + persistent disk space BEFORE downloading!
            est_h = float(item.get("est_hours", 5.0))
            est_persist_gib = est_h * (0.0288 + (0.02304 if (teacher is not None and item["split"] == "train") else 0.0))
            raw_gib = item["raw_bytes"] / (1024**3)
            free_now = check_free_disk_gb(args.out, args.min_free_gb)
            if free_now - (raw_gib + est_persist_gib) < args.min_free_gb:
                raise SystemExit(
                    f"Disk safety guard (with reservation): {free_now:.2f} GiB free - "
                    f"({raw_gib:.2f} raw + {est_persist_gib:.2f} persist) < --min-free-gb {args.min_free_gb:.2f} GiB"
                )
            out_now = dir_size_gb(args.out)
            if out_now + est_persist_gib > args.max_feats_gb:
                raise SystemExit(
                    f"Disk budget ceiling (with reservation): {out_now:.2f} + {est_persist_gib:.2f} GiB > "
                    f"--max-feats-gb {args.max_feats_gb:.2f} GiB"
                )

            tmp_pq = tmp_dir / f"{sname}.parquet"
            t0 = time.time()
            try:
                print(f"[download] {sname} ({item['raw_bytes']/1e6:.1f} MB, free={free_now:.1f} GiB, feats={out_now:.2f} GiB)...", flush=True)
                got_bytes = download_file(item["url"], tmp_pq)

                cmd = [
                    sys.executable,
                    str(ROOT / "train/prepare.py"),
                    "--parquet", str(tmp_pq),
                    "--out", str(args.out),
                    "--name", sname,
                    "--corpus", src,
                    "--lang", "fr",
                    "--text-col", item["text_col"],
                    "--audio-col", item["audio_col"],
                    "--force-split", item["split"],
                    "--compact",
                    "--min-free-gb", str(args.min_free_gb),
                    "--workers", str(args.workers),
                ]
                if item["filter_corrupt_chapters"]:
                    cmd.append("--filter-corrupt-chapters")
                subprocess.run(cmd, check=True)

                idx_name = f"{sname}-dev" if item["split"] == "dev" else sname
                idx_path = args.out / f"{idx_name}.index.json"
                leaked_removed = 0
                if item["split"] == "dev":
                    # Immediately add newly prepared dev shard fingerprints before any train shard runs!
                    dev_rows = json.loads(idx_path.read_text(encoding="utf-8"))
                    dev_fps.update(build_ngram_fingerprints([r.get("text", "") for r in dev_rows]))
                elif item["split"] == "train":
                    leaked_removed = filter_shard_index_leakage(idx_path, dev_fps)

                kd_rep = None
                if teacher is not None and item["split"] == "train":
                    kd_rep = extract_kd_shard_from_granite(
                        teacher, [tmp_pq], args.out, idx_name, args.pca,
                        min_free_gb=args.min_free_gb, audio_col=item["audio_col"],
                    )
                    verify_kd_shard(args.out, idx_name, require_full_coverage=True)

                rows = json.loads(idx_path.read_text(encoding="utf-8"))
                shard_h = sum(r["n"] for r in rows) / 360000.0
                if item["split"] == "train":
                    state["hours_by_source"][src] = round(state["hours_by_source"].get(src, 0.0) + shard_h, 3)
                state["completed"][sname] = {
                    "source": src,
                    "split": item["split"],
                    "index_name": idx_name,
                    "clips": len(rows),
                    "hours": round(shard_h, 3),
                    "raw_bytes_streamed_and_deleted": got_bytes,
                    "leaked_8gram_removed": leaked_removed,
                    "kd_extracted": kd_rep is not None,
                    "config": expected_cfg,
                    "elapsed_s": round(time.time() - t0, 1),
                    "out_dir_gib_after": round(dir_size_gb(args.out), 3),
                }
                state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(f"[done] {sname}: {len(rows)} clips ({shard_h:.2f}h), leaked_removed={leaked_removed}, feats={dir_size_gb(args.out):.2f} GiB", flush=True)
            finally:
                # ALWAYS delete raw Parquet immediately so raw audio never accumulates on disk!
                tmp_pq.unlink(missing_ok=True)
    finally:
        if teacher is not None:
            teacher.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    for src_key, target_h in train_requests:
        if target_h > 0:
            got_h = state["hours_by_source"].get(src_key, 0.0)
            if got_h < target_h:
                print(f"[warn] {src_key} shortfall: accepted {got_h:.2f}h < requested {target_h:.2f}h", file=sys.stderr, flush=True)

    # Include ALL train shards present in args.out (including Common Voice shards added by stream_prepare_cv.py).
    train_shards = sorted(
        p.name[: -len(".index.json")]
        for p in args.out.glob("*.index.json")
        if not p.name.endswith(("-dev.index.json", "-test.index.json"))
    )
    if train_shards:
        compute_combined_stats(args.out, train_shards)
        print(f"[stats] wrote combined stats.json over {len(train_shards)} train shards; total feats={dir_size_gb(args.out):.2f} GiB", flush=True)

    if args.build_openslr28_noise:
        build_openslr28_noise_bank(
            args.out, max_hours=args.max_noise_hours, min_free_gb=args.min_free_gb, max_feats_gb=args.max_feats_gb
        )


if __name__ == "__main__":
    main()
