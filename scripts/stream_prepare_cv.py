#!/usr/bin/env python3
"""Disk-safe streaming ingestor for Mozilla Common Voice FR (.tar.gz / .tar / extracted directory).

Guarantees:
  - ZERO extraction of MP3 files to disk (reads selected MP3 bytes in memory via Python `tarfile` + `soundfile`).
  - HARD REFUSAL of `test.tsv` (never mounts or trains on sealed test split).
  - Enforces strict speaker disjointness (`client_id`) between `cv_fr-dev` and `cv_fr_sNN` train shards.
  - Screens 8-gram overlap against ALL dev indexes (external + newly built `cv_fr-dev`) before finalizing train shards.
  - Streams compact `.mel.u8` (28.8 MB/h) + optional Granite 5.0 KD `.t8.u8`/`.t16.u8` (23.0 MB/h) in ~20h chunks,
    verifying every shard via `verify_kd_shard(..., require_full_coverage=True)` and enforcing `--min-free-gb` / `--max-feats-gb`.

Usage:
  .venv/bin/python scripts/stream_prepare_cv.py \
      --archive /path/to/cv-corpus-XX.0-fr.tar.gz \
      --out feats/s2_fr \
      --train-hours 80 --dev-hours 6 \
      --dev-indexes feats/pilot/mlsdev-dev.index.json feats/pilot/fleursval-dev.index.json \
                    feats/s2_fr/voxpopuli_dev_00-dev.index.json \
      --teacher data/teachers/granite5 --pca feats/s2_fr/teacher_pca.npz \
      --min-free-gb 150 --max-feats-gb 12
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter
import gzip
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from tiny_eco.features import N_MELS, SAMPLE_RATE, log_mel, mel_from_u8, mel_to_u8
from tiny_eco.partitions import build_ngram_fingerprints
from tiny_eco.text_fr import CONTRACT_VERSION, normalise_fr
from extract_granite_kd import (
    GraniteTeacher,
    KD_LAYERS,
    SATURATION_THRESHOLD,
    atomic_write_text,
    check_free_disk_gb,
    compact_kd_shard_after_filter,
    quantize_layer,
    sha256_file,
    verify_kd_shard,
)

csv.field_size_limit(10 * 1024 * 1024)


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink()) / (1024**3)


def decode_audio_bytes_16k(blob: bytes) -> np.ndarray:
    wave, sr = sf.read(io.BytesIO(blob), dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        wave = resample_poly(wave, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return wave


def _parse_tsv_bytes(raw: bytes) -> list[dict[str, str]]:
    text = raw.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    return list(reader)


def _find_tsv_files_in_dir(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name in ("train.tsv", "dev.tsv", "clip_durations.tsv", "validated.tsv"):
        hits = sorted(root.rglob(name))
        if hits:
            found[name] = hits[0]
    return found


def _extract_tsvs_from_tar(archive: Path, *, include_sealed_test: bool = False) -> tuple[dict[str, list[dict[str, str]]], str]:
    """O(1)-RAM streaming scan reading ONLY metadata .tsv files (never extracting .mp3 audio to disk)."""
    wanted = {"train.tsv", "dev.tsv", "clip_durations.tsv"} | ({"test.tsv"} if include_sealed_test else set())
    tsvs: dict[str, list[dict[str, str]]] = {}
    clip_prefix = ""
    mode = "r|gz" if str(archive).endswith((".gz", ".tgz")) else "r|"
    with tarfile.open(archive, mode) as tf:
        for member in tf:
            if not member.isfile():
                continue
            bn = os.path.basename(member.name)
            if bn == "test.tsv" and not include_sealed_test:
                continue  # Sealed test split: never touch in routine preparation.
            if bn in wanted and bn not in tsvs:
                f = tf.extractfile(member)
                if f is not None:
                    tsvs[bn] = _parse_tsv_bytes(f.read())
                    if bn == "train.tsv":
                        clip_prefix = os.path.dirname(member.name)
    return tsvs, clip_prefix


def _load_metadata(source: Path, *, tsv_dir: Path | None = None, include_sealed_test: bool = False) -> tuple[dict[str, list[dict[str, str]]], Path | None]:
    wanted = ("train.tsv", "dev.tsv", "clip_durations.tsv") + (("test.tsv",) if include_sealed_test else ())
    if tsv_dir is not None:
        tsvs = {}
        for name in wanted:
            p = tsv_dir / name
            if p.is_file():
                tsvs[name] = _parse_tsv_bytes(p.read_bytes())
        clips_dir = (source / "clips") if (source.is_dir() and (source / "clips").is_dir()) else None
        return tsvs, clips_dir
    if source.is_dir():
        paths = _find_tsv_files_in_dir(source)
        if include_sealed_test:
            hits = sorted(source.rglob("test.tsv"))
            if hits:
                paths["test.tsv"] = hits[0]
        tsvs = {k: _parse_tsv_bytes(p.read_bytes()) for k, p in paths.items() if k in wanted}
        clips_dir = None
        if "train.tsv" in paths:
            cand = paths["train.tsv"].parent / "clips"
            if cand.is_dir():
                clips_dir = cand
        return tsvs, clips_dir
    tsvs, _ = _extract_tsvs_from_tar(source, include_sealed_test=include_sealed_test)
    return tsvs, None


def _is_non_france_accent(accent: str) -> bool:
    a = accent.lower().strip()
    if not a or a == "unknown":
        return False
    # Common Voice FR accent strings: "Français de France", "Français du Canada", "Français de Suisse", etc.
    if "france" in a and not any(k in a for k in ("canada", "québec", "quebec", "suisse", "belgique", "afrique", "algér", "maroc", "tunis", "maghreb", "antilles", "réunion", "sénégal", "cameroun", "côte", "congo", "haïti", "luxembourg")):
        return False
    return True


def _select_rows(
    rows: list[dict[str, str]],
    durations_ms: dict[str, float],
    *,
    target_hours: float,
    seed: int,
    exclude_clients: set[str],
    dev_fps: set[str],
    exclude_ids: set[str] | None = None,
    est_clip_s: float = 4.8,
    accent_boost: bool = False,
    return_all_clean_texts: bool = False,
) -> tuple[dict[str, dict], dict, list[str]]:
    """Normalize text (`fr-v1`), enforce speaker & 8-gram isolation, and sample target_hours deterministically."""
    rng = random.Random(seed)
    candidates = []
    all_clean_texts: list[str] = []
    stats = Counter()
    accent_counts = Counter()
    excl = exclude_ids or set()

    for r in rows:
        stats["total"] += 1
        path_key = os.path.basename((r.get("path") or "").strip())
        if not path_key:
            stats["rejected_missing_path"] += 1
            continue
        clip_id = Path(path_key).stem
        if clip_id in excl:
            stats["rejected_already_extracted"] += 1
            continue
        client_id = (r.get("client_id") or "").strip()
        if client_id and client_id in exclude_clients:
            stats["rejected_speaker_overlap"] += 1
            continue
        raw_text = r.get("sentence") or ""
        res = normalise_fr(raw_text)
        if res.status != "OK":
            stats[f"rejected_{res.reason or 'normalise'}"] += 1
            continue
        if dev_fps and (build_ngram_fingerprints([res.acoustic]) & dev_fps):
            stats["rejected_dev_8gram_overlap"] += 1
            continue
        if return_all_clean_texts:
            all_clean_texts.append(res.acoustic)
        dur_s = durations_ms.get(path_key, est_clip_s * 1000.0) / 1000.0
        if dur_s < 0.15 or dur_s > 30.0:
            stats["rejected_duration_bounds"] += 1
            continue
        accent = (r.get("accents") or r.get("accent") or "unknown").strip() or "unknown"
        candidates.append({
            "clip": path_key,
            "id": Path(path_key).stem,
            "client_id": client_id,
            "text": res.acoustic,
            "orth": res.orth,
            "raw": raw_text,
            "accent": accent,
            "est_s": dur_s,
        })

    if accent_boost:
        # Prioritize non-France Francophone accents (QC/CH/BE/Africa/Maghreb), then fill remaining budget with shuffled France/other!
        non_fr = [c for c in candidates if _is_non_france_accent(c["accent"])]
        rest = [c for c in candidates if not _is_non_france_accent(c["accent"])]
        rng.shuffle(non_fr)
        rng.shuffle(rest)
        ordered = non_fr + rest
    else:
        rng.shuffle(candidates)
        ordered = candidates

    selected: dict[str, dict] = {}
    est_hours = 0.0
    budget_h = target_hours * 1.05
    for c in ordered:
        if target_hours > 0 and est_hours >= budget_h and selected:
            break
        selected[c["clip"]] = c
        est_hours += c["est_s"] / 3600.0
        accent_counts[c["accent"]] += 1

    stats["selected_candidates"] = len(selected)
    return selected, {
        "counts": dict(stats),
        "est_selected_hours": round(est_hours, 3),
        "accents_top15": dict(accent_counts.most_common(15)),
    }, all_clean_texts


def _iter_selected_audio(source: Path, clips_dir: Path | None, wanted_clips: set[str]):
    if clips_dir is not None:
        for clip in sorted(wanted_clips):
            p = clips_dir / clip
            if p.is_file():
                yield clip, p.read_bytes()
        return

    remaining = set(wanted_clips)
    is_gz = str(source).endswith((".gz", ".tgz"))
    if is_gz and shutil.which("gzip"):
        # Use native C gzip on a separate core feeding Python's streaming tar reader (2-3x faster, O(1) RAM).
        proc = subprocess.Popen(["gzip", "-dc", str(source)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                for member in tf:
                    if not remaining:
                        break
                    if not member.isfile():
                        continue
                    bn = os.path.basename(member.name)
                    if bn in remaining:
                        f = tf.extractfile(member)
                        if f is not None:
                            remaining.discard(bn)
                            yield bn, f.read()
        finally:
            if proc.stdout:
                proc.stdout.close()
            proc.terminate()
            proc.wait()
        return

    mode = "r|gz" if is_gz else "r|"
    with tarfile.open(source, mode) as tf:
        for member in tf:
            if not remaining:
                break
            if not member.isfile():
                continue
            bn = os.path.basename(member.name)
            if bn in remaining:
                f = tf.extractfile(member)
                if f is not None:
                    remaining.discard(bn)
                    yield bn, f.read()


class _ShardWriter:
    """Streams `.mel.u8` + optional `.t8.u8`/`.t16.u8` into atomic temp files and commits verified shards."""

    def __init__(self, out_dir: Path, name: str, *, split: str, teacher: GraniteTeacher | None, pca_path: Path | None):
        self.out_dir = out_dir
        self.name = name
        self.split = split
        self.idx_name = f"{name}-dev" if split == "dev" else (f"{name}-test" if split == "test" else name)
        self.teacher = teacher if split == "train" else None
        self.pca = np.load(pca_path) if (self.teacher is not None and pca_path is not None) else None
        self.pca_path = pca_path
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.mel_tmp = out_dir / f"{self.idx_name}.mel.u8.tmp"
        self.mel_f = self.mel_tmp.open("wb")
        self.kd_tmps = {}
        self.kd_fs = {}
        self.sat = {}
        if self.teacher is not None:
            for layer in self.teacher.layers:
                p = out_dir / f"{self.idx_name}.t{layer}.u8.tmp"
                self.kd_tmps[layer] = p
                self.kd_fs[layer] = p.open("wb")
                self.sat[layer] = {"at_0": 0, "at_255": 0, "total": 0}
        self.index: list[dict] = []
        self.provenance: list[dict] = []
        self.mel_off = 0
        self.kd_off = 0
        self._finalized = False

    @property
    def hours(self) -> float:
        return self.mel_off / 360000.0

    def add_clip(self, meta: dict, wave_16k: np.ndarray, audio_sha256: str) -> bool:
        mel = log_mel(wave_16k).astype(np.float16)
        n = int(len(mel))
        if n < 8:
            return False
        rec = {"id": meta["id"], "speed": 1.0, "off": self.mel_off, "n": n, "text": meta["text"]}
        if self.teacher is not None:
            states = self.teacher.extract_wave(wave_16k)
            max_tn = n // 8
            tn = min(max_tn, *(int(states[l].shape[0]) for l in self.teacher.layers))
            if tn <= 0:
                return False
            for layer in self.teacher.layers:
                q, st = quantize_layer(
                    states[layer][:tn],
                    self.pca[f"mean{layer}"],
                    self.pca[f"components{layer}"],
                    self.pca[f"scale{layer}"],
                )
                self.kd_fs[layer].write(q.tobytes())
                self.sat[layer]["at_0"] += st["at_0"]
                self.sat[layer]["at_255"] += st["at_255"]
                self.sat[layer]["total"] += int(q.size)
            rec["toff"] = self.kd_off
            rec["tn"] = tn
            self.kd_off += tn

        self.mel_f.write(mel_to_u8(mel).tobytes())
        self.mel_off += n
        self.index.append(rec)
        self.provenance.append({
            "id": meta["id"],
            "corpus": "common_voice_fr",
            "split": self.split,
            "speaker_id": meta["client_id"],
            "accent": meta["accent"],
            "audio_sha256": audio_sha256,
            "duration_ms": int(round(1000.0 * len(wave_16k) / SAMPLE_RATE)),
            "normalizer": CONTRACT_VERSION,
            "orth": meta["orth"],
        })
        return True

    def abort(self) -> None:
        if self._finalized:
            return
        if not self.mel_f.closed:
            self.mel_f.close()
        self.mel_tmp.unlink(missing_ok=True)
        for layer, fh in self.kd_fs.items():
            if not fh.closed:
                fh.close()
            self.kd_tmps[layer].unlink(missing_ok=True)

    def finalize(self) -> dict:
        self.mel_f.close()
        for fh in self.kd_fs.values():
            fh.close()

        sat_report = {}
        if self.teacher is not None:
            for layer in self.teacher.layers:
                st = self.sat[layer]
                rate = (st["at_0"] + st["at_255"]) / max(1, st["total"])
                sat_report[str(layer)] = round(rate, 6)
                if rate > SATURATION_THRESHOLD:
                    self.abort()
                    raise ValueError(f"{self.idx_name} layer {layer} saturation {rate:.4%} > {SATURATION_THRESHOLD:.2%}")

        mel_final = self.out_dir / f"{self.idx_name}.mel.u8"
        if (self.out_dir / f"{self.idx_name}.mel.f16").exists():
            self.abort()
            raise SystemExit(f"Ambiguous mel format: {self.idx_name}.mel.f16 already exists")
        os.replace(self.mel_tmp, mel_final)
        for layer, tmp_p in self.kd_tmps.items():
            os.replace(tmp_p, self.out_dir / f"{self.idx_name}.t{layer}.u8")
        atomic_write_text(self.out_dir / f"{self.idx_name}.index.json", json.dumps(self.index, ensure_ascii=False))
        prov_path = self.out_dir / f"{self.idx_name}.provenance.jsonl"
        atomic_write_text(prov_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.provenance))
        self._finalized = True

        kd_ver = None
        if self.teacher is not None:
            kd_ver = verify_kd_shard(self.out_dir, self.idx_name, require_full_coverage=True)

        return {
            "index_name": self.idx_name,
            "split": self.split,
            "clips": len(self.index),
            "hours": round(self.hours, 3),
            "kd_extracted": self.teacher is not None,
            "saturation": sat_report,
            "kd_verified": bool(kd_ver and kd_ver["ok"]) if kd_ver else False,
            "out_dir_gib_after": round(dir_size_gb(self.out_dir), 3),
        }


def compute_combined_stats_all(out_dir: Path) -> Path:
    """Recompute exact training mean/std across all train shards in `out_dir` (excluding *-dev and noise)."""
    total = np.zeros(N_MELS, dtype=np.float64)
    total_sq = np.zeros(N_MELS, dtype=np.float64)
    count = 0
    shards = []
    for idx_p in sorted(out_dir.glob("*.index.json")):
        name = idx_p.name[: -len(".index.json")]
        if name.endswith("-dev") or name.endswith("-test"):
            continue
        items = json.loads(idx_p.read_text(encoding="utf-8"))
        if not items:
            continue
        u8_p = out_dir / f"{name}.mel.u8"
        f16_p = out_dir / f"{name}.mel.f16"
        compact = u8_p.is_file()
        if not compact and not f16_p.is_file():
            continue
        arr = np.memmap(u8_p if compact else f16_p, dtype=np.uint8 if compact else np.float16, mode="r").reshape(-1, N_MELS)
        for it in items:
            part = arr[it["off"] : it["off"] + it["n"]]
            m = (mel_from_u8(part) if compact else part).astype(np.float64)
            total += m.sum(axis=0)
            total_sq += (m**2).sum(axis=0)
            count += len(m)
        shards.append(name)
    if count == 0:
        raise ValueError("No training frames found to compute stats.json")
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 1e-8))
    stats_path = out_dir / "stats.json"
    atomic_write_text(stats_path, json.dumps({"mean": mean.tolist(), "std": std.tolist()}))
    return stats_path


def main():
    ap = argparse.ArgumentParser(description="Disk-safe streaming Common Voice FR (.tar.gz / dir) ingestor.")
    ap.add_argument("--archive", required=True, type=Path, help="Path to Common Voice FR .tar.gz/.tar or extracted folder")
    ap.add_argument("--tsv-dir", type=Path, default=None, help="Pre-extracted TSV directory to avoid scanning the .tar.gz twice")
    ap.add_argument("--out", required=True, type=Path, help="Output features directory (e.g. feats/s2_fr)")
    ap.add_argument("--sealed-test-out", type=Path, default=None, help="Optional strictly isolated directory for sealed test.tsv extraction (never mounted in train/dev)")
    ap.add_argument("--export-train-text", type=Path, default=None, help="Optional .txt.gz output saving ALL clean fr-v1 train.tsv lines for LM/lexicon")
    ap.add_argument("--train-hours", type=float, default=80.0, help="Target unique Common Voice FR train hours")
    ap.add_argument("--dev-hours", type=float, default=6.0, help="Target unique Common Voice FR dev hours (0 skips dev extraction)")
    ap.add_argument("--test-hours", type=float, default=6.0, help="Cap sealed test hours when --sealed-test-out is provided (0 = full test.tsv)")
    ap.add_argument("--shard-hours", type=float, default=20.0, help="Max hours per train shard (cv_fr_s00, s01, ...)")
    ap.add_argument("--start-shard-idx", type=int, default=0, help="Starting shard index (e.g. 4 for cv_fr_s04..s19 S3 continuation)")
    ap.add_argument("--exclude-clip-indexes", nargs="*", type=Path, default=[], help="Existing .index.json files whose clip IDs must be excluded (zero overlap)")
    ap.add_argument("--skip-stats", action="store_true", help="Skip recomputing stats.json at the end (e.g. S3 reserve folder)")
    ap.add_argument("--accent-boost", action="store_true", help="Prioritize non-France Francophone accents (QC/CH/BE/Africa/Maghreb)")
    ap.add_argument("--dev-indexes", nargs="*", type=Path, default=[], help="Existing dev .index.json files for 8-gram screening")
    ap.add_argument("--teacher", type=Path, default=None, help="Local Granite 5.0 dir for on-the-fly KD extraction")
    ap.add_argument("--pca", type=Path, default=None, help="Pinned French teacher_pca.npz")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-free-gb", type=float, default=150.0)
    ap.add_argument("--max-feats-gb", type=float, default=12.0)
    ap.add_argument("--overwrite", action="store_true", help="Explicitly permit replacing existing CV shards (cleans stale KD/mel files first)")
    ap.add_argument("--dry-run", action="store_true", help="Inspect TSV metadata & accent breakdown without decoding audio")
    args = ap.parse_args()

    if not args.archive.exists():
        raise SystemExit(f"Archive/directory not found: {args.archive}")
    if (args.teacher is None) != (args.pca is None):
        raise SystemExit("--teacher and --pca must be provided together (or both omitted)")
    if args.sealed_test_out is not None and args.sealed_test_out.resolve() == args.out.resolve():
        raise SystemExit("--sealed-test-out must be strictly separate from --out")

    args.out.mkdir(parents=True, exist_ok=True)
    free_gb = check_free_disk_gb(args.out, args.min_free_gb)
    cur_gb = dir_size_gb(args.out)

    est_persist_gb = args.dev_hours * 0.0288 + args.train_hours * (0.0288 + (0.02304 if args.teacher else 0.0))
    if free_gb - est_persist_gb < args.min_free_gb:
        raise SystemExit(f"Disk safety guard: {free_gb:.2f} - {est_persist_gb:.2f} < {args.min_free_gb:.2f} GiB")
    if cur_gb + est_persist_gb > args.max_feats_gb:
        raise SystemExit(f"Disk ceiling guard: {cur_gb:.2f} + {est_persist_gb:.2f} > {args.max_feats_gb:.2f} GiB")

    t0 = time.time()
    tsvs, clips_dir = _load_metadata(args.archive, tsv_dir=args.tsv_dir, include_sealed_test=args.sealed_test_out is not None)
    if "train.tsv" not in tsvs or "dev.tsv" not in tsvs:
        raise SystemExit(f"Could not find train.tsv and dev.tsv inside {args.tsv_dir or args.archive}; found {sorted(tsvs)}")
    if args.sealed_test_out is not None and "test.tsv" not in tsvs:
        raise SystemExit(f"--sealed-test-out requested, but test.tsv was not found in {args.tsv_dir or args.archive}")

    durations_ms: dict[str, float] = {}
    for row in tsvs.get("clip_durations.tsv", []):
        k = os.path.basename((row.get("clip") or "").strip())
        if k and row.get("duration[ms]"):
            try:
                durations_ms[k] = float(row["duration[ms]"])
            except ValueError:
                pass

    # Load external dev 8-grams first
    dev_fps: set[str] = set()
    for p in args.dev_indexes:
        if not p.is_file():
            raise FileNotFoundError(f"Dev index not found: {p}")
        rows = json.loads(p.read_text(encoding="utf-8"))
        dev_fps.update(build_ngram_fingerprints([r.get("text", "") for r in rows]))

    # Load clip IDs to exclude (e.g. already-extracted S2 shards so S3 continuation has ZERO duplicate clips)
    exclude_ids: set[str] = set()
    for p in args.exclude_clip_indexes:
        if not p.is_file():
            raise FileNotFoundError(f"Exclude index not found: {p}")
        for r in json.loads(p.read_text(encoding="utf-8")):
            if r.get("id"):
                exclude_ids.add(str(r["id"]))

    # Always exclude ALL official dev.tsv speakers (and test.tsv speakers if present) from train!
    all_dev_clients = {(r.get("client_id") or "").strip() for r in tsvs["dev.tsv"] if (r.get("client_id") or "").strip()}
    if args.dev_hours > 0:
        dev_selected, dev_meta, _ = _select_rows(
            tsvs["dev.tsv"], durations_ms, target_hours=args.dev_hours, seed=args.seed,
            exclude_clients=set(), dev_fps=set(), exclude_ids=exclude_ids, accent_boost=args.accent_boost,
        )
        dev_fps.update(build_ngram_fingerprints([m["text"] for m in dev_selected.values()]))
    else:
        dev_selected, dev_meta = {}, {"counts": {"skipped": True}, "est_selected_hours": 0.0, "accents_top15": {}}
    dev_clients = all_dev_clients | {m["client_id"] for m in dev_selected.values() if m["client_id"]}

    test_selected: dict[str, dict] = {}
    test_clients: set[str] = set()
    test_meta_counts = None
    if args.sealed_test_out is not None and "test.tsv" in tsvs:
        test_selected, t_meta, _ = _select_rows(
            tsvs["test.tsv"], durations_ms, target_hours=args.test_hours, seed=args.seed + 2,
            exclude_clients=dev_clients, dev_fps=set(), exclude_ids=exclude_ids, accent_boost=False,
        )
        test_clients = {m["client_id"] for m in test_selected.values() if m["client_id"]}
        test_meta_counts = {"clips_planned": len(test_selected), "est_hours": t_meta["est_selected_hours"]}

    train_selected, train_meta, all_clean_train_texts = _select_rows(
        tsvs["train.tsv"], durations_ms, target_hours=args.train_hours, seed=args.seed + 1,
        exclude_clients=(dev_clients | test_clients), dev_fps=dev_fps, exclude_ids=exclude_ids,
        accent_boost=args.accent_boost, return_all_clean_texts=args.export_train_text is not None,
    )

    plan_summary = {
        "archive": str(args.archive),
        "out": str(args.out),
        "free_disk_gib": round(free_gb, 2),
        "current_out_gib": round(cur_gb, 3),
        "est_persistent_add_gib": round(est_persist_gb, 2),
        "accent_boost": args.accent_boost,
        "dev_plan": dev_meta,
        "train_plan": train_meta,
        "sealed_test_plan": test_meta_counts,
        "speaker_disjoint_verified": len((dev_clients | test_clients) & {m["client_id"] for m in train_selected.values()}) == 0,
        "metadata_scan_s": round(time.time() - t0, 1),
    }
    print(json.dumps(plan_summary, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return

    # P1 guard: refuse silently overwriting existing CV shards unless --overwrite is explicitly set.
    planned_n_train_shards = max(1, int(np.ceil(args.train_hours / max(1e-3, args.shard_hours))) + 1)
    target_checks: list[tuple[Path, str]] = []
    if dev_selected:
        target_checks.append((args.out, "cv_fr_dev-dev"))
    if test_selected and args.sealed_test_out is not None:
        target_checks.append((args.sealed_test_out, "cv_fr_test-test"))
    if train_selected:
        for i in range(args.start_shard_idx, args.start_shard_idx + planned_n_train_shards):
            target_checks.append((args.out, f"cv_fr_s{i:02d}"))
    existing_conflicts = []
    for base_d, idx_n in target_checks:
        for suf in (".index.json", ".mel.u8", ".mel.f16", ".t8.u8", ".t16.u8"):
            p = base_d / f"{idx_n}{suf}"
            if p.exists():
                existing_conflicts.append(p)
    if existing_conflicts:
        if not args.overwrite:
            raise SystemExit(
                f"Refusing to overwrite {len(existing_conflicts)} existing CV shard file(s) "
                f"(e.g. {existing_conflicts[0]}); pass --overwrite or a new --start-shard-idx."
            )
        for p in existing_conflicts:
            p.unlink(missing_ok=True)

    if args.export_train_text is not None and all_clean_train_texts:
        args.export_train_text.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.export_train_text, "wt", encoding="utf-8", compresslevel=6) as tf_out:
            for ln in all_clean_train_texts:
                tf_out.write(ln + "\n")
        print(f"[text] exported {len(all_clean_train_texts)} clean CC0 FR train lines -> {args.export_train_text}", flush=True)

    # Validate PCA consistency inside --out
    if args.pca is not None:
        pca_sha = sha256_file(args.pca)
        dst_pca = args.out / "teacher_pca.npz"
        if dst_pca.exists():
            if sha256_file(dst_pca) != pca_sha:
                raise SystemExit("Conflicting teacher_pca.npz in --out; refusing to mix KD PCAs.")
        else:
            shutil.copyfile(args.pca, dst_pca)

    teacher = GraniteTeacher(args.teacher, device=args.device) if args.teacher else None
    dev_writer = _ShardWriter(args.out, "cv_fr_dev", split="dev", teacher=None, pca_path=None) if dev_selected else None
    test_writer = _ShardWriter(args.sealed_test_out, "cv_fr_test", split="test", teacher=None, pca_path=None) if test_selected else None
    shard_idx = args.start_shard_idx
    train_writer = _ShardWriter(args.out, f"cv_fr_s{shard_idx:02d}", split="train", teacher=teacher, pca_path=args.pca)
    completed_shards: list[dict] = []
    decode_errors = 0
    train_hours_done = 0.0
    dev_hours_done = 0.0
    test_hours_done = 0.0
    clips_processed = 0

    wanted_all = set(dev_selected) | set(train_selected) | set(test_selected)
    try:
        for clip_name, blob in _iter_selected_audio(args.archive, clips_dir, wanted_all):
            is_dev = clip_name in dev_selected
            is_test = (not is_dev) and (clip_name in test_selected)
            is_train = (not is_dev) and (not is_test)
            if is_dev and dev_hours_done >= args.dev_hours:
                continue
            if is_test and args.test_hours > 0 and test_hours_done >= args.test_hours:
                continue
            if is_train and train_hours_done >= args.train_hours:
                continue
            test_done = (not test_selected) or (args.test_hours > 0 and test_hours_done >= args.test_hours)
            dev_done = (not dev_selected) or (dev_hours_done >= args.dev_hours)
            if dev_done and train_hours_done >= args.train_hours and test_done:
                break

            try:
                wave = decode_audio_bytes_16k(blob)
            except Exception:
                decode_errors += 1
                continue

            sha = hashlib.sha256(blob).hexdigest()
            if is_dev and dev_writer is not None:
                if dev_writer.add_clip(dev_selected[clip_name], wave, sha):
                    dev_hours_done = dev_writer.hours
                    clips_processed += 1
            elif is_test and test_writer is not None:
                if test_writer.add_clip(test_selected[clip_name], wave, sha):
                    test_hours_done = test_writer.hours
                    clips_processed += 1
            else:
                if train_writer.add_clip(train_selected[clip_name], wave, sha):
                    clips_processed += 1
                    train_hours_done = sum(s["hours"] for s in completed_shards if s["split"] == "train") + train_writer.hours
                    if train_writer.hours >= args.shard_hours and train_hours_done < args.train_hours:
                        check_free_disk_gb(args.out, args.min_free_gb)
                        rep = train_writer.finalize()
                        completed_shards.append(rep)
                        print(f"[done] {rep}", flush=True)
                        shard_idx += 1
                        train_writer = _ShardWriter(args.out, f"cv_fr_s{shard_idx:02d}", split="train", teacher=teacher, pca_path=args.pca)
            if clips_processed > 0 and clips_processed % 500 == 0:
                print(f"[cv] clips={clips_processed} dev={dev_hours_done:.2f}h train={train_hours_done:.2f}h test={test_hours_done:.2f}h ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)

        if dev_writer is not None:
            if dev_writer.index:
                completed_shards.insert(0, dev_writer.finalize())
            else:
                dev_writer.abort()
        if test_writer is not None:
            if test_writer.index:
                completed_shards.append(test_writer.finalize())
            else:
                test_writer.abort()
        if train_writer.index:
            completed_shards.append(train_writer.finalize())
        else:
            train_writer.abort()
    except Exception:
        if dev_writer is not None:
            dev_writer.abort()
        if test_writer is not None:
            test_writer.abort()
        train_writer.abort()
        raise
    finally:
        if teacher is not None:
            teacher.close()

    # Screen any pre-existing non-CV train shards in args.out against newly created cv_fr_dev 8-grams!
    existing_screened = {}
    cv_dev_idx = args.out / "cv_fr_dev-dev.index.json"
    if cv_dev_idx.is_file():
        cv_dev_rows = json.loads(cv_dev_idx.read_text(encoding="utf-8"))
        cv_dev_fps = build_ngram_fingerprints([r.get("text", "") for r in cv_dev_rows])
        s2_state_path = args.out / "stream_state.json"
        s2_state = json.loads(s2_state_path.read_text(encoding="utf-8")) if s2_state_path.is_file() else None
        s2_state_dirty = False
        for idx_p in sorted(args.out.glob("*.index.json")):
            sname = idx_p.name[: -len(".index.json")]
            if sname.endswith(("-dev", "-test")) or sname.startswith("cv_fr_"):
                continue
            rows = json.loads(idx_p.read_text(encoding="utf-8"))
            kept = [r for r in rows if not (build_ngram_fingerprints([r.get("text", "")]) & cv_dev_fps)]
            removed = len(rows) - len(kept)
            if removed > 0:
                comp = compact_kd_shard_after_filter(args.out, sname, kept)
                if (args.out / f"{sname}.t8.u8").is_file() and not comp.get("emptied"):
                    verify_kd_shard(args.out, sname, require_full_coverage=True)
                existing_screened[sname] = removed
                if s2_state is not None and sname in s2_state.get("completed", {}):
                    entry = s2_state["completed"][sname]
                    old_h = float(entry.get("hours", 0.0))
                    new_h = sum(r["n"] for r in kept) / 360000.0
                    entry["clips"] = len(kept)
                    entry["hours"] = round(new_h, 3)
                    entry["leaked_8gram_removed"] = int(entry.get("leaked_8gram_removed", 0)) + removed
                    src_k = entry.get("source")
                    if src_k:
                        s2_state["hours_by_source"][src_k] = round(max(0.0, s2_state["hours_by_source"].get(src_k, 0.0) - old_h + new_h), 3)
                    s2_state_dirty = True
        if s2_state_dirty and s2_state is not None:
            atomic_write_text(s2_state_path, json.dumps(s2_state, ensure_ascii=False, indent=2) + "\n")

    if not args.skip_stats:
        compute_combined_stats_all(args.out)
    report = {
        **plan_summary,
        "decode_errors": decode_errors,
        "existing_shards_screened_against_cv_dev": existing_screened,
        "completed_shards": completed_shards,
        "total_dev_hours": round(dev_hours_done, 3),
        "total_train_hours": round(train_hours_done, 3),
        "elapsed_total_s": round(time.time() - t0, 1),
    }
    atomic_write_text(args.out / "cv_fr.prepare_report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
