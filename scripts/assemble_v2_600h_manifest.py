#!/usr/bin/env python3
"""Assemble Phase 3 audited 600h common corpus (`feats/v2_600h/`) using zero-byte symlinks.

Combines:
  - S2 200h (4 domains: CV28 80h, MLS 63h, VoxPopuli 52h, VibraVox 4.2h + 6 dev sets + noise bank)
  - S3 reserve CV28 320h (`feats/s3_cv_fr/cv_fr_s04..s19`)
  - Audited YODAS-Granary 80h (`feats/v2_yodas_fr/yodas_fr_s00..s03`, Granite consensus CER <= 5%)
Verifies every train shard has `.mel.u8` + `.t8.mvq` + `.t16.mvq` + `.index.json`, checks zero
8-gram overlap with ALL dev splits and sealed test (fingerprints only), and writes
`reports/v2_phase3/corpus_600h_manifest.json` with full provenance & license audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tiny_eco.mvq_kd import MVQ_STAGES
from tiny_eco.partitions import build_ngram_fingerprints


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def link_rel(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", type=Path, default=Path("feats/s2_fr"))
    ap.add_argument("--s3-cv", type=Path, default=Path("feats/s3_cv_fr"))
    ap.add_argument("--yodas", type=Path, default=Path("feats/v2_yodas_fr"))
    ap.add_argument("--yodas-shards", nargs="*", default=["yodas_fr_s00", "yodas_fr_s01", "yodas_fr_s02", "yodas_fr_s03"],
                    help="Explicit YODAS shards to include (default: first 80h s00..s03 for Phase 4 600h)")
    ap.add_argument("--sealed", type=Path, default=Path("feats/sealed_test_fr"))
    ap.add_argument("--min-hours", type=float, default=590.0)
    ap.add_argument("--out", type=Path, default=Path("feats/v2_600h"))
    ap.add_argument("--report", type=Path, default=Path("reports/v2_phase3/corpus_600h_manifest.json"))
    args = ap.parse_args()

    t0 = time.time()
    for label, req_dir in (("s2", args.s2), ("s3-cv", args.s3_cv), ("yodas", args.yodas), ("sealed", args.sealed)):
        if not req_dir.is_dir():
            raise SystemExit(f"Required input directory --{label} missing: {req_dir}")
    args.out.mkdir(parents=True, exist_ok=True)

    # Verify shared PCA and MVQ codebooks exist and hash-bind them
    pca_path = args.s2 / "teacher_pca.npz"
    mvq_path = args.s2 / "mvq_codebooks.npz"
    if not pca_path.is_file() or not mvq_path.is_file():
        raise SystemExit(f"Missing teacher_pca.npz or mvq_codebooks.npz in {args.s2}")
    pca_sha = sha256_file(pca_path)
    mvq_sha = sha256_file(mvq_path)
    import numpy as np
    mvq_stages = int(np.load(mvq_path)["stages"])
    if mvq_stages != MVQ_STAGES:
        raise SystemExit(f"Unexpected MVQ stages {mvq_stages} != {MVQ_STAGES}")
    if (args.s3_cv / "teacher_pca.npz").is_file() and sha256_file(args.s3_cv / "teacher_pca.npz") != pca_sha:
        raise SystemExit("teacher_pca.npz SHA-256 mismatch between S2 and S3!")
    if (args.s3_cv / "mvq_codebooks.npz").is_file() and sha256_file(args.s3_cv / "mvq_codebooks.npz") != mvq_sha:
        raise SystemExit("mvq_codebooks.npz SHA-256 mismatch between S2 and S3!")

    # Link shared metadata, dev splits, noise bank, tokenizer, PCA, and MVQ codebooks from S2
    shared_patterns = [
        "stats.json", "teacher_pca.npz", "mvq_codebooks.npz", "*.model",
        "*-dev.*", "noise.*",
    ]
    for pat in shared_patterns:
        for p in sorted(args.s2.glob(pat)):
            link_rel(p, args.out / p.name)

    sources_spec = [
        ("s2_fr", args.s2, {
            "cv_fr": ("Common Voice 28.0 FR (S2)", "CC0-1.0"),
            "mls_fr": ("MLS French", "CC-BY-4.0"),
            "voxpopuli_fr": ("VoxPopuli French ASR", "CC0-1.0"),
            "vibravox_clean": ("VibraVox airborne clean", "CC-BY-4.0"),
            "vibravox_noisy": ("VibraVox airborne noisy", "CC-BY-4.0"),
        }),
        ("s3_cv_fr", args.s3_cv, {
            "cv_fr": ("Common Voice 28.0 FR (S3 reserve)", "CC0-1.0"),
        }),
        ("v2_yodas_fr", args.yodas, {
            "yodas_fr": ("YODAS-Granary FR (Granite CER<=5%)", "CC-BY-3.0"),
        }),
    ]

    # Collect dev + sealed 8-gram fingerprints for strict pre-publish filtering (never print sealed text!)
    dev_lines, sealed_lines = [], []
    for p in sorted(args.s2.glob("*-dev.index.json")):
        dev_lines.extend(r["text"] for r in json.loads(p.read_text(encoding="utf-8")) if r.get("text"))
    for p in sorted(args.sealed.glob("*.index.json")):
        sealed_lines.extend(r["text"] for r in json.loads(p.read_text(encoding="utf-8")) if r.get("text"))
    dev_fps = build_ngram_fingerprints(dev_lines)
    sealed_fps = build_ngram_fingerprints(sealed_lines)
    if not dev_fps or not sealed_fps:
        raise SystemExit(f"Empty eval fingerprints (dev={len(dev_fps)}, sealed={len(sealed_fps)}) — refusing to assemble!")
    eval_fps = dev_fps | sealed_fps

    yodas_allow = set(args.yodas_shards) if args.yodas_shards else None
    shards = []
    by_domain = defaultdict(lambda: {"shards": 0, "clips": 0, "hours": 0.0, "mvq_mb": 0.0, "mel_mb": 0.0, "license": ""})
    filtered_sealed_total = 0
    filtered_dev_total = 0
    post_filter_leaks = 0
    for src_tag, src_dir, dom_map in sources_spec:
        src_shards_added = 0
        for idx_p in sorted(src_dir.glob("*.index.json")):
            if idx_p.name.endswith(("-dev.index.json", "-test.index.json")):
                continue
            name = idx_p.name[: -len(".index.json")]
            if src_tag == "v2_yodas_fr" and yodas_allow is not None and name not in yodas_allow:
                continue
            mel_u8 = src_dir / f"{name}.mel.u8"
            mel_f16 = src_dir / f"{name}.mel.f16"
            t8_mvq = src_dir / f"{name}.t8.mvq"
            t16_mvq = src_dir / f"{name}.t16.mvq"
            if not (mel_u8.is_file() or mel_f16.is_file()):
                continue
            if not (t8_mvq.is_file() and t16_mvq.is_file()):
                raise SystemExit(f"Missing MVQ-KD files for shard {src_dir}/{name}")

            # Verify binary contract & byte bounds BEFORE publishing
            mel_file = mel_u8 if mel_u8.is_file() else mel_f16
            mel_row_bytes = 80 if mel_u8.is_file() else 160
            mel_rows = mel_file.stat().st_size // mel_row_bytes
            t8_rows = t8_mvq.stat().st_size // mvq_stages
            t16_rows = t16_mvq.stat().st_size // mvq_stages
            if mel_file.stat().st_size % mel_row_bytes != 0:
                raise SystemExit(f"Misaligned mel file {mel_file}")
            if t8_mvq.stat().st_size % mvq_stages != 0 or t8_rows != t16_rows:
                raise SystemExit(f"Misaligned MVQ files for {name}: t8={t8_mvq.stat().st_size}, t16={t16_mvq.stat().st_size}")

            rows = json.loads(idx_p.read_text(encoding="utf-8"))
            kept_rows = []
            sh_sealed_filt = 0
            sh_dev_filt = 0
            for r in rows:
                if r["off"] < 0 or r["n"] <= 0 or r["off"] + r["n"] > mel_rows:
                    raise SystemExit(f"Out-of-bounds mel slice in {name}: {r.get('id')}")
                if "tn" not in r or r["toff"] < 0 or r["tn"] <= 0 or r["toff"] + r["tn"] > t8_rows:
                    raise SystemExit(f"Out-of-bounds MVQ slice in {name}: {r.get('id')}")
                t = r.get("text")
                if t:
                    fps = build_ngram_fingerprints([t])
                    if fps & sealed_fps:
                        sh_sealed_filt += 1
                        continue
                    if fps & dev_fps:
                        sh_dev_filt += 1
                        continue
                kept_rows.append(r)

            filtered_sealed_total += sh_sealed_filt
            filtered_dev_total += sh_dev_filt

            # Link binary feature/MVQ/provenance files zero-byte, and write filtered clean index.json!
            for ext in (".mel.u8", ".mel.f16", ".t8.mvq", ".t16.mvq", ".provenance.jsonl"):
                cand = src_dir / f"{name}{ext}"
                if cand.is_file():
                    link_rel(cand, args.out / cand.name)
            dst_idx = args.out / f"{name}.index.json"
            if dst_idx.is_symlink():
                dst_idx.unlink()
            dst_idx.write_text(json.dumps(kept_rows, ensure_ascii=False) + "\n", encoding="utf-8")

            # Re-verify zero leaks on published index
            for r in kept_rows:
                t = r.get("text")
                if t and (build_ngram_fingerprints([t]) & eval_fps):
                    post_filter_leaks += 1

            hours = sum(r["n"] for r in kept_rows) / 360000.0
            mel_mb = mel_file.stat().st_size / 1e6
            mvq_mb = (t8_mvq.stat().st_size + t16_mvq.stat().st_size) / 1e6

            dom_label, lic = ("unknown", "UNKNOWN")
            for pref, (dl, li) in dom_map.items():
                if name.startswith(pref):
                    dom_label, lic = dl, li
                    break
            d = by_domain[dom_label]
            d["shards"] += 1
            d["clips"] += len(kept_rows)
            d["hours"] = round(d["hours"] + hours, 3)
            d["mel_mb"] = round(d["mel_mb"] + mel_mb, 2)
            d["mvq_mb"] = round(d["mvq_mb"] + mvq_mb, 2)
            d["license"] = lic

            shards.append({
                "name": name,
                "source_dir": src_tag,
                "domain": dom_label,
                "license": lic,
                "clips_raw": len(rows),
                "clips": len(kept_rows),
                "filtered_sealed_8gram": sh_sealed_filt,
                "filtered_dev_8gram": sh_dev_filt,
                "hours": round(hours, 3),
                "mel_mb": round(mel_mb, 2),
                "mvq_mb": round(mvq_mb, 2),
            })
            src_shards_added += 1
        if src_shards_added == 0:
            raise SystemExit(f"Zero shards found in required source {src_tag} ({src_dir})")

    if post_filter_leaks != 0:
        raise SystemExit(f"FATAL: {post_filter_leaks} eval 8-gram leaks remain after filtering!")

    tot_h = round(sum(s["hours"] for s in shards), 3)
    if tot_h < args.min_hours:
        raise SystemExit(f"Assembled corpus {tot_h:.2f}h < --min-hours {args.min_hours:.2f}h")
    tot_clips = sum(s["clips"] for s in shards)
    tot_mvq_mb = round(sum(s["mvq_mb"] for s in shards), 2)
    tot_mel_mb = round(sum(s["mel_mb"] for s in shards), 2)

    report = {
        "schema": "tiny-eco-fr-600h-manifest-v2",
        "out_dir": str(args.out),
        "teacher_pca_sha256": pca_sha,
        "mvq_codebooks_sha256": mvq_sha,
        "mvq_stages": mvq_stages,
        "total_shards": len(shards),
        "total_clips": tot_clips,
        "total_hours": tot_h,
        "total_mel_gb": round(tot_mel_mb / 1e3, 2),
        "total_mvq_gb": round(tot_mvq_mb / 1e3, 3),
        "mvq_mb_per_hour": round(tot_mvq_mb / max(1e-9, tot_h), 3),
        "filtered_sealed_8gram_rows": filtered_sealed_total,
        "filtered_dev_8gram_rows": filtered_dev_total,
        "eval_8gram_leaks_after_filter": post_filter_leaks,
        "by_domain": dict(by_domain),
        "elapsed_s": round(time.time() - t0, 1),
        "shards": shards,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "shards"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
