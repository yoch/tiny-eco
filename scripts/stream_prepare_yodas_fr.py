#!/usr/bin/env python3
"""Phase 3 audited YODAS-Granary French streaming ingester with Granite 5.0 CER<=5% consensus + direct MVQ-KD.

Streams one ~550 MB Parquet at a time from `espnet/yodas-granary` (`data/fr000/ast/...`, CC-BY-3.0),
deletes each Parquet immediately in a `finally:` block (strict disk safety `--min-free-gb 150`), and keeps
ONLY utterances passing ALL audit gates:
  1. `lang == '<fr>'` and `1.5 <= duration <= 20.0` seconds
  2. French text normalises cleanly under `fr-v1+num` (`verbalize_numbers=True`)
  3. Speaking rate within `[1.0, 5.2]` words/s and `>= 3` words
  4. Zero 8-gram overlap against ALL dev splits (`feats/s2_fr/*-dev.index.json`) and sealed test
     (`feats/sealed_test_fr/*.index.json`, fingerprints only, zero text printed)
  5. Audio & text deduplication (`original_audio_id`, offset, and lexical text hash)
  6. **Triple-teacher consensus:** local Apache-2.0 Granite 5.0 470M TurboCTC greedy CTC transcript
     must agree with YODAS-Granary (Whisper-large-v3 + Qwen2.5-7B) within `CER <= --max-cer` (default 5.0%)!
  7. Writes compact `mel.u8` + direct 16x-compressed `RVQ-16` `.t8.mvq` & `.t16.mvq` (`1.44 MB/h`)
     using `teacher_pca.npz` + `mvq_codebooks.npz` (ZERO bloated `.t8/.t16.u8` files on disk!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from extract_granite_kd import (
    GraniteTeacher,
    KD_LAYERS,
    SAMPLE_RATE,
    check_free_disk_gb,
    decode_wav_16k,
)
from tiny_eco.features import log_mel, mel_to_u8
from tiny_eco.mvq_kd import MVQ_STAGES
from tiny_eco.partitions import build_ngram_fingerprints
from tiny_eco.text_fr import normalise_fr


def char_edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * n
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[n]


def list_yodas_parquets(subset: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/espnet/yodas-granary/tree/main/data/{subset}"
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-eco-fr/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    files = [x for x in items if x.get("path", "").endswith(".parquet")]
    files.sort(key=lambda x: x["path"])
    return files


def download_parquet(repo_path: str, dst: Path) -> int:
    url = f"https://huggingface.co/datasets/espnet/yodas-granary/resolve/main/{repo_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-eco-fr/1.0"})
    tmp = dst.with_suffix(".parquet.part")
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=240) as resp, tmp.open("wb") as out:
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


class GraniteConsensusMVQ:
    """Single-pass Granite 5.0 470M extractor: returns greedy CTC FR transcript + direct RVQ-16 MVQ codes."""

    def __init__(self, teacher_dir: Path, pca_npz: Path, mvq_npz: Path, device: str = "mps"):
        self.teacher = GraniteTeacher(teacher_dir, layers=KD_LAYERS, device=device)
        self.dev = self.teacher.device
        self.blank_id = int(getattr(self.teacher.model.config, "pad_token_id", 0) or 0)
        pca = np.load(pca_npz)
        mvq = np.load(mvq_npz)
        self.stages = int(mvq["stages"])
        self.pca = {}
        self.cb = {}
        self.c2 = {}
        for layer in KD_LAYERS:
            mean = torch.from_numpy(pca[f"mean{layer}"].astype(np.float32)).to(self.dev)
            comp = torch.from_numpy(pca[f"components{layer}"].astype(np.float32)).to(self.dev)  # (256, 1024)
            scale = torch.from_numpy(pca[f"scale{layer}"].astype(np.float32)).to(self.dev)
            kd_w = scale / torch.sqrt(torch.mean(scale * scale))
            # Notice: ((h - mean) @ comp.T / scale) * kd_w = (h - mean) @ comp.T / rms(scale)!
            rms_scale = torch.sqrt(torch.mean(scale * scale)).clamp_min(1e-6)
            self.pca[layer] = (mean, comp, scale, rms_scale)
            C = torch.from_numpy(mvq[f"codebook{layer}"].astype(np.float32)).to(self.dev)  # (16, 256, 256)
            self.cb[layer] = C
            self.c2[layer] = (C * C).sum(dim=2, keepdim=True).transpose(1, 2)  # (16, 1, 256)

    @torch.no_grad()
    def process_wave(self, wave_16k: np.ndarray) -> tuple[str, dict[int, np.ndarray]]:
        self.teacher._captured.clear()
        inputs = self.teacher.processor([wave_16k], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        out = self.teacher.model(
            input_features=inputs["input_features"].to(device=self.dev, dtype=self.teacher.dtype),
            attention_mask=inputs["attention_mask"].to(device=self.dev),
            output_hidden_states=False,
        )
        # 1. Greedy CTC transcript from Granite logits
        ids = out.logits[0].argmax(dim=-1)
        collapsed = torch.unique_consecutive(ids)
        toks = [int(t) for t in collapsed.tolist() if int(t) != self.blank_id]
        raw_hyp = self.teacher.processor.tokenizer.decode(toks, skip_special_tokens=True)

        # 2. Direct PCA -> kd_weight -> RVQ-16 MVQ codes (16 uint8/frame/layer)
        mvq_codes: dict[int, np.ndarray] = {}
        for layer in KD_LAYERS:
            h = torch.from_numpy(self.teacher._captured[layer]).to(self.dev, dtype=torch.float32)  # (T, 1024)
            mean, comp, scale, rms_scale = self.pca[layer]
            # Exact match to u8 quantization clamp [-4, +3.96875] before kd_weight scaling
            z = ((h - mean) @ comp.T) / scale
            z = torch.clamp(z, -4.0, 127.0 / 32.0)
            kd_w = scale / rms_scale
            res = z * kd_w[None, :]  # (T, 256)
            T = res.shape[0]
            codes = np.empty((T, self.stages), dtype=np.uint8)
            C = self.cb[layer]
            c2 = self.c2[layer]
            for s in range(self.stages):
                d = (res * res).sum(dim=1, keepdim=True) + c2[s] - 2.0 * (res @ C[s].T)
                idx = torch.argmin(d, dim=1)
                codes[:, s] = idx.cpu().numpy().astype(np.uint8)
                res = res - C[s][idx]
            mvq_codes[layer] = codes
        return raw_hyp, mvq_codes

    def close(self) -> None:
        self.teacher.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="fr000/ast", help="YODAS-Granary subset (e.g. fr000/ast or fr100/ast)")
    ap.add_argument("--out", type=Path, default=Path("feats/v2_yodas_fr"))
    ap.add_argument("--prefix", default="yodas_fr")
    ap.add_argument("--start-shard-idx", type=int, default=0)
    ap.add_argument("--start-parquet-idx", type=int, default=0)
    ap.add_argument("--target-hours", type=float, default=80.0)
    ap.add_argument("--shard-hours", type=float, default=20.0)
    ap.add_argument("--max-cer", type=float, default=0.05, help="Strict consensus CER <= 5.0%")
    ap.add_argument("--min-dur", type=float, default=1.5)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--min-wps", type=float, default=1.0)
    ap.add_argument("--max-wps", type=float, default=5.2)
    ap.add_argument("--teacher", type=Path, default=Path("data/teachers/granite5"))
    ap.add_argument("--pca", type=Path, default=Path("feats/s2_fr/teacher_pca.npz"))
    ap.add_argument("--mvq", type=Path, default=Path("feats/s2_fr/mvq_codebooks.npz"))
    ap.add_argument("--dev-dir", type=Path, default=Path("feats/s2_fr"))
    ap.add_argument("--sealed-dir", type=Path, default=Path("feats/sealed_test_fr"))
    ap.add_argument("--screen-fps-gz", type=Path, default=None, help="Optional precomputed opaque 8-gram fingerprints .json.gz")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--min-free-gb", type=float, default=150.0)
    ap.add_argument("--sync-dir", type=Path, default=None, help="Optional persistent dir (e.g. Drive) to copy each closed shard & report")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing completed shard")
    ap.add_argument("--report", type=Path, default=Path("reports/v2_phase3/yodas_80h_audit.json"))
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    check_free_disk_gb(args.out, args.min_free_gb)

    def _sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()

    pca_sha = _sha256_file(args.pca)
    mvq_sha = _sha256_file(args.mvq)

    # 1. Load ALL dev + sealed-test 8-gram fingerprints (strict zero-leakage; never print sealed text!)
    if args.screen_fps_gz is not None:
        if not args.screen_fps_gz.is_file():
            raise SystemExit(f"Explicit --screen-fps-gz not found: {args.screen_fps_gz}")
        import gzip as _gzip
        with _gzip.open(args.screen_fps_gz, "rt", encoding="utf-8") as _f:
            screen_fps = set(json.load(_f))
    else:
        screen_lines: list[str] = []
        if args.dev_dir.exists():
            for p in sorted(args.dev_dir.glob("*-dev.index.json")):
                screen_lines.extend(r["text"] for r in json.loads(p.read_text(encoding="utf-8")) if r.get("text"))
        if args.sealed_dir.exists():
            for p in sorted(args.sealed_dir.glob("*.index.json")):
                screen_lines.extend(r["text"] for r in json.loads(p.read_text(encoding="utf-8")) if r.get("text"))
        screen_fps = build_ngram_fingerprints(screen_lines)
    if not screen_fps:
        raise SystemExit("Refusing to run with empty dev+sealed 8-gram screen fingerprints!")
    print(f"[yodas] loaded {len(screen_fps):,} 8-gram dev+sealed fingerprints", flush=True)

    # Pre-seed dedup sets from any existing shards in args.out
    seen_audio_keys: set[str] = set()
    seen_text_hashes: set[str] = set()
    for p in sorted(args.out.glob(f"{args.prefix}_s*.provenance.jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            o = json.loads(ln)
            if o.get("audio_key"):
                seen_audio_keys.add(o["audio_key"])
            if o.get("text_hash"):
                seen_text_hashes.add(o["text_hash"])

    parquets = list_yodas_parquets(args.subset)
    print(f"[yodas] found {len(parquets)} parquets in espnet/yodas-granary/data/{args.subset}", flush=True)
    extractor = GraniteConsensusMVQ(args.teacher, args.pca, args.mvq, device=args.device)

    counts = {
        "rows_seen": 0, "reject_lang": 0, "reject_dur": 0, "reject_norm": 0,
        "reject_wps": 0, "reject_8gram_leak": 0, "reject_dup": 0,
        "reject_decode": 0, "reject_cer": 0, "accepted": 0,
    }
    cer_sum = 0.0
    total_hours = 0.0
    shard_idx = args.start_shard_idx
    completed_shards = []

    # Open shard writer state
    def open_shard(idx: int):
        name = f"{args.prefix}_s{idx:02d}"
        if not args.overwrite and (args.out / f"{name}.index.json").is_file():
            raise SystemExit(f"Shard {name} already exists in {args.out}; pass --start-shard-idx or --overwrite")
        if not args.overwrite and args.sync_dir is not None and (args.sync_dir / f"{name}.index.json").is_file():
            raise SystemExit(f"Shard {name} already exists in --sync-dir {args.sync_dir}; pass --start-shard-idx or --overwrite")
        return {
            "name": name,
            "mel_tmp": args.out / f".{name}.mel.u8.tmp",
            "t8_tmp": args.out / f".{name}.t8.mvq.tmp",
            "t16_tmp": args.out / f".{name}.t16.mvq.tmp",
            "mel_fh": (args.out / f".{name}.mel.u8.tmp").open("wb"),
            "t8_fh": (args.out / f".{name}.t8.mvq.tmp").open("wb"),
            "t16_fh": (args.out / f".{name}.t16.mvq.tmp").open("wb"),
            "index": [],
            "prov": [],
            "mel_off": 0,
            "t_off": 0,
            "hours": 0.0,
        }

    def close_shard(sh: dict):
        sh["mel_fh"].close(); sh["t8_fh"].close(); sh["t16_fh"].close()
        name = sh["name"]
        if not sh["index"]:
            for k in ("mel_tmp", "t8_tmp", "t16_tmp"):
                sh[k].unlink(missing_ok=True)
            return
        os.replace(sh["mel_tmp"], args.out / f"{name}.mel.u8")
        os.replace(sh["t8_tmp"], args.out / f"{name}.t8.mvq")
        os.replace(sh["t16_tmp"], args.out / f"{name}.t16.mvq")
        (args.out / f"{name}.index.json").write_text(json.dumps(sh["index"], ensure_ascii=False) + "\n", encoding="utf-8")
        (args.out / f"{name}.provenance.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sh["prov"]) + "\n", encoding="utf-8")
        info = {
            "shard": name, "clips": len(sh["index"]), "hours": round(sh["hours"], 3),
            "mel_mb": round((args.out / f"{name}.mel.u8").stat().st_size / 1e6, 2),
            "mvq_mb": round(((args.out / f"{name}.t8.mvq").stat().st_size + (args.out / f"{name}.t16.mvq").stat().st_size) / 1e6, 2),
        }
        completed_shards.append(info)
        print(f"[yodas] CLOSED SHARD {json.dumps(info)}", flush=True)
        if args.sync_dir is not None:
            args.sync_dir.mkdir(parents=True, exist_ok=True)
            for suf in (".mel.u8", ".t8.mvq", ".t16.mvq", ".index.json", ".provenance.jsonl"):
                src_f = args.out / f"{name}{suf}"
                dst_f = args.sync_dir / f"{name}{suf}"
                tmp_f = args.sync_dir / f".{name}{suf}.part"
                shutil.copy2(src_f, tmp_f)
                os.replace(tmp_f, dst_f)
            print(f"[yodas] SYNCED {name} -> {args.sync_dir}", flush=True)

    cur_sh = open_shard(shard_idx)
    tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp_yodas_", dir=str(args.out)))
    parquets_processed = []
    try:
        for pq_i, pq_meta in enumerate(parquets):
            if pq_i < args.start_parquet_idx:
                continue
            if total_hours >= args.target_hours:
                break
            check_free_disk_gb(args.out, args.min_free_gb)
            repo_path = pq_meta["path"]
            local_pq = tmp_dir / Path(repo_path).name
            print(f"[yodas] downloading {repo_path} ({pq_meta.get('size', 0)/1e6:.1f} MB) | total={total_hours:.2f}/{args.target_hours:.1f}h", flush=True)
            try:
                download_parquet(repo_path, local_pq)
                parquets_processed.append(repo_path)
                pf = pq.ParquetFile(local_pq)
                for rg in range(pf.num_row_groups):
                    if total_hours >= args.target_hours:
                        break
                    tbl = pf.read_row_group(rg, columns=["utt_id", "audio", "duration", "lang", "text", "original_audio_id", "original_audio_offset"])
                    for row in tbl.to_pylist():
                        if total_hours >= args.target_hours:
                            break
                        counts["rows_seen"] += 1
                        if row.get("lang") not in ("<fr>", "fr", "FR"):
                            counts["reject_lang"] += 1
                            continue
                        dur = float(row.get("duration") or 0.0)
                        if dur < args.min_dur or dur > args.max_dur:
                            counts["reject_dur"] += 1
                            continue
                        raw_text = (row.get("text") or "").strip()
                        norm = normalise_fr(raw_text, verbalize_numbers=True)
                        if norm.status != "OK" or not norm.acoustic or not norm.lexical:
                            counts["reject_norm"] += 1
                            continue
                        words = norm.lexical.split()
                        wps = len(words) / max(dur, 1e-3)
                        if len(words) < 3 or wps < args.min_wps or wps > args.max_wps:
                            counts["reject_wps"] += 1
                            continue
                        if screen_fps and (build_ngram_fingerprints([norm.acoustic, norm.lexical]) & screen_fps):
                            counts["reject_8gram_leak"] += 1
                            continue
                        aid = str(row.get("original_audio_id") or "").strip()
                        aoff = round(float(row.get("original_audio_offset") or 0.0), 1)
                        audio_key = f"{aid}@{aoff}" if aid else f"utt:{row.get('utt_id') or counts['rows_seen']}"
                        thash = hashlib.sha1(norm.lexical.encode("utf-8")).hexdigest()[:16]
                        if audio_key in seen_audio_keys or thash in seen_text_hashes:
                            counts["reject_dup"] += 1
                            continue
                        aud = row.get("audio")
                        blob = aud["bytes"] if isinstance(aud, dict) else aud
                        if not blob:
                            counts["reject_decode"] += 1
                            continue
                        try:
                            wave = decode_wav_16k(blob)
                            if len(wave) < int(args.min_dur * SAMPLE_RATE) or len(wave) > int((args.max_dur + 1.0) * SAMPLE_RATE):
                                counts["reject_dur"] += 1
                                continue
                            mel = log_mel(wave)
                            n_frames = int(mel.shape[0])
                            max_frames = int((args.max_dur + 1.0) * 100)
                            if n_frames < 100 or n_frames > max_frames:
                                counts["reject_dur"] += 1
                                continue
                        except Exception:
                            counts["reject_decode"] += 1
                            continue

                        # Triple-teacher consensus with Granite 5.0 470M + direct RVQ-16 MVQ-KD
                        raw_hyp, mvq_codes = extractor.process_wave(wave)
                        hyp_norm = normalise_fr(raw_hyp, verbalize_numbers=True)
                        if hyp_norm.status != "OK" or not hyp_norm.lexical:
                            counts["reject_cer"] += 1
                            continue
                        cer = char_edit_distance(norm.lexical, hyp_norm.lexical) / max(1, len(norm.lexical))
                        if cer > args.max_cer:
                            counts["reject_cer"] += 1
                            continue
                        tn = int(mvq_codes[8].shape[0])
                        if tn <= 0 or tn != int(mvq_codes[16].shape[0]):
                            counts["reject_decode"] += 1
                            continue
                        # Cap tn <= n_frames // 8 matching Granite padding contract
                        tn_valid = min(tn, n_frames // 8)
                        if tn_valid <= 0:
                            counts["reject_decode"] += 1
                            continue

                        seen_audio_keys.add(audio_key)
                        seen_text_hashes.add(thash)
                        mel_u8 = mel_to_u8(mel)
                        sh = cur_sh
                        sh["mel_fh"].write(np.ascontiguousarray(mel_u8, dtype=np.uint8).tobytes())
                        sh["t8_fh"].write(np.ascontiguousarray(mvq_codes[8][:tn_valid], dtype=np.uint8).tobytes())
                        sh["t16_fh"].write(np.ascontiguousarray(mvq_codes[16][:tn_valid], dtype=np.uint8).tobytes())
                        utt_id = str(row.get("utt_id") or f"yodas_{counts['accepted']}")
                        sh["index"].append({
                            "id": utt_id,
                            "off": sh["mel_off"],
                            "n": n_frames,
                            "toff": sh["t_off"],
                            "tn": tn_valid,
                            "text": norm.acoustic,
                        })
                        sh["prov"].append({
                            "id": utt_id,
                            "source": "espnet/yodas-granary",
                            "subset": args.subset,
                            "parquet": repo_path,
                            "license": "CC-BY-3.0",
                            "original_audio_id": aid,
                            "original_audio_offset": aoff,
                            "audio_key": audio_key,
                            "text_hash": thash,
                            "cer_granite": round(cer, 4),
                            "dur_s": round(n_frames / 100.0, 2),
                        })
                        sh["mel_off"] += n_frames
                        sh["t_off"] += tn_valid
                        clip_h = n_frames / 360000.0
                        sh["hours"] += clip_h
                        total_hours += clip_h
                        cer_sum += cer
                        counts["accepted"] += 1

                        if counts["accepted"] % 500 == 0:
                            if extractor.dev.type == "mps":
                                torch.mps.empty_cache()
                            print(json.dumps({
                                "event": "progress",
                                "accepted": counts["accepted"],
                                "seen": counts["rows_seen"],
                                "accept_rate_pct": round(100.0 * counts["accepted"] / max(1, counts["rows_seen"]), 1),
                                "mean_cer_pct": round(100.0 * cer_sum / max(1, counts["accepted"]), 2),
                                "hours": round(total_hours, 2),
                                "minutes": round((time.time() - t0) / 60.0, 1),
                            }), flush=True)

                        if sh["hours"] >= args.shard_hours:
                            close_shard(sh)
                            cur_sh = None
                            shard_idx += 1
                            if total_hours < args.target_hours:
                                cur_sh = open_shard(shard_idx)
            finally:
                local_pq.unlink(missing_ok=True)
                if extractor.dev.type == "mps":
                    torch.mps.empty_cache()
    finally:
        if cur_sh is not None:
            close_shard(cur_sh)
            cur_sh = None
        extractor.close()
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()

    report = {
        "schema": "tiny-eco-fr-yodas-audit-v1",
        "subset": args.subset,
        "license": "CC-BY-3.0",
        "teacher_pca_sha256": pca_sha,
        "mvq_codebooks_sha256": mvq_sha,
        "max_cer": args.max_cer,
        "target_hours": args.target_hours,
        "actual_hours": round(total_hours, 3),
        "mean_accepted_cer_pct": round(100.0 * cer_sum / max(1, counts["accepted"]), 3),
        "counts": counts,
        "parquets_processed": parquets_processed,
        "completed_shards": completed_shards,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.sync_dir is not None:
        args.sync_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.report, args.sync_dir / args.report.name)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
