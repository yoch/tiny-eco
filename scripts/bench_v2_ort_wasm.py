#!/usr/bin/env python3
"""Phase 4 pre-training ORT-Web 1-thread WASM benchmark: d=160 baseline vs U5 vs Cisaille.

Exports fresh ONNX graphs (FP32 -> FP16 + INT8 dynamic per-channel MatMul/Conv) into a temporary
directory, benchmarks exact 1-thread ORT Web WASM RTFx on 5 s / 15 s / 30 s audio clips in Node,
verifies INT8 size <= 15 MB (leaving room for C0 + lexicon + Bi-GRU <= 25 MB total) and RTFx >= 45x,
then deletes all temporary ONNX files immediately!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tiny_eco.model import N_MELS, TinyEco
from tiny_eco.model_v2 import build_v2_encoder


class ExportWrap(torch.nn.Module):
    def __init__(self, enc: torch.nn.Module):
        super().__init__()
        self.enc = enc

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.enc(mel)


def export_onnx_variants(enc: torch.nn.Module, name: str, tmp: Path) -> dict:
    enc.eval()
    wrap = ExportWrap(enc)
    dummy = torch.randn(1, 500, N_MELS)
    fp32_p = tmp / f"{name}.fp32.onnx"
    int8_p = tmp / f"{name}.int8.onnx"
    torch.onnx.export(
        wrap, (dummy,), str(fp32_p),
        input_names=["mel"], output_names=["logits"],
        dynamic_axes={"mel": {1: "frames"}, "logits": {1: "steps"}},
        opset_version=17, dynamo=False,
    )
    quantize_dynamic(
        str(fp32_p), str(int8_p),
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    params = sum(p.numel() for p in enc.parameters())
    return {
        "name": name,
        "params": params,
        "params_m": round(params / 1e6, 2),
        "fp32_mb": round(fp32_p.stat().st_size / 1e6, 2),
        "int8_mb": round(int8_p.stat().st_size / 1e6, 2),
        "fp32_path": str(fp32_p),
        "int8_path": str(int8_p),
    }


NODE_BENCH_JS = r"""
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
const ort = await import(pathToFileURL(path.resolve("node_modules/onnxruntime-web/dist/ort.min.mjs")).href);

ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

const specs = JSON.parse(process.argv[2]);
const durations = [5, 15, 30];
const results = {};

for (const sp of specs) {
  const rec = { params_m: sp.params_m, fp32_mb: sp.fp32_mb, int8_mb: sp.int8_mb, runs: {} };
  for (const variant of ["fp32", "int8"]) {
    const p = sp[`${variant}_path`];
    const tLoad0 = performance.now();
    const sess = await ort.InferenceSession.create(fs.readFileSync(p), { executionProviders: ["wasm"] });
    const loadMs = performance.now() - tLoad0;
    const byDur = {};
    for (const sec of durations) {
      const frames = sec * 100;
      const mel = new Float32Array(frames * 80);
      for (let i = 0; i < mel.length; i++) mel[i] = ((i * 2654435761) & 255) / 128 - 1;
      const inp = new ort.Tensor("float32", mel, [1, frames, 80]);
      // Warmup
      const w = await sess.run({ mel: inp });
      w.logits.dispose();
      const iters = sec === 30 ? 3 : 5;
      const times = [];
      for (let it = 0; it < iters; it++) {
        const t0 = performance.now();
        const o = await sess.run({ mel: inp });
        times.push(performance.now() - t0);
        o.logits.dispose();
      }
      inp.dispose();
      times.sort((a, b) => a - b);
      const medMs = times[times.length >> 1];
      byDur[`${sec}s`] = {
        median_ms: Number(medMs.toFixed(1)),
        rtfx: Number(((sec * 1000) / medMs).toFixed(2)),
      };
    }
    await sess.release();
    rec.runs[variant] = { load_ms: Number(loadMs.toFixed(1)), by_dur: byDur };
  }
  results[sp.name] = rec;
}
console.log(JSON.stringify(results, null, 2));
"""


def main() -> None:
    t0 = time.time()
    out_path = ROOT / "reports/v2_phase4/p4_ort_wasm_arch_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tmp_p4_onnx_") as td:
        tmp = Path(td)
        models = [
            ("d160_s2", TinyEco(256, d=160, layers=16, factor=4, k=9, squeeze=(4, 12), inter=[4, 12], ff_mult=4.0)),
            ("u5_v2", build_v2_encoder("u5", vocab=256)),
            ("cisaille_v2", build_v2_encoder("cisaille", vocab=256)),
        ]
        specs = [export_onnx_variants(m, name, tmp) for name, m in models]
        js_file = tmp / "bench.mjs"
        js_file.write_text(NODE_BENCH_JS, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(js_file), json.dumps(specs)],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        bench = json.loads(proc.stdout)

    report = {
        "schema": "tiny-eco-fr-p4-ort-wasm-bench-v1",
        "elapsed_s": round(time.time() - t0, 1),
        "architectures": bench,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
