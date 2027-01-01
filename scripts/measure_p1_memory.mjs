#!/usr/bin/env node
// Clean single-reader incremental memory profiler (Node 1-thread ORT Web WASM + beam_decoder.wasm).
// Preloads ONLY the 3 small test clips (5s, 15s, 30s) BEFORE baseline snapshot, disposes ORT tensors cleanly,
// and measures exact RSS / heap / external / WASM heap at each lifecycle stage.
import fs from "node:fs";
import path from "node:path";
import * as ort from "onnxruntime-web";
import { open } from "../js/tiny-eco.mjs";

const SAMPLE_RATE = 16000;

function readWav16k(file) {
  const data = fs.readFileSync(file);
  let at = 12;
  while (at + 8 <= data.length) {
    const id = data.toString("latin1", at, at + 4);
    const size = data.readUInt32LE(at + 4);
    const start = at + 8;
    if (id === "data") {
      const end = Math.min(data.length, start + size);
      const wave = new Float32Array((end - start) >> 1);
      for (let i = 0; i < wave.length; i++) wave[i] = data.readInt16LE(start + 2 * i) / 32768;
      return wave;
    }
    at = start + size + (size & 1);
  }
  throw new Error("No data chunk in WAV");
}

function snap() {
  const m = process.memoryUsage();
  return {
    rss_mib: Number((m.rss / 1048576).toFixed(2)),
    heap_used_mib: Number((m.heapUsed / 1048576).toFixed(2)),
    external_mib: Number((m.external / 1048576).toFixed(2)),
    array_buffers_mib: Number((m.arrayBuffers / 1048576).toFixed(2)),
  };
}

async function main() {
  const graph = process.argv.includes("--int8") ? "int8" : "fp16";
  const arg = (name, fallback) => { const i = process.argv.indexOf(name); return path.resolve(i < 0 ? fallback : process.argv[i + 1]); };
  const modelDir = arg("--model", "runs/s2_200h_final"), qaDir = arg("--qa-dir", "data/pilot_qa");
  const wav10 = readWav16k(path.join(qaDir, "fr_elisions_accents.wav"));
  const wav14 = readWav16k(path.join(qaDir, "fr_fleurs_val.wav"));
  const wave5 = wav10.slice(0, 5 * SAMPLE_RATE);
  const wave15 = new Float32Array(15 * SAMPLE_RATE);
  wave15.set(wav14.subarray(0, Math.min(wav14.length, wave15.length)), 0);
  const wave30 = new Float32Array(30 * SAMPLE_RATE);
  wave30.set(wav14, 0);
  wave30.set(wav10, Math.min(wav14.length, wave30.length - wav10.length));

  const base = snap();
  const tLoad0 = performance.now();
  const eco = await open(modelDir, ort, { graph, threads: 1, simd: true, wasmBeam: true });
  const loadMs = Number((performance.now() - tLoad0).toFixed(1));
  const afterLoad = snap();

  const runs = {};
  let peakRss = afterLoad.rss_mib;
  for (const [label, wave] of [["5s", wave5], ["15s", wave15], ["30s", wave30]]) {
    const t0 = performance.now();
    const text = await eco.transcribe(wave);
    const ms = Number((performance.now() - t0).toFixed(2));
    const mem = snap();
    if (mem.rss_mib > peakRss) peakRss = mem.rss_mib;
    runs[label] = {
      audio_s: wave.length / SAMPLE_RATE,
      total_ms: ms,
      rtfx: Number(((wave.length / SAMPLE_RATE) / (ms / 1000)).toFixed(2)),
      mem,
      text_len: text.length,
    };
  }
  const stats = eco.projectionStats();
  await eco.close();
  const afterClose = snap();

  const report = {
    schema: "tiny-eco-fr-p1-clean-memory-v1",
    model: path.basename(modelDir),
    graph,
    load_ms: loadMs,
    baseline: base,
    after_load: afterLoad,
    after_close: afterClose,
    peak_rss_mib: peakRss,
    incremental_rss_load_mib: Number((afterLoad.rss_mib - base.rss_mib).toFixed(2)),
    incremental_rss_peak_mib: Number((peakRss - base.rss_mib).toFixed(2)),
    wasm_beam_file_heap_mib: stats.file?.wasmBeamHeapBytes ? Number((stats.file.wasmBeamHeapBytes / 1048576).toFixed(2)) : null,
    runs,
  };
  console.log(JSON.stringify(report, null, 2));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
