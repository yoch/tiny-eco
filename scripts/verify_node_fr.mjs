#!/usr/bin/env node
// S1.3.4 offline Node QA & benchmark script for an exported French tiny-eco bundle.
// Verifies:
//   - File mode (FP32 and FP16), Live mode (chunked + final flush), --no-context, Core profile, --no-simd
//   - N-best diagnostic (--nbest 8) with production fileTop1 vs diagnosticTop1 separation
//   - Silence WAV -> empty output; invalid 44.1 kHz WAV -> clean rejection
//   - Two independent live sessions + flush without repetition or leaked state
//   - FP32 vs FP16 text & timing comparison, observable SIMD projectionStats, RSS & RTFx
//   - Optionally records deterministic non-encoder FR decode vectors (logits+rows -> text)
//
// Usage:
//   node scripts/verify_node_fr.mjs --model runs/s13_pilot_final --core-model runs/s13_pilot_core --qa-dir data/pilot_qa --out reports/s13_pilot/node_qa.json [--save-vectors tests/fixtures/fr_decode_vector.json]
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { open } from "../js/tiny-eco.mjs";
import { logMel, N_MELS } from "../js/mel.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const args = process.argv.slice(2);
const value = (name, fallback = null) => {
  const i = args.indexOf(name);
  return i < 0 ? fallback : args.splice(i, 2)[1];
};
const modelDir = path.resolve(ROOT, value("--model", "runs/s13_pilot_final"));
const coreArg = value("--core-model", null);
const coreDir = coreArg ? path.resolve(ROOT, coreArg) : null;
const qaDir = path.resolve(ROOT, value("--qa-dir", "data/pilot_qa"));
const outJson = value("--out", null);
const saveVectors = value("--save-vectors", null);

function readWav16k(file) {
  const data = fs.readFileSync(file);
  let fmt = null, at = 12;
  while (at + 8 <= data.length) {
    const id = data.toString("latin1", at, at + 4);
    const size = data.readUInt32LE(at + 4);
    const start = at + 8;
    if (id === "fmt ") {
      fmt = { code: data.readUInt16LE(start), ch: data.readUInt16LE(start + 2), rate: data.readUInt32LE(start + 4), bits: data.readUInt16LE(start + 14) };
    } else if (id === "data") {
      if (!fmt || fmt.ch !== 1 || fmt.rate !== 16000) throw new Error(`Invalid WAV: ${fmt?.rate} Hz, ${fmt?.ch} ch`);
      const end = Math.min(data.length, start + size);
      const wave = new Float32Array((end - start) >> 1);
      for (let i = 0; i < wave.length; i++) wave[i] = data.readInt16LE(start + 2 * i) / 32768;
      return wave;
    }
    at = start + size + (size & 1);
  }
  throw new Error("No data chunk in WAV");
}

function bundleSizeBreakdown(dir) {
  const card = JSON.parse(fs.readFileSync(path.join(dir, "model.json"), "utf8"));
  const assets = {};
  const add = (k, fn) => {
    if (!fn) return;
    const p = path.join(dir, fn);
    if (fs.existsSync(p)) assets[k] = fs.statSync(p).size;
  };
  add("model.json", "model.json");
  add("fp16_onnx", card.files?.fp16);
  add("fp32_onnx", card.files?.fp32);
  add("head.bin", card.head?.file);
  add("words.tsv.gz", card.words?.file);
  add("context.bin", card.context?.file);
  add("context_ids.u16le", card.context_ids?.file);
  add("tokenizer", card.tokenizer);
  const wasmFile = card.simd?.file;
  const wasmBytes = wasmFile && fs.existsSync(path.join(ROOT, "js", wasmFile)) ? fs.statSync(path.join(ROOT, "js", wasmFile)).size : 0;
  const ortDist = path.join(ROOT, "node_modules/onnxruntime-web/dist");
  const ortBytes = ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]
    .reduce((acc, f) => acc + (fs.existsSync(path.join(ortDist, f)) ? fs.statSync(path.join(ortDist, f)).size : 0), 0);

  const fp16RuntimeAssets =
    (assets["model.json"] ?? 0) +
    (assets["fp16_onnx"] ?? 0) +
    (assets["head.bin"] ?? 0) +
    (assets["words.tsv.gz"] ?? 0) +
    (assets["context.bin"] ?? 0) +
    (assets["context_ids.u16le"] ?? 0) +
    wasmBytes;
  return {
    assets,
    simd_wasm_bytes: wasmBytes,
    ort_web_engine_bytes: ortBytes,
    standard_fp16_model_assets_bytes: fp16RuntimeAssets,
    under_35mb_target: fp16RuntimeAssets <= 35_000_000,
    total_with_ort_engine_bytes: fp16RuntimeAssets + ortBytes,
  };
}

async function main() {
  const manifest = JSON.parse(fs.readFileSync(path.join(qaDir, "manifest.json"), "utf8"));
  const speechClips = manifest.clips.filter((c) => !c.is_silence && !c.invalid_sr);
  const silenceClip = manifest.clips.find((c) => c.is_silence);
  const invalidClip = manifest.clips.find((c) => c.invalid_sr);

  // 1. Cold open FP16 standard (threads = 1, SIMD enabled)
  const tOpen0 = performance.now();
  const ecoFp16 = await open(modelDir, ort, { graph: "fp16", threads: 1, simd: true, context: true });
  const coldLoadFp16Ms = performance.now() - tOpen0;

  // 2. Open FP32 standard (threads = 1, SIMD enabled)
  const tOpen32 = performance.now();
  const ecoFp32 = await open(modelDir, ort, { graph: "fp32", threads: 1, simd: true, context: true });
  const coldLoadFp32Ms = performance.now() - tOpen32;

  // 3. Open FP16 --no-context and --no-simd and --profile core
  const ecoNoCtx = await open(modelDir, ort, { graph: "fp16", threads: 1, simd: true, context: false });
  const ecoNoSimd = await open(modelDir, ort, { graph: "fp16", threads: 1, simd: false, context: true });
  const ecoCore = await open(coreDir ?? modelDir, ort, { graph: "fp16", threads: 1, profile: "core" });

  try {
    // Warmup pass
    await ecoFp16.transcribe(new Float32Array(16000));
    await ecoFp32.transcribe(new Float32Array(16000));

    const fileChecks = [];
    for (const clip of speechClips) {
      const wave = readWav16k(path.join(qaDir, clip.file));
      const t0 = performance.now();
      const textFp16 = await ecoFp16.transcribe(wave);
      const msFp16 = performance.now() - t0;

      const t1 = performance.now();
      const textFp32 = await ecoFp32.transcribe(wave);
      const msFp32 = performance.now() - t1;

      const textNoCtx = await ecoNoCtx.transcribe(wave);
      const textNoSimd = await ecoNoSimd.transcribe(wave);
      const textCore = await ecoCore.transcribe(wave);

      fileChecks.push({
        name: clip.name,
        duration_s: clip.duration_s,
        ref_raw: clip.ref_raw,
        fp16_text: textFp16,
        fp32_text: textFp32,
        fp16_equals_fp32: textFp16 === textFp32,
        no_context_text: textNoCtx,
        no_simd_text: textNoSimd,
        simd_equals_scalar: textFp16 === textNoSimd,
        core_text: textCore,
        fp16_ms: Math.round(msFp16 * 10) / 10,
        fp16_rtfx: Math.round(((clip.duration_s * 1000) / msFp16) * 100) / 100,
        fp32_ms: Math.round(msFp32 * 10) / 10,
        fp32_rtfx: Math.round(((clip.duration_s * 1000) / msFp32) * 100) / 100,
      });
    }

    // Silence check
    const silWave = readWav16k(path.join(qaDir, silenceClip.file));
    const silenceTextFp16 = await ecoFp16.transcribe(silWave);
    const silenceTextCore = await ecoCore.transcribe(silWave);

    // N-best diagnostic check on clip 0
    const wave0 = readWav16k(path.join(qaDir, speechClips[0].file));
    const nbestRes = await ecoFp16.transcribeNBest(wave0, { k: 8, beam: 16, shortlist: 12 });

    // Two independent live caption sessions + final flush without repetition (plus SIMD vs scalar check on session 0)
    const liveChecks = [];
    for (let idx = 0; idx < Math.min(2, speechClips.length); idx++) {
      const clip = speechClips[idx];
      const wave = readWav16k(path.join(qaDir, clip.file));
      const runLive = async (inst) => {
        const cap = inst.captions();
        let acc = "";
        const stepSamples = 2560; // 160 ms
        for (let i = 0; i < wave.length; i += stepSamples) {
          acc += await cap.push(wave.subarray(i, Math.min(wave.length, i + stepSamples)));
        }
        return (acc + (await cap.end())).trim();
      };
      const t0 = performance.now();
      const full = await runLive(ecoFp16);
      const ms = Math.round((performance.now() - t0) * 10) / 10;
      const scalarLive = idx === 0 ? await runLive(ecoNoSimd) : null;
      liveChecks.push({
        name: clip.name,
        duration_s: clip.duration_s,
        live_ms: ms,
        live_text: full,
        non_empty: full.length > 0,
        simd_equals_scalar: scalarLive === null ? null : full === scalarLive,
      });
    }

    // CLI read.mjs smoke checks (file, --live, --profile core, --nbest 4, invalid 44.1 kHz rejection)
    const cliFile = execFileSync(
      process.execPath,
      [path.join(ROOT, "read.mjs"), path.join(qaDir, speechClips[0].file), "--model", modelDir, "--graph", "fp16"],
      { encoding: "utf8" },
    ).trim();
    const cliLive = execFileSync(
      process.execPath,
      [path.join(ROOT, "read.mjs"), path.join(qaDir, speechClips[0].file), "--model", modelDir, "--graph", "fp16", "--live"],
      { encoding: "utf8" },
    ).trim();
    const cliNbest = JSON.parse(execFileSync(
      process.execPath,
      [path.join(ROOT, "read.mjs"), path.join(qaDir, speechClips[0].file), "--model", modelDir, "--graph", "fp16", "--nbest", "4"],
      { encoding: "utf8" },
    ));
    let invalidSrRejected = false;
    let invalidSrMessage = "";
    try {
      execFileSync(
        process.execPath,
        [path.join(ROOT, "read.mjs"), path.join(qaDir, invalidClip.file), "--model", modelDir, "--graph", "fp16"],
        { encoding: "utf8", stdio: "pipe" },
      );
    } catch (err) {
      const fullErr = String(err.stderr || err.message);
      invalidSrMessage = fullErr.split("\n").find((l) => l.includes("16 kHz") || l.includes("44100"))?.trim() || fullErr.trim().split("\n")[0];
      invalidSrRejected = err.status !== 0 && /16 kHz|44100/i.test(fullErr);
    }

    // Optionally record a compact deterministic non-encoder FR decode vector (first 32 frames of clip 0)
    if (saveVectors) {
      const shortWave = wave0.subarray(0, Math.min(wave0.length, 16000 * 1.6)); // ~1.6s -> ~40 frames
      const mel = logMel(shortWave);
      const card = ecoFp16.card;
      const modelBytes = fs.readFileSync(path.join(modelDir, card.files.fp16));
      const sess = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
      const out = await sess.run({ mel: new ort.Tensor("float32", mel.data, [1, mel.frames, N_MELS]) });
      await sess.release();
      const [, steps, V] = out.logits.dims;
      const keepSteps = Math.min(steps, 32);
      const logitsSlice = new Float32Array(out.logits.data.subarray(0, keepSteps * V));
      const f32ToB64 = (arr) => Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString("base64");
      // Compute greedy piece IDs & French acoustic/lexical text deterministically from frozen logits
      const greedyIds = [];
      let prev = 0;
      for (let t = 0; t < keepSteps; t++) {
        let bestId = 0, bestVal = -Infinity;
        for (let v = 0; v < V; v++) {
          const val = logitsSlice[t * V + v];
          if (val > bestVal) { bestVal = val; bestId = v; }
        }
        if (bestId !== 0 && bestId !== prev) greedyIds.push(bestId);
        prev = bestId;
      }
      const vecPath = path.resolve(ROOT, saveVectors);
      fs.mkdirSync(path.dirname(vecPath), { recursive: true });
      fs.writeFileSync(
        vecPath,
        JSON.stringify({
          schema: "fr-decode-vector-v1",
          model_sha256_fp16: card.sha256?.fp16,
          steps: keepSteps,
          V,
          pieces: card.pieces,
          logits_f32_b64: f32ToB64(logitsSlice),
          expected_greedy_ids: greedyIds,
          note: "Recorded real French pilot encoder logits (non-encoder deterministic JS decode fixture)",
        }, null, 2) + "\n",
        "utf8",
      );
    }

    const mem = process.memoryUsage();
    const report = {
      ok:
        fileChecks.every((c) => c.fp16_text.length > 0 && c.simd_equals_scalar) &&
        silenceTextFp16 === "" &&
        silenceTextCore === "" &&
        liveChecks.every((l) => l.non_empty && l.simd_equals_scalar !== false) &&
        liveChecks.length >= 2 &&
        liveChecks[0].live_text !== liveChecks[1].live_text &&
        invalidSrRejected &&
        cliFile === fileChecks[0].fp16_text &&
        nbestRes.segments.length > 0 &&
        nbestRes.segments[0].fileTop1 === fileChecks[0].fp16_text,
      environment: {
        node: process.version,
        platform: process.platform,
        arch: process.arch,
        cpu: os.cpus()[0]?.model ?? "unknown",
        threads: 1,
      },
      bundle_sizes: bundleSizeBreakdown(modelDir),
      core_bundle_sizes: coreDir ? bundleSizeBreakdown(coreDir) : null,
      load_ms: {
        fp16_cold: Math.round(coldLoadFp16Ms * 10) / 10,
        fp32_cold: Math.round(coldLoadFp32Ms * 10) / 10,
      },
      projection_stats: {
        simd_enabled: ecoFp16.projectionStats(),
        simd_disabled: ecoNoSimd.projectionStats(),
      },
      file_checks: fileChecks,
      silence_check: { fp16: silenceTextFp16, core: silenceTextCore, passed: silenceTextFp16 === "" && silenceTextCore === "" },
      invalid_sr_check: { rejected: invalidSrRejected, message: invalidSrMessage },
      nbest_check: {
        segments: nbestRes.segments.length,
        fileTop1: nbestRes.segments[0]?.fileTop1,
        diagnosticTop1: nbestRes.segments[0]?.diagnosticTop1,
        effectiveK: nbestRes.segments[0]?.effectiveK,
        cli_effectiveK: cliNbest.segments[0]?.effectiveK,
      },
      live_checks: liveChecks,
      cli_checks: { file_matches_api: cliFile === fileChecks[0].fp16_text, live_non_empty: cliLive.length > 0 },
      memory_rss_mb: Math.round((mem.rss / 1e6) * 10) / 10,
    };

    if (outJson) {
      const outPath = path.resolve(ROOT, outJson);
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      fs.writeFileSync(outPath, JSON.stringify(report, null, 2) + "\n", "utf8");
    }
    console.log(JSON.stringify(report, null, 2));
    if (!report.ok) process.exitCode = 1;
  } finally {
    await ecoFp16.close();
    await ecoFp32.close();
    await ecoNoCtx.close();
    await ecoNoSimd.close();
    await ecoCore.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
