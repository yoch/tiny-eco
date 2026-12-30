#!/usr/bin/env node
// Phase 1 Go-Gate verifier: JS reference vs WASM SIMD128 full prefix-beam + trie + C0 + f32x4 decoder.
// Verifies on identical ONNX (logits, rows):
//   1. Exact top-1 transcription parity across ALL 972 S2 clips (6 dev domains)
//   2. Decode speedup >= 2.0x on identical beam=16 + C0
//   3. Clean incremental memory measurement (fixtures preloaded before baseline, ORT tensors disposed)
//   4. N-best (k=8) and live-mode (history + priorTail) parity
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import * as ort from "onnxruntime-web";
import { WordList } from "../js/listhead.mjs";
import { FilePrefixHead } from "../js/file_prefix.mjs";
import { LivePrefixReader } from "../js/live_prefix.mjs";
import { WordContext } from "../js/word_context.mjs";
import { exactProjection } from "../js/head_projection.mjs";
import { attachWasmBeam } from "../js/beam_decoder.mjs";
import { acousticToLexical } from "../js/text_fr.mjs";

const N_MELS = 80;
const MEL_U8_OFFSET = 23.1;
const MEL_U8_SCALE = 7.0;
const whole = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);

function parseArgs(argv) {
  const cfg = {
    model: "runs/s2_200h_final",
    data: "feats/s2_fr",
    splits: [
      "fleursval-dev",
      "mlsdev-dev",
      "voxpopuli_dev_00-dev",
      "cv_fr_dev-dev",
      "vibravox_noisy_dev_00-dev",
      "vibravox_clean_dev_00-dev",
    ],
    graph: "fp16",
    maxClips: 200,
    out: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--model") cfg.model = argv[++i];
    else if (a === "--data") cfg.data = argv[++i];
    else if (a === "--graph") cfg.graph = argv[++i];
    else if (a === "--max-clips") cfg.maxClips = parseInt(argv[++i], 10);
    else if (a === "--out") cfg.out = argv[++i];
    else if (a === "--splits") {
      cfg.splits = [];
      while (i + 1 < argv.length && !argv[i + 1].startsWith("--")) cfg.splits.push(argv[++i]);
    }
  }
  return cfg;
}

function f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function readClipMel(dataDir, splitName, item) {
  const f16 = path.join(dataDir, `${splitName}.mel.f16`);
  const u8 = path.join(dataDir, `${splitName}.mel.u8`);
  const isF16 = fs.existsSync(f16);
  const p = isF16 ? f16 : u8;
  const total = item.n * N_MELS;
  const fd = fs.openSync(p, "r");
  const out = new Float32Array(total);
  try {
    if (isF16) {
      const buf = Buffer.allocUnsafe(total * 2);
      fs.readSync(fd, buf, 0, total * 2, item.off * N_MELS * 2);
      const u16 = new Uint16Array(buf.buffer, buf.byteOffset, total);
      for (let i = 0; i < total; i++) out[i] = f16ToF32(u16[i]);
    } else {
      const buf = Buffer.allocUnsafe(total);
      fs.readSync(fd, buf, 0, total, item.off * N_MELS);
      for (let i = 0; i < total; i++) out[i] = buf[i] / MEL_U8_SCALE - MEL_U8_OFFSET;
    }
  } finally {
    fs.closeSync(fd);
  }
  return out;
}

function memSnap() {
  const m = process.memoryUsage();
  return {
    rss_mib: Number((m.rss / 1048576).toFixed(2)),
    heap_used_mib: Number((m.heapUsed / 1048576).toFixed(2)),
    external_mib: Number((m.external / 1048576).toFixed(2)),
    array_buffers_mib: Number((m.arrayBuffers / 1048576).toFixed(2)),
  };
}

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  const modelDir = path.resolve(cfg.model);
  const dataDir = path.resolve(cfg.data);

  // Preload 5s / 15s / 30s clips BEFORE memory baseline so fixture buffers don't pollute incremental RSS.
  const cvIdx = JSON.parse(fs.readFileSync(path.join(dataDir, "cv_fr_dev-dev.index.json"), "utf8"));
  const mlsIdx = JSON.parse(fs.readFileSync(path.join(dataDir, "mlsdev-dev.index.json"), "utf8"));
  const c5 = cvIdx.find((x) => x.n >= 480 && x.n <= 540) ?? cvIdx[0];
  const c15 = mlsIdx.find((x) => x.n >= 1450 && x.n <= 1560) ?? mlsIdx[0];
  const c30b = mlsIdx.find((x) => x.id !== c15.id && x.n >= 1450 && x.n <= 1560) ?? mlsIdx[1];
  const mel5 = readClipMel(dataDir, "cv_fr_dev-dev", c5);
  const mel15 = readClipMel(dataDir, "mlsdev-dev", c15);
  const mel30b = readClipMel(dataDir, "mlsdev-dev", c30b);
  const mel30 = new Float32Array(mel15.length + mel30b.length);
  mel30.set(mel15, 0);
  mel30.set(mel30b, mel15.length);

  const memBaseline = memSnap();

  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  const card = JSON.parse(fs.readFileSync(path.join(modelDir, "model.json"), "utf8"));
  const session = await ort.InferenceSession.create(fs.readFileSync(path.join(modelDir, card.files[cfg.graph])), {
    executionProviders: ["wasm"],
  });
  const memAfterOrt = memSnap();

  const headBuf = whole(fs.readFileSync(path.join(modelDir, card.head.file)));
  const wordsTxt = gunzipSync(fs.readFileSync(path.join(modelDir, card.words.file))).toString("utf8");
  const ctxIdsBuf = whole(fs.readFileSync(path.join(modelDir, card.context_ids.file)));
  const wordList = new WordList(wordsTxt, ctxIdsBuf);
  const ctxBuf = whole(fs.readFileSync(path.join(modelDir, card.context.file)));
  const wordCtx = new WordContext(ctxBuf);

  const headProjMod = await WebAssembly.compile(fs.readFileSync(path.resolve("js/head_projection_256.wasm")));
  const beamWasmMod = await WebAssembly.compile(fs.readFileSync(path.resolve("js/beam_decoder.wasm")));

  // Reference JS + head_projection SIMD reader
  const jsReader = new FilePrefixHead(card.head, headBuf, card.pieces, wordList, card.words, card.file_reader.blank_penalty);
  jsReader.useContext(wordCtx, card.context);
  exactProjection(jsReader.prefix, headProjMod);

  // New WASM full beam + trie + C0 + f32x4 reader (with SIMD scoresAllVocab for applyWordList too!)
  const wasmReader = new FilePrefixHead(card.head, headBuf, card.pieces, wordList, card.words, card.file_reader.blank_penalty);
  wasmReader.useContext(wordCtx, card.context);
  const wasmBeam = attachWasmBeam(wasmReader.prefix, beamWasmMod, ctxBuf, { useHead: true, acousticToLexical, dictationHead: wasmReader });
  const memAfterWasmReader = memSnap();

  // 1. Clean 5s / 15s / 30s latency + incremental RSS benchmark (disposing ORT tensors cleanly)
  const durCases = [
    { label: "5s", mel: mel5, frames: c5.n },
    { label: "15s", mel: mel15, frames: c15.n },
    { label: "30s", mel: mel30, frames: c15.n + c30b.n },
  ];
  const durBench = {};
  let peakRss = memAfterWasmReader.rss_mib;
  for (const dc of durCases) {
    const inp = new ort.Tensor("float32", dc.mel, [1, dc.frames, N_MELS]);
    const te0 = performance.now();
    const out = await session.run({ mel: inp });
    const encMs = performance.now() - te0;
    const logits = new Float32Array(out.logits.data);
    const rows = new Float32Array(out.rows.data);
    const steps = out.logits.dims[1];
    inp.dispose();
    out.logits.dispose();
    out.rows.dispose();

    // Warmup
    jsReader.read(logits, rows, steps);
    wasmReader.read(logits, rows, steps);

    const REPS = 5;
    let jsMs = 0, wasmMs = 0;
    let jsTxt = "", wasmTxt = "";
    for (let r = 0; r < REPS; r++) {
      const t0 = performance.now();
      jsTxt = acousticToLexical(jsReader.textOf(jsReader.read(logits, rows, steps)));
      jsMs += performance.now() - t0;
      const t1 = performance.now();
      wasmTxt = acousticToLexical(wasmReader.textOf(wasmReader.read(logits, rows, steps)));
      wasmMs += performance.now() - t1;
    }
    jsMs /= REPS;
    wasmMs /= REPS;
    const snap = memSnap();
    if (snap.rss_mib > peakRss) peakRss = snap.rss_mib;
    const audioS = dc.frames / 100;
    durBench[dc.label] = {
      audio_s: Number(audioS.toFixed(2)),
      steps,
      encoder_ms: Number(encMs.toFixed(2)),
      js_decode_ms: Number(jsMs.toFixed(2)),
      wasm_decode_ms: Number(wasmMs.toFixed(2)),
      decode_speedup: Number((jsMs / Math.max(1e-6, wasmMs)).toFixed(2)),
      js_total_rtfx: Number((audioS / ((encMs + jsMs) / 1000)).toFixed(2)),
      wasm_total_rtfx: Number((audioS / ((encMs + wasmMs) / 1000)).toFixed(2)),
      text_exact_match: jsTxt === wasmTxt,
    };
  }

  // 2. Full split-by-split parity + speedup gate across all splits
  let totalClips = 0;
  let exactMatches = 0;
  let beamOnlyExactMatches = 0;
  let totalAudioS = 0;
  let totalEncMs = 0;
  let totalJsDecMs = 0;
  let totalWasmDecMs = 0;
  let totalJsBeamMs = 0;
  let totalWasmBeamMs = 0;
  const mismatches = [];
  const bySplit = {};

  for (const sp of cfg.splits) {
    const idxAll = JSON.parse(fs.readFileSync(path.join(dataDir, `${sp}.index.json`), "utf8"));
    const items = cfg.maxClips > 0 ? idxAll.slice(0, cfg.maxClips) : idxAll;
    let spMatches = 0, spBeamMatches = 0, spAudioS = 0, spEncMs = 0, spJsMs = 0, spWasmMs = 0, spJsBeam = 0, spWasmBeam = 0;

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const mel = readClipMel(dataDir, sp, it);
      const inp = new ort.Tensor("float32", mel, [1, it.n, N_MELS]);
      const te0 = performance.now();
      const out = await session.run({ mel: inp });
      const encMs = performance.now() - te0;
      const logits = new Float32Array(out.logits.data);
      const rows = new Float32Array(out.rows.data);
      const steps = out.logits.dims[1];
      inp.dispose();
      out.logits.dispose();
      out.rows.dispose();

      // Compare beam-only first
      const tb0 = performance.now();
      jsReader.prefix.cache = jsReader.cache;
      const jsBeamIds = jsReader.prefix.readHead(logits, rows, steps, null);
      const jsBeamMs = performance.now() - tb0;

      const tb1 = performance.now();
      wasmReader.prefix.cache = wasmReader.cache;
      const wasmBeamIds = wasmReader.prefix.readHead(logits, rows, steps, null);
      const wasmBeamMs = performance.now() - tb1;

      const jsBeamTxt = acousticToLexical(jsReader.textOf(jsBeamIds));
      const wasmBeamTxt = acousticToLexical(wasmReader.textOf(wasmBeamIds));
      if (jsBeamTxt === wasmBeamTxt) spBeamMatches += 1;

      // Full FilePrefixHead.read (beam + applyWordList)
      const t0 = performance.now();
      const jsIds = jsReader.read(logits, rows, steps);
      const jsMs = performance.now() - t0;

      const t1 = performance.now();
      const wasmIds = wasmReader.read(logits, rows, steps);
      const wasmMs = performance.now() - t1;

      const jsTxt = acousticToLexical(jsReader.textOf(jsIds));
      const wasmTxt = acousticToLexical(wasmReader.textOf(wasmIds));
      if (jsTxt === wasmTxt) {
        spMatches += 1;
      } else if (mismatches.length < 25) {
        mismatches.push({ split: sp, id: it.id, js: jsTxt, wasm: wasmTxt, jsBeam: jsBeamTxt, wasmBeam: wasmBeamTxt });
      }

      spAudioS += it.n / 100;
      spEncMs += encMs;
      spJsMs += jsMs;
      spWasmMs += wasmMs;
      spJsBeam += jsBeamMs;
      spWasmBeam += wasmBeamMs;
      if ((i + 1) % 100 === 0) console.error(`[p1:${sp}] ${i + 1}/${items.length}`);
    }

    bySplit[sp] = {
      clips: items.length,
      exact_matches: spMatches,
      beam_exact_matches: spBeamMatches,
      audio_s: Number(spAudioS.toFixed(2)),
      encoder_rtfx: Number((spAudioS / (spEncMs / 1000)).toFixed(2)),
      js_decode_ms: Number(spJsMs.toFixed(1)),
      wasm_decode_ms: Number(spWasmMs.toFixed(1)),
      decode_speedup: Number((spJsMs / Math.max(1e-6, spWasmMs)).toFixed(2)),
      beam_speedup: Number((spJsBeam / Math.max(1e-6, spWasmBeam)).toFixed(2)),
      js_total_rtfx: Number((spAudioS / ((spEncMs + spJsMs) / 1000)).toFixed(2)),
      wasm_total_rtfx: Number((spAudioS / ((spEncMs + spWasmMs) / 1000)).toFixed(2)),
    };
    totalClips += items.length;
    exactMatches += spMatches;
    beamOnlyExactMatches += spBeamMatches;
    totalAudioS += spAudioS;
    totalEncMs += spEncMs;
    totalJsDecMs += spJsMs;
    totalWasmDecMs += spWasmMs;
    totalJsBeamMs += spJsBeam;
    totalWasmBeamMs += spWasmBeam;
  }

  // 3. Live open-word + N-best parity smoke check on 15s clip
  const liveJs = new LivePrefixReader({ ...card.head, no_sound_score: card.live_reader.blank_penalty }, headBuf, card.pieces, wordList, card.words);
  liveJs.useContext(wordCtx, card.context);
  exactProjection(liveJs, headProjMod);
  const liveWasm = new LivePrefixReader({ ...card.head, no_sound_score: card.live_reader.blank_penalty }, headBuf, card.pieces, wordList, card.words);
  liveWasm.useContext(wordCtx, card.context);
  attachWasmBeam(liveWasm, beamWasmMod, ctxBuf, { useHead: true, acousticToLexical });

  let liveExactMatch = false;
  let nbestTop1Match = false;
  let nbestCountMatch = false;
  {
    const inp = new ort.Tensor("float32", mel15, [1, c15.n, N_MELS]);
    const out = await session.run({ mel: inp });
    const logits = new Float32Array(out.logits.data);
    const rows = new Float32Array(out.rows.data);
    const steps = out.logits.dims[1];
    inp.dispose(); out.logits.dispose(); out.rows.dispose();

    const half = Math.floor(steps / 2);
    const hist = { last: [0, 0], prev: 0, priorTail: [] };
    const p1Js = liveJs.readHead(logits.subarray(0, half * card.pieces.length), rows.subarray(0, half * 160), half, null, hist);
    const p1Wasm = liveWasm.readHead(logits.subarray(0, half * card.pieces.length), rows.subarray(0, half * 160), half, null, hist);
    const hist2 = { last: p1Js.length >= 2 ? p1Js.slice(-2) : [0, 0], prev: 0, priorTail: p1Js.slice(-24) };
    liveJs.finishOpen = true;
    liveWasm.finishOpen = true;
    const p2Js = liveJs.readHead(logits.subarray(half * card.pieces.length), rows.subarray(half * 160), steps - half, null, hist2);
    const p2Wasm = liveWasm.readHead(logits.subarray(half * card.pieces.length), rows.subarray(half * 160), steps - half, null, hist2);
    liveExactMatch = JSON.stringify(p1Js) === JSON.stringify(p1Wasm) && JSON.stringify(p2Js) === JSON.stringify(p2Wasm);

    const nbJs = jsReader.readWithNBest(logits, rows, steps, { nbest: 8 });
    const nbWasm = wasmReader.readWithNBest(logits, rows, steps, { nbest: 8 });
    nbestTop1Match = nbJs.diagnosticText === nbWasm.diagnosticText && nbJs.nbest.candidates[0]?.lexicalText === nbWasm.nbest.candidates[0]?.lexicalText;
    nbestCountMatch = nbJs.nbest.effectiveK === nbWasm.nbest.effectiveK;
  }

  const memEnd = memSnap();
  if (memEnd.rss_mib > peakRss) peakRss = memEnd.rss_mib;

  const overallDecodeSpeedup = Number((totalJsDecMs / Math.max(1e-6, totalWasmDecMs)).toFixed(2));
  const overallBeamSpeedup = Number((totalJsBeamMs / Math.max(1e-6, totalWasmBeamMs)).toFixed(2));
  const goGatePass = exactMatches === totalClips && overallDecodeSpeedup >= 2.0 && liveExactMatch && nbestTop1Match;

  const report = {
    schema: "tiny-eco-fr-p1-wasm-beam-gate-v1",
    model: cfg.model,
    graph: cfg.graph,
    total_clips: totalClips,
    exact_top1_matches: exactMatches,
    exact_top1_parity_pct: Number(((100 * exactMatches) / Math.max(1, totalClips)).toFixed(3)),
    beam_exact_matches: beamOnlyExactMatches,
    overall_decode_speedup: overallDecodeSpeedup,
    overall_beam_speedup: overallBeamSpeedup,
    overall_js_total_rtfx: Number((totalAudioS / ((totalEncMs + totalJsDecMs) / 1000)).toFixed(2)),
    overall_wasm_total_rtfx: Number((totalAudioS / ((totalEncMs + totalWasmDecMs) / 1000)).toFixed(2)),
    live_mode_exact_match: liveExactMatch,
    nbest_top1_match: nbestTop1Match,
    nbest_count_match: nbestCountMatch,
    go_gate_pass: goGatePass,
    wasm_beam_memory_mib: Number((wasmBeam.heapBytes() / 1048576).toFixed(2)),
    wasm_beam_stats: {
      ...wasmBeam.stats,
      ctx_cache_hits: wasmBeam.k.ctx_cache_hits(),
      ctx_cache_misses: wasmBeam.k.ctx_cache_misses(),
    },
    memory: {
      baseline: memBaseline,
      after_ort_load: memAfterOrt,
      after_wasm_reader_load: memAfterWasmReader,
      end: memEnd,
      peak_rss_mib: peakRss,
      incremental_rss_mib: Number((peakRss - memBaseline.rss_mib).toFixed(2)),
    },
    duration_profiles: durBench,
    by_split: bySplit,
    mismatches,
  };

  if (cfg.out) {
    fs.mkdirSync(path.dirname(path.resolve(cfg.out)), { recursive: true });
    fs.writeFileSync(path.resolve(cfg.out), JSON.stringify(report, null, 2) + "\n");
  }
  console.log(JSON.stringify(report, null, 2));
  await session.release();
  if (!goGatePass) process.exit(2);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
