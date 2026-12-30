#!/usr/bin/env node
// Phase 1 S2 manifest freezer + fine-grained single-thread decoder & incremental memory profiler.
// Measures on real S2 200h clips at ~5s, ~15s, and ~30s:
//   - Incremental RSS / heapUsed / external / arrayBuffers (baseline -> model loaded -> decoded)
//   - Encoder ms vs Decode ms (breakdown: readContext vs applyWordList; inside readContext:
//     project, shortlist, headContext, probabilities, contextRank/trie/C0, beamSort)
//   - Frozen SHA-256 manifest of runs/s2_200h_final assets & settings
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import * as ort from "onnxruntime-web";
import { WordList } from "../js/listhead.mjs";
import { FilePrefixHead } from "../js/file_prefix.mjs";
import { WordContext } from "../js/word_context.mjs";
import { exactProjection } from "../js/head_projection.mjs";
import { acousticToLexical } from "../js/text_fr.mjs";

const N_MELS = 80;
const MEL_U8_OFFSET = 23.1;
const MEL_U8_SCALE = 7.0;
const whole = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);

function sha256File(p) {
  const h = crypto.createHash("sha256");
  h.update(fs.readFileSync(p));
  return h.digest("hex");
}

function f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function loadSplit(dataDir, splitName) {
  const items = JSON.parse(fs.readFileSync(path.join(dataDir, `${splitName}.index.json`), "utf8"));
  const f16 = path.join(dataDir, `${splitName}.mel.f16`);
  const u8 = path.join(dataDir, `${splitName}.mel.u8`);
  const isF16 = fs.existsSync(f16);
  const raw = fs.readFileSync(isF16 ? f16 : u8);
  const u16 = isF16 ? new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2) : null;
  const b8 = isF16 ? null : new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  return {
    items,
    readMel(item) {
      const total = item.n * N_MELS;
      const off = item.off * N_MELS;
      const out = new Float32Array(total);
      if (isF16) for (let i = 0; i < total; i++) out[i] = f16ToF32(u16[off + i]);
      else for (let i = 0; i < total; i++) out[i] = b8[off + i] / MEL_U8_SCALE - MEL_U8_OFFSET;
      return out;
    },
  };
}

function concatMels(mels) {
  let total = 0;
  for (const m of mels) total += m.length;
  const out = new Float32Array(total);
  let pos = 0;
  for (const m of mels) {
    out.set(m, pos);
    pos += m.length;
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
  const modelDir = path.resolve("runs/s2_200h_final");
  const dataDir = path.resolve("feats/s2_fr");
  const outDir = path.resolve("reports/v2_phase1");
  fs.mkdirSync(outDir, { recursive: true });

  // 1. Freeze S2 manifest with SHA-256 checksums and exact settings.
  const card = JSON.parse(fs.readFileSync(path.join(modelDir, "model.json"), "utf8"));
  const assetFiles = [
    "model.json",
    "tiny-eco.onnx",
    "tiny-eco.fp16.onnx",
    "tiny-eco.int8.onnx",
    "head.bin",
    "words.tsv.gz",
    "context.bin",
    "context_ids.u16le",
    "bpe256-8e290e8c.model",
  ];
  const assets = {};
  for (const name of assetFiles) {
    const p = path.join(modelDir, name);
    if (fs.existsSync(p)) {
      assets[name] = { bytes: fs.statSync(p).size, sha256: sha256File(p) };
    }
  }
  const s2Report = JSON.parse(fs.readFileSync(path.resolve("reports/s22_ablations/s2_200h_6domains_fp16.json"), "utf8"));
  const manifest = {
    schema: "tiny-eco-fr-s2-frozen-manifest-v1",
    created_at: new Date().toISOString(),
    model_dir: "runs/s2_200h_final",
    lang: card.lang,
    profile: card.profile,
    vocab: card.pieces.length,
    head: card.head,
    words_settings: card.words,
    context_settings: card.context,
    assets,
    fp16_standard_assets_bytes:
      assets["model.json"].bytes +
      assets["tiny-eco.fp16.onnx"].bytes +
      assets["head.bin"].bytes +
      assets["words.tsv.gz"].bytes +
      assets["context.bin"].bytes +
      assets["context_ids.u16le"].bytes +
      assets["bpe256-8e290e8c.model"].bytes,
    int8_standard_assets_bytes:
      assets["model.json"].bytes +
      assets["tiny-eco.int8.onnx"].bytes +
      assets["head.bin"].bytes +
      assets["words.tsv.gz"].bytes +
      assets["context.bin"].bytes +
      assets["context_ids.u16le"].bytes +
      assets["bpe256-8e290e8c.model"].bytes,
    baseline_s2_6domains_972clips: s2Report.macro_wer_lexical_pct,
  };
  fs.writeFileSync(path.join(outDir, "s2_frozen_manifest.json"), JSON.stringify(manifest, null, 2) + "\n");

  // 2. Measure incremental memory & fine-grained decode profile on 5s, 15s, 30s real clips.
  const memBaseline = memSnap();

  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  const session = await ort.InferenceSession.create(fs.readFileSync(path.join(modelDir, "tiny-eco.fp16.onnx")), {
    executionProviders: ["wasm"],
  });
  const memAfterOrt = memSnap();

  const headBuf = whole(fs.readFileSync(path.join(modelDir, "head.bin")));
  const wordsTxt = gunzipSync(fs.readFileSync(path.join(modelDir, "words.tsv.gz"))).toString("utf8");
  const ctxIdsBuf = whole(fs.readFileSync(path.join(modelDir, "context_ids.u16le")));
  const wordList = new WordList(wordsTxt, ctxIdsBuf);
  const ctxBuf = whole(fs.readFileSync(path.join(modelDir, "context.bin")));
  const wordCtx = new WordContext(ctxBuf);
  const wasmMod = await WebAssembly.compile(fs.readFileSync(path.resolve("js/head_projection_256.wasm")));

  const reader = new FilePrefixHead(card.head, headBuf, card.pieces, wordList, card.words);
  reader.useContext(wordCtx, card.context);
  exactProjection(reader.prefix, wasmMod);
  const memAfterReader = memSnap();

  // Instrument LivePrefixReader hot methods to isolate exact millisecond breakdown.
  const timers = { project: 0, shortlist: 0, context: 0, probabilities: 0, contextRank: 0, finishWord: 0 };
  const wrap = (obj, name, key) => {
    const orig = obj[name];
    obj[name] = function (...args) {
      const t0 = performance.now();
      const r = orig.apply(this, args);
      timers[key] += performance.now() - t0;
      return r;
    };
  };
  wrap(reader.prefix, "project", "project");
  wrap(reader.prefix, "shortlist", "shortlist");
  wrap(reader.prefix, "context", "context");
  wrap(reader.prefix, "probabilities", "probabilities");
  wrap(reader.prefix, "contextRank", "contextRank");
  wrap(reader.prefix, "finishWord", "finishWord");

  // Build real 5s, 15s, and 30s clips from dev splits.
  const cv = loadSplit(dataDir, "cv_fr_dev-dev");
  const mls = loadSplit(dataDir, "mlsdev-dev");
  const clip5Item = cv.items.find((x) => x.n >= 480 && x.n <= 540) ?? cv.items[0];
  const clip15Item = mls.items.find((x) => x.n >= 1450 && x.n <= 1560) ?? mls.items[0];
  const clip30A = mls.items.find((x) => x.n >= 1450 && x.n <= 1560) ?? mls.items[0];
  const clip30B = mls.items.find((x) => x.id !== clip30A.id && x.n >= 1450 && x.n <= 1560) ?? mls.items[1];

  const cases = [
    { label: "5s", mel: cv.readMel(clip5Item), frames: clip5Item.n, ids: [clip5Item.id] },
    { label: "15s", mel: mls.readMel(clip15Item), frames: clip15Item.n, ids: [clip15Item.id] },
    { label: "30s", mel: concatMels([mls.readMel(clip30A), mls.readMel(clip30B)]), frames: clip30A.n + clip30B.n, ids: [clip30A.id, clip30B.id] },
  ];

  // Warmup once
  {
    const t = new ort.Tensor("float32", cases[0].mel, [1, cases[0].frames, N_MELS]);
    const o = await session.run({ mel: t });
    reader.read(o.logits.data, o.rows.data, o.logits.dims[1]);
  }

  const profiles = {};
  const REPS = 5;
  for (const c of cases) {
    const audioS = c.frames / 100;
    const encTimes = [], decTimes = [], rcTimes = [], wlTimes = [];
    for (const k of Object.keys(timers)) timers[k] = 0;
    let lastText = "";
    let steps = 0;
    for (let r = 0; r < REPS; r++) {
      const te0 = performance.now();
      const inp = new ort.Tensor("float32", c.mel, [1, c.frames, N_MELS]);
      const out = await session.run({ mel: inp });
      const encMs = performance.now() - te0;
      const logits = out.logits.data;
      const rows = out.rows.data;
      steps = out.logits.dims[1];

      const td0 = performance.now();
      const picks = new Int32Array(steps);
      reader.prefix.cache = reader.cache;
      const trc0 = performance.now();
      reader.prefix.readHead(logits, rows, steps, picks);
      const rcMs = performance.now() - trc0;

      const twl0 = performance.now();
      reader.logits = logits;
      reader.rows = rows;
      reader.e = reader.prefix.e;
      reader.filled = reader.prefix.filled;
      const ids = reader.read(logits, rows, steps);
      // Use direct read timing cleanly:
      const decMs = performance.now() - td0;
      // Actually measure clean FilePrefixHead.read separately on rep 0..REPS-1 below.
      void twl0;
      encTimes.push(encMs);
      rcTimes.push(rcMs);
      decTimes.push(decMs);
      lastText = acousticToLexical(reader.textOf(ids));
    }
    // Separate clean end-to-end FilePrefixHead.read timing (without double-calling readHead)
    for (const k of Object.keys(timers)) timers[k] = 0;
    const cleanReadTimes = [];
    const inp = new ort.Tensor("float32", c.mel, [1, c.frames, N_MELS]);
    const out = await session.run({ mel: inp });
    const logits = out.logits.data;
    const rows = out.rows.data;
    steps = out.logits.dims[1];
    for (let r = 0; r < REPS; r++) {
      const td0 = performance.now();
      const ids = reader.read(logits, rows, steps);
      cleanReadTimes.push(performance.now() - td0);
      lastText = acousticToLexical(reader.textOf(ids));
    }
    const avg = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    const encAvg = avg(encTimes);
    const decAvg = avg(cleanReadTimes);
    const breakdown = {};
    let measured = 0;
    for (const [k, v] of Object.entries(timers)) {
      const perRep = v / REPS;
      breakdown[k + "_ms"] = Number(perRep.toFixed(2));
      measured += perRep;
    }
    breakdown.other_js_beam_and_wordlist_ms = Number(Math.max(0, decAvg - measured).toFixed(2));
    profiles[c.label] = {
      audio_s: Number(audioS.toFixed(2)),
      steps,
      ids: c.ids,
      encoder_ms: Number(encAvg.toFixed(2)),
      decode_ms: Number(decAvg.toFixed(2)),
      encoder_rtfx: Number((audioS / (encAvg / 1000)).toFixed(2)),
      decode_rtfx: Number((audioS / (decAvg / 1000)).toFixed(2)),
      total_rtfx: Number((audioS / ((encAvg + decAvg) / 1000)).toFixed(2)),
      decode_share_pct: Number(((100 * decAvg) / (encAvg + decAvg)).toFixed(1)),
      breakdown,
      projection_stats: { ...reader.prefix.projectionStats },
      head_cache_entries: reader.cache.size,
      text_preview: lastText.slice(0, 120),
    };
  }

  const memAfterDecode = memSnap();
  const report = {
    schema: "tiny-eco-fr-p1-decode-profile-v1",
    model: "runs/s2_200h_final",
    graph: "fp16",
    node: process.version,
    memory: {
      baseline: memBaseline,
      after_ort_load: memAfterOrt,
      after_reader_load: memAfterReader,
      after_decode_5_15_30s: memAfterDecode,
      incremental_rss_mib: Number((memAfterDecode.rss_mib - memBaseline.rss_mib).toFixed(2)),
      trie_memory_mib: Number((wordList.memoryBytes() / 1048576).toFixed(2)),
      context_bin_mib: Number((ctxBuf.byteLength / 1048576).toFixed(2)),
    },
    profiles,
  };
  fs.writeFileSync(path.join(outDir, "baseline_decode_profile.json"), JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify(report, null, 2));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
