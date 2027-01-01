#!/usr/bin/env node
// Evaluate Phase 2 challenger: cache-free FactorizedHead(k=4) at identical beam=16 + trie 131k + C0 10 MB
// on ALL 972 frozen S2 dev clips, and merge predictions with p2_baselines_972.jsonl for paired bootstrap!
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import * as ort from "onnxruntime-web";
import { WordList } from "../js/listhead.mjs";
import { FilePrefixHead } from "../js/file_prefix.mjs";
import { WordContext } from "../js/word_context.mjs";
import { attachWasmBeam } from "../js/beam_decoder.mjs";
import { acousticToLexical } from "../js/text_fr.mjs";

const N_MELS = 80;
const MEL_U8_OFFSET = 23.1;
const MEL_U8_SCALE = 7.0;
const whole = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);

function parseArgs(argv) {
  const cfg = {
    model: "runs/s2_200h_final",
    k4Dir: "runs/v2_p2_k4_head",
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
    residualScale: 0.5,
    basePerClip: null,
    out: "reports/v2_phase2/p2_k4_head_eval.json",
    perClipOut: null,
    nbestOut: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--model") cfg.model = argv[++i];
    else if (a === "--k4-dir") cfg.k4Dir = argv[++i];
    else if (a === "--data") cfg.data = argv[++i];
    else if (a === "--scale") cfg.residualScale = parseFloat(argv[++i]);
    else if (a === "--base-per-clip") cfg.basePerClip = argv[++i];
    else if (a === "--out") cfg.out = argv[++i];
    else if (a === "--per-clip-out") cfg.perClipOut = argv[++i];
    else if (a === "--nbest-out") cfg.nbestOut = argv[++i];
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

function loadK4Head(k4Dir, residualScale, blankPenalty) {
  const meta = JSON.parse(fs.readFileSync(path.join(k4Dir, "k4_head.json"), "utf8"));
  const raw = whole(fs.readFileSync(path.join(k4Dir, "k4_head.bin")));
  const all = new Float32Array(raw);
  const t = {};
  for (const x of meta.tensors) {
    const sz = x.shape.reduce((a, b) => a * b, 1);
    t[x.name] = all.subarray(x.offset, x.offset + sz);
  }
  return {
    meta,
    D: meta.d,
    J: meta.j,
    V: meta.v,
    k: meta.k,
    penalty: blankPenalty,
    we: t["enc.weight"],
    be: t["enc.bias"],
    wo: Float32Array.from(t["out.weight"], (v) => residualScale * v),
    bo: Float32Array.from(t["out.bias"], (v) => residualScale * v),
    fl: t["flag.weight"],
    decBias: t["dec_bias"],
    tables: [0, 1, 2, 3].map((i) => t[`tables.${i}.weight`]),
  };
}

function wordEdits(a, b) {
  const m = a.length, n = b.length;
  const prev = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    let diag = prev[0];
    prev[0] = i;
    for (let j = 1; j <= n; j++) {
      const cur = prev[j];
      prev[j] = Math.min(prev[j] + 1, prev[j - 1] + 1, diag + (a[i - 1] === b[j - 1] ? 0 : 1));
      diag = cur;
    }
  }
  return prev[n];
}

const splitWords = (s) => (s ? s.trim().split(/\s+/).filter(Boolean) : []);

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  const modelDir = path.resolve(cfg.model);
  const dataDir = path.resolve(cfg.data);

  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  const card = JSON.parse(fs.readFileSync(path.join(modelDir, "model.json"), "utf8"));
  const session = await ort.InferenceSession.create(fs.readFileSync(path.join(modelDir, card.files[cfg.graph])), {
    executionProviders: ["wasm"],
  });

  const headBuf = whole(fs.readFileSync(path.join(modelDir, card.head.file)));
  const wordsTxt = gunzipSync(fs.readFileSync(path.join(modelDir, card.words.file))).toString("utf8");
  const ctxIdsBuf = whole(fs.readFileSync(path.join(modelDir, card.context_ids.file)));
  const ctxBuf = whole(fs.readFileSync(path.join(modelDir, card.context.file)));
  const wl = new WordList(wordsTxt, ctxIdsBuf);
  const wc = new WordContext(ctxBuf);
  const beamMod = await WebAssembly.compile(fs.readFileSync(path.resolve("js/beam_decoder.wasm")));

  const k4 = loadK4Head(path.resolve(cfg.k4Dir), cfg.residualScale, card.file_reader.blank_penalty);

  // Build FilePrefixHead and swap its context() + weights to cache-free FactorizedHead(k=4)
  const r = new FilePrefixHead(card.head, headBuf, card.pieces, wl, card.words, card.file_reader.blank_penalty);
  r.k = 4;
  r.we = k4.we; r.be = k4.be; r.wo = k4.wo; r.bo = k4.bo; r.fl = k4.fl;
  r.context = (last) => {
    const d = new Float32Array(k4.J);
    d.set(k4.decBias);
    for (let p = 0; p < 4; p++) {
      const id = last[p] ?? 0;
      const tab = k4.tables[p];
      const off = id * k4.J;
      for (let j = 0; j < k4.J; j++) d[j] += tab[off + j];
    }
    return d;
  };
  r.useContext(wc, card.context);
  const wasmBeam = attachWasmBeam(r.prefix, beamMod, ctxBuf, { useHead: true, k4Head: k4, acousticToLexical, dictationHead: r });

  // Load existing baseline per-clip records to merge for paired bootstrap if provided
  const baseByKey = new Map();
  if (cfg.basePerClip && fs.existsSync(cfg.basePerClip)) {
    for (const ln of fs.readFileSync(cfg.basePerClip, "utf8").split("\n")) {
      if (!ln.trim()) continue;
      const o = JSON.parse(ln);
      if (!Number.isInteger(o.row_offset)) throw new Error(`${cfg.basePerClip}: row without row_offset (${o.split}, ${o.id})`);
      baseByKey.set(`${o.split}:${o.row_offset}`, o);
    }
  }

  const bySplit = {};
  const mergedLines = [];
  const nbestLines = [];

  for (const sp of cfg.splits) {
    const idxAll = JSON.parse(fs.readFileSync(path.join(dataDir, `${sp}.index.json`), "utf8"));
    const items = cfg.maxClips > 0 ? idxAll.slice(0, cfg.maxClips) : idxAll;
    let audioS = 0, encMs = 0, decMs = 0, err = 0, words = 0, o8Err = 0, bTop1Err = 0;

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const mel = readClipMel(dataDir, sp, it);
      const inp = new ort.Tensor("float32", mel, [1, it.n, N_MELS]);
      const te0 = performance.now();
      const out = await session.run({ mel: inp });
      encMs += performance.now() - te0;
      const logits = new Float32Array(out.logits.data);
      const rows = new Float32Array(out.rows.data);
      const steps = out.logits.dims[1];
      inp.dispose(); out.logits.dispose(); out.rows.dispose();

      audioS += it.n / 100;
      const refLex = acousticToLexical(it.text);
      const refW = splitWords(refLex);

      const t0 = performance.now();
      const res = r.readWithNBest(logits, rows, steps, { nbest: 8, metric: "lexical" });
      decMs += performance.now() - t0;

      const hypLex = acousticToLexical(res.text);
      err += wordEdits(refW, splitWords(hypLex));
      words += refW.length;

      const cands = res.nbest?.candidates ?? [];
      const bTop1 = cands[0]?.lexicalText ?? hypLex;
      const bE = wordEdits(refW, splitWords(bTop1));
      let minE = bE;
      for (const c of cands) {
        const d = wordEdits(refW, splitWords(c.lexicalText));
        if (d < minE) minE = d;
      }
      bTop1Err += bE;
      o8Err += minE;

      const baseRec = baseByKey.get(`${sp}:${it.off}`);
      if (baseRec && (String(baseRec.id) !== String(it.id) || baseRec.ref_lexical !== refLex)) throw new Error(`${sp}: offset ${it.off} is another clip in ${cfg.basePerClip}`);
      const rec = baseRec
        ? { ...baseRec, preds: { ...baseRec.preds, k4_c0_10m: hypLex } }
        : { split: sp, id: it.id, row_offset: it.off, ref_lexical: refLex, preds: { k4_c0_10m: hypLex } };
      mergedLines.push(JSON.stringify(rec));

      if (cfg.nbestOut) {
        nbestLines.push(JSON.stringify({
          split: sp, id: it.id, row_offset: it.off, n_frames: it.n, speaker_id: baseRec?.speaker_id ?? null, ref_lexical: refLex,
          systems: {
            k4_c0_10m: {
              final_text: hypLex,
              candidates: cands.map((c) => ({ rank: c.rank, text: c.lexicalText, score: c.score })),
            },
          },
        }));
      }
    }

    bySplit[sp] = {
      clips: items.length,
      audio_s: Number(audioS.toFixed(2)),
      wer_pct: Number(((100 * err) / Math.max(1, words)).toFixed(3)),
      errors: err,
      words,
      beam_top1_wer_pct: Number(((100 * bTop1Err) / Math.max(1, words)).toFixed(3)),
      oracle8_wer_pct: Number(((100 * o8Err) / Math.max(1, words)).toFixed(3)),
      decode_ms: Number(decMs.toFixed(1)),
      encoder_rtfx: Number((audioS / (encMs / 1000)).toFixed(2)),
      total_rtfx: Number((audioS / ((encMs + decMs) / 1000)).toFixed(2)),
    };
  }

  const macro = Number((cfg.splits.reduce((a, sp) => a + bySplit[sp].wer_pct, 0) / cfg.splits.length).toFixed(3));
  const totErr = cfg.splits.reduce((a, sp) => a + bySplit[sp].errors, 0);
  const totW = cfg.splits.reduce((a, sp) => a + bySplit[sp].words, 0);
  const micro = Number(((100 * totErr) / Math.max(1, totW)).toFixed(3));

  const report = {
    schema: "tiny-eco-fr-p2-k4-head-v1",
    k4_dir: cfg.k4Dir,
    k4_params: k4.meta.parameters,
    k4_bytes: k4.meta.bytes,
    residual_scale: cfg.residualScale,
    wasm_heap_mib: Number((wasmBeam.heapBytes() / (1024 * 1024)).toFixed(2)),
    macro_wer_pct: macro,
    micro_wer_pct: micro,
    by_split: bySplit,
  };
  if (cfg.perClipOut) {
    fs.mkdirSync(path.dirname(path.resolve(cfg.perClipOut)), { recursive: true });
    fs.writeFileSync(path.resolve(cfg.perClipOut), mergedLines.join("\n") + "\n");
  }
  if (cfg.nbestOut) {
    fs.mkdirSync(path.dirname(path.resolve(cfg.nbestOut)), { recursive: true });
    fs.writeFileSync(path.resolve(cfg.nbestOut), nbestLines.join("\n") + "\n");
  }
  fs.mkdirSync(path.dirname(path.resolve(cfg.out)), { recursive: true });
  fs.writeFileSync(path.resolve(cfg.out), JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify(report, null, 2));
  await session.release();
}

main().catch((e) => { console.error(e); process.exit(1); });
