#!/usr/bin/env node
// Frozen-logits audit evaluator (zero GPU):
//   1. Exact full-chain INT8 WER + single-thread WASM RTFx across C0 table sizes (10 / 8.8 / 7 / 5 MB),
//      evaluating BOTH `WASM beam + C0` and `WASM beam + C0 + HomophoneBiGRU` on identical frozen encoder logits!
//   2. 40ms / 80ms window phase-shift sweep (0..7 mel frames = 0..70 ms leading silence) on stratified 6-domain subset.
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import * as ort from "onnxruntime-web";
import { FilePrefixHead } from "../js/file_prefix.mjs";
import { WordList } from "../js/listhead.mjs";
import { WordContext } from "../js/word_context.mjs";
import { attachWasmBeam } from "../js/beam_decoder.mjs";
import { acousticToLexical } from "../js/text_fr.mjs";
import { HomophoneBiGRU, parseWordsTsvCounts, applyHomophoneStack } from "../js/homophone_bigru.mjs";

const N_MELS = 80;
const MEL_U8_OFFSET = 23.1;
const MEL_U8_SCALE = 7.0;
const whole = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);

function makeDummyHeadMeta(vocab, blankPenalty = 0.75) {
  const D = 4, J = 4, P = 4, K = 2, G = 2;
  const tensors = [
    { name: "enc.weight", shape: [J, D] }, { name: "enc.bias", shape: [J] },
    { name: "out.weight", shape: [vocab, J] }, { name: "out.bias", shape: [vocab] },
    { name: "flag.weight", shape: [2, J] }, { name: "emb.weight", shape: [vocab, P] },
    { name: "ctx.weight", shape: [P, K * P] }, { name: "ctx.bias", shape: [P] },
    { name: "dec.weight", shape: [J, P] }, { name: "dec.bias", shape: [J] },
  ];
  let total = 0;
  for (const t of tensors) total += t.shape.reduce((a, b) => a * b, 1);
  return { meta: { k: K, groups: G, no_sound_score: blankPenalty, tensors }, weights: new ArrayBuffer(total * 4) };
}

function editDist(a, b) {
  const m = a.length, n = b.length;
  let prev = new Int32Array(n + 1);
  let cur = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    cur[0] = i;
    const ai = a[i - 1];
    for (let j = 1; j <= n; j++) {
      const sub = prev[j - 1] + (ai === b[j - 1] ? 0 : 1);
      const del = prev[j] + 1;
      const ins = cur[j - 1] + 1;
      cur[j] = sub < del ? (sub < ins ? sub : ins) : (del < ins ? del : ins);
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  return prev[n];
}

function f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function loadClipsFromNbest(nbestPath, featsDir) {
  const rows = fs.readFileSync(nbestPath, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const bySplit = new Map();
  for (const r of rows) {
    if (!bySplit.has(r.split)) bySplit.set(r.split, []);
    bySplit.get(r.split).push(r);
  }
  const clips = [];
  for (const [split, list] of bySplit.entries()) {
    const idx = JSON.parse(fs.readFileSync(path.join(featsDir, `${split}.index.json`), "utf8"));
    const byId = new Map(idx.map((it) => [String(it.id), it]));
    const u8Path = path.join(featsDir, `${split}.mel.u8`);
    const f16Path = path.join(featsDir, `${split}.mel.f16`);
    const isU8 = fs.existsSync(u8Path);
    const melBuf = fs.readFileSync(isU8 ? u8Path : f16Path);
    const melU16 = isU8 ? null : new Uint16Array(melBuf.buffer, melBuf.byteOffset, melBuf.byteLength >> 1);
    for (const r of list) {
      const it = byId.get(String(r.id));
      if (!it) throw new Error(`Missing clip id ${r.id} in ${split}`);
      const off = it.off * N_MELS;
      const len = it.n * N_MELS;
      const mel = new Float32Array(len);
      if (isU8) {
        for (let i = 0; i < len; i++) mel[i] = melBuf[off + i] / MEL_U8_SCALE - MEL_U8_OFFSET;
      } else {
        for (let i = 0; i < len; i++) mel[i] = f16ToF32(melU16[off + i]);
      }
      clips.push({
        split,
        id: String(r.id),
        n: it.n,
        seconds: it.n * 0.01,
        mel,
        ref: r.ref_lexical.split(/\s+/).filter(Boolean),
      });
    }
  }
  return clips;
}

function summarize(clips, hyps) {
  const byS = new Map();
  let te = 0, tw = 0;
  for (let i = 0; i < clips.length; i++) {
    const c = clips[i];
    const hw = hyps[i].split(/\s+/).filter(Boolean);
    const e = editDist(c.ref, hw);
    const w = c.ref.length;
    te += e; tw += w;
    if (!byS.has(c.split)) byS.set(c.split, [0, 0]);
    const st = byS.get(c.split);
    st[0] += e; st[1] += w;
  }
  const sp = {};
  for (const [s, [e, w]] of [...byS.entries()].sort()) sp[s] = Number((100 * e / Math.max(1, w)).toFixed(3));
  const vals = Object.values(sp);
  return {
    macro_wer_pct: Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(3)),
    micro_wer_pct: Number((100 * te / Math.max(1, tw)).toFixed(3)),
    errors: te,
    words: tw,
    by_split: sp,
  };
}

async function main() {
  const modelDir = "/tmp/p3_pure_ctc_int8_qa";
  const featsDir = "/Users/yoch/dev/tiny-eco/feats/s2_fr";
  const nbestPath = "/Users/yoch/dev/tiny-eco/runs/v2_p3_eval_jsonl/p3_mvq_20k_nbest.jsonl";
  const outJson = "reports/audit_41c1b01/frozen_c0_and_phase_audit.json";

  const card = JSON.parse(fs.readFileSync(path.join(modelDir, "model.json"), "utf8"));
  const wordsTsv = gunzipSync(fs.readFileSync(path.join(modelDir, card.words.file))).toString("utf8");
  const words = new WordList(wordsTsv);
  const beamMod = new WebAssembly.Module(fs.readFileSync(path.resolve("js/beam_decoder.wasm")));
  const bigruBytes = fs.readFileSync(path.join(modelDir, card.homophone_bigru.file));
  const bigru = new HomophoneBiGRU(bigruBytes, parseWordsTsvCounts(wordsTsv));

  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(fs.readFileSync(path.join(modelDir, card.files.int8)), {
    executionProviders: ["wasm"],
  });

  const clips = loadClipsFromNbest(nbestPath, featsDir);
  const totalSec = clips.reduce((a, c) => a + c.seconds, 0);

  // 1. Run frozen INT8 encoder ONCE across all 972 clips!
  const encLogits = [];
  const tEnc0 = performance.now();
  for (const c of clips) {
    const input = new ort.Tensor("float32", c.mel, [1, c.n, N_MELS]);
    const { logits } = await session.run({ mel: input });
    encLogits.push({ data: Float32Array.from(logits.data), steps: logits.dims[1] });
  }
  const encMs = performance.now() - tEnc0;
  const encRtfx = (totalSec * 1000) / encMs;
  console.error(`[enc] ${clips.length} clips (${totalSec.toFixed(1)}s) in ${(encMs / 1000).toFixed(2)}s -> ${encRtfx.toFixed(1)}x 1t WASM`);

  // 2. Sweep C0 sizes on IDENTICAL frozen INT8 encoder logits (beam+C0 AND beam+C0+Bi-GRU)
  const c0Specs = [
    { label: "c0_10.0mb", path: "/Users/yoch/dev/tiny-eco/runs/s2_200h_lm/context_c0.bin" },
    { label: "c0_8.8mb",  path: "/tmp/audit_c0_8m8/context_c0.bin" },
    { label: "c0_7.0mb",  path: "/tmp/audit_c0_7m0/context_c0.bin" },
    { label: "c0_5.0mb",  path: "/Users/yoch/dev/tiny-eco/runs/v2_p2_lm5m/context_c0.bin" },
  ];
  const dummy = makeDummyHeadMeta(card.pieces.length, card.file_reader?.blank_penalty ?? 0.75);
  const c0Results = {};

  for (const sp of c0Specs) {
    if (!fs.existsSync(sp.path)) {
      c0Results[sp.label] = { missing: sp.path };
      continue;
    }
    const ctxRaw = fs.readFileSync(sp.path);
    const ctxBuf = whole(ctxRaw);
    const wordCtx = new WordContext(ctxBuf);
    const fh = new FilePrefixHead(dummy.meta, dummy.weights, card.pieces, words, card.words, card.file_reader?.blank_penalty ?? 0.75);
    fh.useContext(wordCtx, card.context);
    fh.pureCtc = true;
    fh.prefix.pureCtc = true;
    attachWasmBeam(fh.prefix, beamMod, ctxBuf, { useHead: false, acousticToLexical, dictationHead: fh });

    const beamHyps = [];
    const stackHyps = [];
    let beamMs = 0, bigruMs = 0, totalEdits = 0;
    for (let i = 0; i < clips.length; i++) {
      const { data, steps } = encLogits[i];
      const tb0 = performance.now();
      const out = fh.readWithNBest(data, null, steps, { nbest: 8, metric: "lexical" });
      beamMs += performance.now() - tb0;
      const finLex = acousticToLexical(out.text);
      beamHyps.push(finLex);

      const tg0 = performance.now();
      // Use verified joint OOF typical weights from Phase 3 (wHom=0.0, wGen=0.5, wFin=0.3, tau=2.5) AND production (0.6,0.2,0.6,1.5)
      const res = applyHomophoneStack(bigru, out.nbest?.candidates ?? [], finLex, {
        wHom: 0.0, wGen: 0.5, wFin: 0.3, tau: 2.5, minWordCount: 25,
      });
      bigruMs += performance.now() - tg0;
      totalEdits += res.edits.length;
      stackHyps.push(res.text);
    }
    const totBeamMs = encMs + beamMs;
    const totStackMs = encMs + beamMs + bigruMs;
    c0Results[sp.label] = {
      bytes: ctxRaw.length,
      mb: Number((ctxRaw.length / 1e6).toFixed(2)),
      beam_c0: summarize(clips, beamHyps),
      full_stack_int8_js: summarize(clips, stackHyps),
      timing: {
        enc_ms: Number(encMs.toFixed(1)),
        beam_ms: Number(beamMs.toFixed(1)),
        bigru_ms: Number(bigruMs.toFixed(1)),
        enc_rtfx: Number(encRtfx.toFixed(1)),
        beam_c0_rtfx: Number(((totalSec * 1000) / totBeamMs).toFixed(1)),
        full_stack_rtfx: Number(((totalSec * 1000) / totStackMs).toFixed(1)),
        bigru_edits: totalEdits,
        wasm_fallback_calls: fh.prefix.wasmBeam.stats.fallbackCalls,
      },
    };
    console.error(`[${sp.label}] beam=${c0Results[sp.label].beam_c0.macro_wer_pct}% | stack=${c0Results[sp.label].full_stack_int8_js.macro_wer_pct}% | full_RTFx=${c0Results[sp.label].timing.full_stack_rtfx}x`);
  }

  // 3. 40ms / 80ms window phase-shift sweep (0..7 mel frames = 0..70 ms) on stratified 180 clips (30/domain)
  const bySplitCount = new Map();
  const phaseClips = [];
  for (const c of clips) {
    const k = bySplitCount.get(c.split) ?? 0;
    if (k < 30) {
      phaseClips.push(c);
      bySplitCount.set(c.split, k + 1);
    }
  }
  const ctx10 = whole(fs.readFileSync("/Users/yoch/dev/tiny-eco/runs/s2_200h_lm/context_c0.bin"));
  const fh10 = new FilePrefixHead(dummy.meta, dummy.weights, card.pieces, words, card.words, card.file_reader?.blank_penalty ?? 0.75);
  fh10.useContext(new WordContext(ctx10), card.context);
  fh10.pureCtc = true; fh10.prefix.pureCtc = true;
  attachWasmBeam(fh10.prefix, beamMod, ctx10, { useHead: false, acousticToLexical, dictationHead: fh10 });

  const phaseResults = [];
  let baseHyps = null;
  for (let shiftFrames = 0; shiftFrames < 8; shiftFrames++) {
    const hyps = [];
    for (const c of phaseClips) {
      let mel = c.mel;
      let n = c.n;
      if (shiftFrames > 0) {
        n = c.n + shiftFrames;
        mel = new Float32Array(n * N_MELS);
        // Repeat clip's first frame (quiet lead-in floor) for leading phase shift
        for (let f = 0; f < shiftFrames; f++) mel.set(c.mel.subarray(0, N_MELS), f * N_MELS);
        mel.set(c.mel, shiftFrames * N_MELS);
      }
      const { logits } = await session.run({ mel: new ort.Tensor("float32", mel, [1, n, N_MELS]) });
      const ids = fh10.read(logits.data, null, logits.dims[1]);
      hyps.push(acousticToLexical(fh10.textOf(ids)));
    }
    if (!baseHyps) baseHyps = hyps;
    let diffWords = 0, baseWords = 0;
    for (let i = 0; i < phaseClips.length; i++) {
      const bw = baseHyps[i].split(/\s+/).filter(Boolean);
      const hw = hyps[i].split(/\s+/).filter(Boolean);
      diffWords += editDist(bw, hw);
      baseWords += bw.length;
    }
    const st = summarize(phaseClips, hyps);
    phaseResults.push({
      shift_frames: shiftFrames,
      shift_ms: shiftFrames * 10,
      phase_40ms: shiftFrames % 4,
      phase_80ms: shiftFrames % 8,
      macro_wer_pct: st.macro_wer_pct,
      micro_wer_pct: st.micro_wer_pct,
      delta_vs_0ms_macro_pp: Number((st.macro_wer_pct - (phaseResults[0]?.macro_wer_pct ?? st.macro_wer_pct)).toFixed(3)),
      delta_vs_0ms_micro_pp: Number((st.micro_wer_pct - (phaseResults[0]?.micro_wer_pct ?? st.micro_wer_pct)).toFixed(3)),
      word_churn_vs_0ms_pct: Number((100 * diffWords / Math.max(1, baseWords)).toFixed(2)),
    });
  }

  const report = {
    schema: "tiny-eco-fr-audit-41c1b01-frozen-logits-v1",
    model: "p3_mvq_20k pure-CTC INT8 (11.06 MB, Conv1d->Linear)",
    clips: clips.length,
    audio_seconds: Number(totalSec.toFixed(1)),
    c0_sweep: c0Results,
    phase_40_80ms_180clips: phaseResults,
  };
  fs.writeFileSync(outJson, JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify(report, null, 2));
  await session.release();
}

main().catch((e) => { console.error(e); process.exit(1); });
