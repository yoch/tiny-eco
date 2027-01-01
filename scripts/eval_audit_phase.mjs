#!/usr/bin/env node
// LOT E: controlled sensitivity to a leading shift of 0..150 ms (10 ms steps = 1 mel frame).
// Every condition decodes the SAME clips; only the lead-in changes.
//   --source mel    stored dev mels (972 clips, 6 domains), shift applied to the mel
//   --source wave   WAV files + references (--items JSON), shift applied to the samples AND to the mel of the same file
//   fills           zero = digital silence (mel floor ln 1e-10 = -23.026; zero samples)
//                   bg   = acoustic background (copy of the first frame; quietest 50 ms of the file, mirrored)
// Output: one JSONL row per clip with the greedy and full-stack (WASM beam + C0 + Bi-GRU) lexical texts.
import fs from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { gunzipSync } from "node:zlib";
import * as ort from "onnxruntime-web";
import { FilePrefixHead } from "../js/file_prefix.mjs";
import { WordList } from "../js/listhead.mjs";
import { WordContext } from "../js/word_context.mjs";
import { attachWasmBeam } from "../js/beam_decoder.mjs";
import { acousticToLexical } from "../js/text_fr.mjs";
import { greedyIds, piecesToText } from "../js/eco.js";
import { logMel } from "../js/mel.js";
import { HomophoneBiGRU, parseWordsTsvCounts, applyHomophoneStack } from "../js/homophone_bigru.mjs";
import { N_MELS, whole, makeDummyHeadMeta, loadClips } from "./audit_common.mjs";

const HOP = 160;
const MEL_FLOOR = Math.log(Math.fround(1e-10));
const { values: a } = parseArgs({ options: {
  model: { type: "string" }, graph: { type: "string", default: "int8" }, c0: { type: "string" },
  source: { type: "string", default: "mel" }, items: { type: "string" },
  nbest: { type: "string" }, "per-clip": { type: "string" }, feats: { type: "string" },
  fill: { type: "string", default: "bg" }, shifts: { type: "string", default: "0" }, "per-split": { type: "string", default: "Infinity" }, "skip-per-split": { type: "string", default: "0" }, out: { type: "string" },
} });

function shiftMel(mel, n, frames, fill) {
  if (!frames) return { mel, n };
  const out = new Float32Array((n + frames) * N_MELS);
  if (fill === "zero") out.fill(MEL_FLOOR, 0, frames * N_MELS);
  else for (let f = 0; f < frames; f++) out.set(mel.subarray(0, N_MELS), f * N_MELS);
  out.set(mel, frames * N_MELS);
  return { mel: out, n: n + frames };
}

function quietest(wave, len) {
  let best = 0, bestE = Infinity;
  for (let s = 0; s + len <= wave.length; s += HOP) {
    let e = 0;
    for (let i = 0; i < len; i++) e += wave[s + i] ** 2;
    if (e < bestE) { bestE = e; best = s; }
  }
  return wave.subarray(best, best + len);
}

function shiftWave(wave, samples, fill) {
  const out = new Float32Array(wave.length + samples);
  if (fill === "bg") {
    const q = quietest(wave, 800), period = 2 * (q.length - 1);
    for (let i = 0; i < samples; i++) { const j = i % period; out[i] = q[j < q.length ? j : period - j]; }
  }
  out.set(wave, samples);
  return out;
}

function readWav16k(file) {
  const b = fs.readFileSync(file);
  let p = 12, fmt = null;
  while (p + 8 <= b.length) {
    const id = b.toString("latin1", p, p + 4), size = b.readUInt32LE(p + 4);
    if (id === "fmt ") fmt = { ch: b.readUInt16LE(p + 10), sr: b.readUInt32LE(p + 12), bits: b.readUInt16LE(p + 22) };
    if (id === "data") {
      if (!fmt || fmt.ch !== 1 || fmt.sr !== 16000 || fmt.bits !== 16) throw new Error(`${file}: need 16 kHz mono PCM16`);
      const n = Math.min(size, b.length - p - 8) >> 1, w = new Float32Array(n);
      for (let i = 0; i < n; i++) w[i] = b.readInt16LE(p + 8 + 2 * i) / 32768;
      return w;
    }
    p += 8 + size + (size & 1);
  }
  throw new Error(`${file}: no data chunk`);
}

const card = JSON.parse(fs.readFileSync(path.join(a.model, "model.json"), "utf8"));
const tsv = gunzipSync(fs.readFileSync(path.join(a.model, card.words.file))).toString("utf8");
const ctx = whole(fs.readFileSync(a.c0));
const dummy = makeDummyHeadMeta(card.pieces.length, card.file_reader.blank_penalty);
const fh = new FilePrefixHead(dummy.meta, dummy.weights, card.pieces, new WordList(tsv), card.words, card.file_reader.blank_penalty);
fh.useContext(new WordContext(ctx), card.context);
fh.pureCtc = true; fh.prefix.pureCtc = true;
attachWasmBeam(fh.prefix, new WebAssembly.Module(fs.readFileSync(new URL("../js/beam_decoder.wasm", import.meta.url))), ctx,
  { useHead: false, acousticToLexical, dictationHead: fh });
const bigru = new HomophoneBiGRU(fs.readFileSync(path.join(a.model, "homophone_bigru.int8.bin")), parseWordsTsvCounts(tsv));
if (!bigru.attachWasm(fs.readFileSync(new URL("../js/homophone_bigru.wasm", import.meta.url)))) throw new Error("Bi-GRU WASM not attached");
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(fs.readFileSync(path.join(a.model, card.files[a.graph])), { executionProviders: ["wasm"] });

async function decode(mel, n) {
  const { logits } = await session.run({ mel: new ort.Tensor("float32", mel, [1, n, N_MELS]) });
  const [, steps, vocab] = logits.dims;
  const greedy = acousticToLexical(piecesToText(greedyIds(logits.data, steps, vocab, card.blank), card));
  const o = fh.readWithNBest(logits.data, null, steps, { nbest: 8, metric: "lexical" });
  const fin = acousticToLexical(o.text);
  const stack = applyHomophoneStack(bigru, o.nbest?.candidates ?? [], fin, { wHom: 0, wGen: 0.5, wFin: 0.3, tau: 2.5, minWordCount: 25 }).text;
  return { greedy, stack };
}

const clips = a.source === "mel"
  ? loadClips(a.nbest, a.feats, { perClipPath: a["per-clip"], perSplit: Number(a["per-split"]), skipPerSplit: Number(a["skip-per-split"]) })
  : JSON.parse(fs.readFileSync(a.items, "utf8")).slice(0, Number(a["per-split"])).map((it) => ({ ...it, wave: readWav16k(it.wav) }));
const rows = [];
for (const shift of a.shifts.split(",").map(Number)) {
  for (const [i, c] of clips.entries()) {
    const base = { graph: a.graph, fill: a.fill, shift_ms: shift * 10, i, split: c.split, id: c.id, row_offset: c.row_offset ?? null,
      speaker_id: c.speaker_id ?? null, ref_lexical: c.ref_lexical };
    if (a.source === "mel") {
      const s = shiftMel(c.mel, c.n, shift, a.fill);
      rows.push({ domain: "mel", ...base, ...(await decode(s.mel, s.n)) });
    } else {
      const m0 = logMel(c.wave);
      const s = shiftMel(m0.data, m0.frames, shift, a.fill);
      const w = logMel(shiftWave(c.wave, shift * HOP, a.fill));
      // Frames of the original audio, compared one by one: only those touching the junction may differ.
      let changed = 0, inner = 0;
      if (w.frames === s.n) {
        for (let f = shift; f < s.n; f++) {
          let d = 0;
          for (let k = 0; k < N_MELS; k++) d = Math.max(d, Math.abs(w.data[f * N_MELS + k] - s.mel[f * N_MELS + k]));
          if (d > 1e-3) changed++;
          if (f >= shift + 2) inner = Math.max(inner, d);
        }
      }
      rows.push({ domain: "mel", ...base, ...(await decode(s.mel, s.n)) });
      rows.push({ domain: "wave", ...base, ...(await decode(w.data, w.frames)), same_frames: w.frames === s.n, frames_changed: changed, max_inner_mel_diff: inner });
    }
  }
  console.error(`[${a.source}/${a.graph}/${a.fill}] shift ${shift * 10} ms done`);
}
if (fh.prefix.wasmBeam.stats.fallbackCalls || bigru.stats.jsFallbackCalls) throw new Error("unexpected JS fallback");
fs.writeFileSync(a.out, rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
