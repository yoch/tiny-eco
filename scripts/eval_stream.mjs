#!/usr/bin/env node
// Word error rate of LIVE captions (js/live.js through js/tiny-eco.mjs captions()) on stored dev features, never the sealed test.
// The same bundle code runs unchanged; only the encoder's input is taken from the stored mel instead of a WAV, which the
// dev sets do not keep. Every bundle must hold the same encoder: each pass is encoded once and shared.
//
//   node scripts/eval_stream.mjs --bundle NAME=DIR [--bundle ...] --feats DIR --sample 12 --out report.json [--workers 10]
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import * as ort from "onnxruntime-web";
import { open } from "../js/tiny-eco.mjs";
import { Recognizer } from "../js/eco.js";
import { acousticToLexical } from "../js/text_fr.mjs";
import { N_MELS, MEL_U8_OFFSET, MEL_U8_SCALE, f16ToF32, splitWords, editDist, checkIndex } from "./audit_common.mjs";

const { values: a } = parseArgs({ options: {
  bundle: { type: "string", multiple: true }, feats: { type: "string" }, sample: { type: "string", default: "12" }, out: { type: "string" },
  workers: { type: "string", default: String(Math.max(1, Math.min(10, os.cpus().length - 4))) }, shard: { type: "string" },
} });
const bundles = a.bundle.map((b) => [b.slice(0, b.indexOf("=")), b.slice(b.indexOf("=") + 1)]);

function clips() {
  const out = [];
  for (const f of fs.readdirSync(a.feats).filter((x) => x.endsWith("-dev.index.json")).sort()) {
    const split = f.slice(0, -".index.json".length), index = JSON.parse(fs.readFileSync(path.join(a.feats, f), "utf8"));
    checkIndex(index, { split });
    for (const it of index) out.push({ split, id: String(it.id), off: it.off, n: it.n, ref: acousticToLexical(it.text) });
  }
  return out.filter((_, i) => i % Number(a.sample) === 0).sort((x, y) => y.n - x.n);
}

function readMel({ split, off, n }) {
  const u8 = path.join(a.feats, `${split}.mel.u8`), isU8 = fs.existsSync(u8), width = isU8 ? 1 : 2;
  const fd = fs.openSync(isU8 ? u8 : path.join(a.feats, `${split}.mel.f16`), "r"), b = Buffer.alloc(n * N_MELS * width);
  fs.readSync(fd, b, 0, b.length, off * N_MELS * width);
  fs.closeSync(fd);
  return Float32Array.from({ length: n * N_MELS }, (_, i) => (isU8 ? b[i] / MEL_U8_SCALE - MEL_U8_OFFSET : f16ToF32(b.readUInt16LE(2 * i))));
}

async function part(k, n) {
  // The audio handed to the captions is a ramp: sample i holds i, so a pass tells which part of the clip it reads.
  let clip = null, start = 0, cache = new Map();
  const frames = Recognizer.prototype.frames;
  Recognizer.prototype.frames = function (wave, ...rest) { start = Math.round(wave[0] / 160); return frames.call(this, wave, ...rest); };
  ort.env.wasm.numThreads = 1;
  let real = null;
  const shared = { ...ort, InferenceSession: { create: async (...args) => {
    real ??= await ort.InferenceSession.create(...args);
    return { release: async () => {}, run: async ({ mel }) => {
      const len = mel.dims[1], key = `${start}:${len}`;
      if (!cache.has(key)) {
        const x = new Float32Array(len * N_MELS);
        for (let f = 0; f < len; f++) { const from = Math.min(start + f, clip.n - 1) * N_MELS; x.set(clip.mel.subarray(from, from + N_MELS), f * N_MELS); }
        const { logits } = await real.run({ mel: new ort.Tensor("float32", x, [1, len, N_MELS]) });
        cache.set(key, { data: Float32Array.from(logits.data), dims: logits.dims });
      }
      return { logits: cache.get(key) };
    } };
  } } };
  const readers = [];
  for (const [name, dir] of bundles) readers.push([name, await open(path.resolve(dir), shared, { graph: "int8", threads: 1 })]);
  const rows = [];
  for (const c of clips().filter((_, i) => i % n === k)) {
    clip = { ...c, mel: readMel(c) };
    cache = new Map();
    const wave = Float32Array.from({ length: c.n * 160 }, (_, i) => i), ref = splitWords(c.ref), texts = {};
    for (const [name, eco] of readers) {
      const live = eco.captions();
      let text = "";
      for (let i = 0; i < wave.length; i += 1600) text += await live.push(wave.subarray(i, i + 1600));
      texts[name] = (text + (await live.end())).trim();
    }
    rows.push({ split: c.split, id: c.id, row_offset: c.off, seconds: c.n / 100, words: ref.length, errors: Object.fromEntries(Object.entries(texts).map(([x, t]) => [x, editDist(ref, splitWords(t))])) });
  }
  fs.writeFileSync(`${a.out}.${k}`, JSON.stringify(rows));
  for (const [, eco] of readers) if (eco.decoderStats().wasmBeamStats.fallbackCalls) throw new Error("the WASM beam fell back to JavaScript");
}

async function main() {
  const n = Number(a.workers), sha = new Set(bundles.map(([, d]) => JSON.parse(fs.readFileSync(path.join(d, "model.json"), "utf8")).sha256.int8));
  if (sha.size !== 1) throw new Error("the bundles do not hold the same encoder");
  await Promise.all(Array.from({ length: n }, (_, k) => new Promise((res, rej) => spawn(process.execPath, [fileURLToPath(import.meta.url), ...process.argv.slice(2), "--shard", `${k}/${n}`], { stdio: "inherit" })
    .once("exit", (code) => (code ? rej(new Error(`part ${k} failed`)) : res())))));
  const rows = Array.from({ length: n }, (_, k) => { const f = `${a.out}.${k}`, r = JSON.parse(fs.readFileSync(f, "utf8")); fs.unlinkSync(f); return r; }).flat();
  const domain = (s) => s.replace(/_?(dev)?(_\d+)?-dev$/, "").replace(/val$|dev$/, ""), by = {};
  for (const r of rows) for (const [name, e] of Object.entries(r.errors)) { const d = ((by[name] ??= {})[domain(r.split)] ??= [0, 0]); d[0] += e; d[1] += r.words; }
  const systems = Object.fromEntries(Object.entries(by).map(([name, d]) => {
    const wer = Object.values(d).map(([e, w]) => (100 * e) / w), [e, w] = Object.values(d).reduce((x, y) => [x[0] + y[0], x[1] + y[1]]);
    return [name, { macro_wer: wer.reduce((x, y) => x + y) / wer.length, micro_wer: (100 * e) / w, errors: e, by_domain: Object.fromEntries(Object.entries(d).map(([s, [x, y]]) => [s, (100 * x) / y])) }];
  }));
  fs.writeFileSync(a.out, JSON.stringify({ schema: "tiny-eco-fr-stream-wer-v1", encoder_sha256: [...sha][0], clips: rows.length, seconds: rows.reduce((t, r) => t + r.seconds, 0), settings: "window 8 s, delay 1.2 s, hop 0.4 s", systems, rows }) + "\n");
  for (const [name, s] of Object.entries(systems)) console.log(name.padEnd(16), s.macro_wer.toFixed(3), s.micro_wer.toFixed(3), s.errors, JSON.stringify(Object.fromEntries(Object.entries(s.by_domain).map(([k, v]) => [k, Number(v.toFixed(2))]))));
}

if (a.shard) await part(...a.shard.split("/").map(Number)); else await main();
