#!/usr/bin/env node
// Decoding study on frozen logits, over every development clip (feats/*-dev, never the sealed test). Two steps, both
// split over processes; the encoder runs once.
//   logits   --model BUNDLE --graph int8|fp16 --feats DIR --store DIR
//   decode   --model BUNDLE --feats DIR --store DIR --configs FILE.json --out DIR [--sample N [--rest]]
// FILE.json: { "bigru": PATH, "lexicons": {name: TSV.GZ}, "taus": [..], "configs": {name: {"c0": PATH, "nbest": 16, "context": {"width": 16, ...}}} }
// `context` overrides the decoder settings of the card (width, weight, word_cost, ...), `blank_penalty` its penalty.
// --sample N keeps one clip in N, to choose settings; --sample N --rest keeps all the others, to confirm them.
// decode writes, for each clip and distinct candidate: the beam's score and its parts, the Bi-GRU scores under each
// lexicon, and the errors of the text before and after the homophone pass. eval_decode_report.py does the rest.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { createGzip, gunzipSync } from "node:zlib";
import { FilePrefixHead } from "../js/file_prefix.mjs";
import { WordList } from "../js/listhead.mjs";
import { WordContext } from "../js/word_context.mjs";
import { attachWasmBeam } from "../js/beam_decoder.mjs";
import { acousticToLexical } from "../js/text_fr.mjs";
import { HomophoneBiGRU, parseWordsTsvCounts } from "../js/homophone_bigru.mjs";
import { N_MELS, MEL_U8_OFFSET, MEL_U8_SCALE, whole, makeDummyHeadMeta, splitWords, f16ToF32, checkIndex, readJsonl } from "./audit_common.mjs";

const SELF = fileURLToPath(import.meta.url), JS = new URL("../js/", import.meta.url);
const { values: a, positionals: [stage] } = parseArgs({ allowPositionals: true, options: {
  model: { type: "string" }, graph: { type: "string", default: "int8" }, feats: { type: "string" }, store: { type: "string" },
  configs: { type: "string" }, out: { type: "string" }, sample: { type: "string", default: "1" }, rest: { type: "boolean", default: false },
  workers: { type: "string", default: String(Math.max(1, Math.min(10, os.cpus().length - 4))) }, shard: { type: "string" },
} });

/** All dev clips in a fixed order, longest first, so that shards i, i+n, i+2n... carry the same load. */
function devClips() {
  const clips = [];
  for (const f of fs.readdirSync(a.feats).filter((x) => x.endsWith("-dev.index.json")).sort()) {
    const split = f.slice(0, -".index.json".length);
    const index = JSON.parse(fs.readFileSync(path.join(a.feats, f), "utf8"));
    checkIndex(index, { split });
    const prov = path.join(a.feats, `${split}.provenance.jsonl`);
    const speakers = fs.existsSync(prov) ? new Map(readJsonl(prov).map((r) => [r.id, r.speaker_id])) : new Map();
    for (const it of index) clips.push({ split, id: String(it.id), off: it.off, n: it.n, speaker_id: speakers.get(it.id) ?? null, ref: acousticToLexical(it.text) });
  }
  return clips.sort((x, y) => y.n - x.n || (x.split + x.off < y.split + y.off ? -1 : 1));
}

function melReader() {
  const files = new Map();
  return ({ split, off, n }) => {
    if (!files.has(split)) {
      const u8 = path.join(a.feats, `${split}.mel.u8`), isU8 = fs.existsSync(u8);
      files.set(split, { isU8, fd: fs.openSync(isU8 ? u8 : path.join(a.feats, `${split}.mel.f16`), "r") });
    }
    const { isU8, fd } = files.get(split), width = isU8 ? 1 : 2, b = Buffer.alloc(n * N_MELS * width);
    if (fs.readSync(fd, b, 0, b.length, off * N_MELS * width) !== b.length) throw new Error(`${split}: features end before clip ${off}`);
    const out = new Float32Array(n * N_MELS);
    for (let i = 0; i < out.length; i++) out[i] = isU8 ? b[i] / MEL_U8_SCALE - MEL_U8_OFFSET : f16ToF32(b.readUInt16LE(2 * i));
    return out;
  };
}

/** Levenshtein with its split into substitutions, deletions and insertions. */
function edits(ref, hyp) {
  const W = hyp.length + 1;
  let prev = Array.from({ length: W }, (_, j) => [j, 0, 0, j]);
  for (let i = 1; i <= ref.length; i++) {
    const cur = [[i, 0, i, 0]];
    for (let j = 1; j < W; j++) {
      if (ref[i - 1] === hyp[j - 1]) { cur.push(prev[j - 1]); continue; }
      const s = prev[j - 1], d = prev[j], ins = cur[j - 1];
      if (s[0] <= d[0] && s[0] <= ins[0]) cur.push([s[0] + 1, s[1] + 1, s[2], s[3]]);
      else if (d[0] <= ins[0]) cur.push([d[0] + 1, d[1], d[2] + 1, d[3]]);
      else cur.push([ins[0] + 1, ins[1], ins[2], ins[3] + 1]);
    }
    prev = cur;
  }
  return prev[W - 1].slice(1);
}
function distance(x, y) {
  let prev = Uint16Array.from({ length: y.length + 1 }, (_, j) => j), cur = new Uint16Array(y.length + 1);
  for (let i = 1; i <= x.length; i++) {
    cur[0] = i;
    for (let j = 1; j <= y.length; j++) cur[j] = Math.min(prev[j - 1] + (x[i - 1] !== y[j - 1]), prev[j] + 1, cur[j - 1] + 1);
    [prev, cur] = [cur, prev];
  }
  return prev[y.length];
}

async function logitsShard(k, n) {
  const ort = await import("onnxruntime-web");
  const card = JSON.parse(fs.readFileSync(path.join(a.model, "model.json"), "utf8")), mel = melReader();
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(fs.readFileSync(path.join(a.model, card.files[a.graph])), { executionProviders: ["wasm"] });
  const fd = fs.openSync(path.join(a.store, `${k}.f32.part`), "w"), index = [];
  let at = 0;
  for (const c of devClips().filter((_, i) => i % n === k)) {
    const { logits } = await session.run({ mel: new ort.Tensor("float32", mel(c), [1, c.n, N_MELS]) });
    const d = logits.data;
    if (!d.every(Number.isFinite)) throw new Error(`${c.split} ${c.off}: the encoder gave a value that is not finite`);
    fs.writeSync(fd, new Uint8Array(d.buffer, d.byteOffset, d.byteLength));
    index.push({ ...c, steps: logits.dims[1], at });
    at += d.byteLength;
  }
  fs.closeSync(fd);
  fs.renameSync(path.join(a.store, `${k}.f32.part`), path.join(a.store, `${k}.f32`));
  fs.writeFileSync(path.join(a.store, `${k}.json`), JSON.stringify(index));
}

async function decodeShard(k) {
  const card = JSON.parse(fs.readFileSync(path.join(a.model, "model.json"), "utf8")), plan = JSON.parse(fs.readFileSync(a.configs, "utf8"));
  const words = new WordList(gunzipSync(fs.readFileSync(path.join(a.model, card.words.file))).toString("utf8")), V = card.pieces.length;
  const beamMod = new WebAssembly.Module(fs.readFileSync(new URL("beam_decoder.wasm", JS)));
  const bigrus = Object.entries(plan.lexicons).map(([name, file]) => {
    const model = new HomophoneBiGRU(fs.readFileSync(plan.bigru), parseWordsTsvCounts(gunzipSync(fs.readFileSync(file)).toString("utf8")));
    if (!model.attachWasm(fs.readFileSync(new URL("homophone_bigru.wasm", JS)))) throw new Error("Bi-GRU WASM not attached");
    return [name, model];
  });
  const readers = Object.entries(plan.configs).map(([name, cfg]) => {
    const table = whole(fs.readFileSync(cfg.c0)), penalty = cfg.blank_penalty ?? card.file_reader.blank_penalty, dummy = makeDummyHeadMeta(V, penalty);
    const fh = new FilePrefixHead(dummy.meta, dummy.weights, card.pieces, words, { ...card.words, ...cfg.words }, penalty);
    fh.useContext(new WordContext(table), { ...card.context, ...cfg.context });
    fh.pureCtc = fh.prefix.pureCtc = true;
    attachWasmBeam(fh.prefix, beamMod, table, { useHead: false, acousticToLexical, dictationHead: fh });
    const gz = createGzip({ level: 1 });
    gz.pipe(fs.createWriteStream(path.join(a.out, `${name}.${k}.jsonl.gz`)));
    return { fh, gz, nbest: cfg.nbest ?? 8 };
  });
  const index = JSON.parse(fs.readFileSync(path.join(a.store, `${k}.json`), "utf8")), fd = fs.openSync(path.join(a.store, `${k}.f32`), "r");
  for (const [i, c] of index.entries()) {
    if ((i % Number(a.sample) === 0) === a.rest) continue;
    const logits = new Float32Array(c.steps * V), ref = splitWords(c.ref), memo = new Map();
    fs.readSync(fd, new Uint8Array(logits.buffer), 0, logits.byteLength, c.at);
    // Errors and Bi-GRU scores of a text do not depend on the configuration that proposed it.
    const study = (text) => {
      if (memo.has(text)) return memo.get(text);
      const w = splitWords(text), r = { e: edits(ref, w), c: distance(c.ref, text), lex: {} };
      for (const [name, model] of bigrus) {
        const { homLogP, genLogP } = w.length ? model.scoreSentence(w) : { homLogP: 0, genLogP: 0 };
        // The encoding of a sentence does not depend on the threshold, and is reused for the first pass of each.
        const q = w.length ? model.encodeCloze(w, { copyOut: true }) : null;
        r.lex[name] = [Number(homLogP.toFixed(4)), Number(genLogP.toFixed(4)), plan.taus.map((tau) => {
          const fixed = w.length ? model.resolveHomophones(w, { tau, minWordCount: 25, passes: 2, precomputedQ: q }).words : w, t = fixed.join(" ");
          return t === text ? 0 : [t, ...edits(ref, fixed), distance(c.ref, t)];
        })];
      }
      memo.set(text, r);
      return r;
    };
    for (const { fh, gz, nbest } of readers) {
      const out = fh.readWithNBest(logits, null, c.steps, { nbest, metric: "lexical" }), fin = acousticToLexical(out.text);
      const cands = out.nbest.candidates.map((x) => ({ t: x.lexicalText.trim(), s: x.score, p: [x.components.logAcousticMass, x.components.contextRank, x.components.units, x.components.wordCount, x.components.unlistedCount], f: 0 }));
      const own = cands.find((x) => x.t === fin);
      if (own) own.f = 1;
      else cands.push({ t: fin, s: cands[0]?.s ?? 0, p: cands[0]?.p ?? [0, 0, 0, 0, 0], f: 1, added: 1 });
      const row = { split: c.split, id: c.id, row_offset: c.off, n_frames: c.n, speaker_id: c.speaker_id, ref_lexical: c.ref, cands: cands.map((x) => ({ ...x, ...study(x.t) })) };
      if (!gz.write(JSON.stringify(row) + "\n")) await new Promise((r) => gz.once("drain", r));
    }
  }
  for (const { fh, gz } of readers) {
    if (fh.prefix.wasmBeam.stats.fallbackCalls) throw new Error("the WASM beam fell back to JavaScript");
    await new Promise((r) => { gz.once("end", r); gz.end(); });
  }
}

async function main() {
  const dir = stage === "logits" ? a.store : a.out, t0 = performance.now();
  fs.mkdirSync(dir, { recursive: true });
  const n = stage === "logits" ? Number(a.workers) : fs.readdirSync(a.store).filter((f) => /^\d+\.json$/.test(f)).length;
  if (stage === "logits" && fs.readdirSync(a.store).length) throw new Error(`${a.store} is not empty`);
  await Promise.all(Array.from({ length: n }, (_, k) => new Promise((resolve, reject) => spawn(process.execPath, [SELF, ...process.argv.slice(2), "--shard", `${k}/${n}`], { stdio: "inherit" })
    .once("exit", (code) => (code ? reject(new Error(`part ${k} failed (${code})`)) : resolve())))));
  if (stage === "logits") {
    const card = JSON.parse(fs.readFileSync(path.join(a.model, "model.json"), "utf8"));
    fs.writeFileSync(path.join(a.store, "source.json"), JSON.stringify({ model: card.name, graph: a.graph, sha256: card.sha256?.[a.graph], clips: devClips().length }, null, 2) + "\n");
  } else fs.copyFileSync(a.configs, path.join(a.out, "configs.json"));
  console.error(`${stage}: ${n} parts in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
}

if (!["logits", "decode"].includes(stage)) throw new Error("first argument: logits or decode");
if (a.shard) { const [k, n] = a.shard.split("/").map(Number); await (stage === "logits" ? logitsShard(k, n) : decodeShard(k)); } else await main();
