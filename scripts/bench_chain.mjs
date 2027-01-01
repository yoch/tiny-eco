#!/usr/bin/env node
// Time of every stage of the file reader, one thread, on real dev clips: mel, encoder, beam, Bi-GRU. Run on a quiet machine.
//   node scripts/bench_chain.mjs --model BUNDLE [--encoder OTHER_BUNDLE] --feats DIR [--clips 90] [--widths 16,32] [--k 8,16] [--weight 0.5] [--graph int8|fp16]
// --encoder times another encoder of the same output shape (for example random weights); the text stages keep the logits of --model.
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
import { logMel } from "../js/mel.js";
import { HomophoneBiGRU, parseWordsTsvCounts, applyHomophoneStack } from "../js/homophone_bigru.mjs";
import { N_MELS, MEL_U8_OFFSET, MEL_U8_SCALE, whole, makeDummyHeadMeta } from "./audit_common.mjs";

const { values: a } = parseArgs({ options: { model: { type: "string" }, encoder: { type: "string" }, feats: { type: "string" }, clips: { type: "string", default: "90" },
  widths: { type: "string", default: "16,32" }, k: { type: "string", default: "8,16" }, weight: { type: "string", default: "0.5" }, graph: { type: "string", default: "int8" } } });
const read = (dir) => JSON.parse(fs.readFileSync(path.join(dir, "model.json"), "utf8"));
const card = read(a.model), file = (f) => fs.readFileSync(path.join(a.model, f)), JS = new URL("../js/", import.meta.url);
const clips = ["cv_fr_dev-dev", "voxpopuli_dev_00-dev"].flatMap((split) => {
  const index = JSON.parse(fs.readFileSync(path.join(a.feats, `${split}.index.json`), "utf8")), fd = fs.openSync(path.join(a.feats, `${split}.mel.u8`), "r");
  const step = Math.floor(index.length / (Number(a.clips) / 2));
  return index.filter((_, i) => i % step === 0).map((c) => {
    const b = Buffer.alloc(c.n * N_MELS);
    fs.readSync(fd, b, 0, b.length, c.off * N_MELS);
    return { n: c.n, mel: Float32Array.from(b, (v) => v / MEL_U8_SCALE - MEL_U8_OFFSET), wave: Float32Array.from({ length: c.n * 160 }, (_, i) => 0.1 * Math.sin(i * 0.05) * Math.sin(i * 0.0007)) };
  });
});
const seconds = clips.reduce((t, c) => t + c.n / 100, 0);
/** Best of three passes over all clips, after one that warms the code up. */
async function time(fn) {
  let best = Infinity;
  for (let r = 0; r < 4; r++) { const t = performance.now(); for (const c of clips) await fn(c); if (r) best = Math.min(best, performance.now() - t); }
  return best;
}
ort.env.wasm.numThreads = 1;
const create = (dir) => ort.InferenceSession.create(fs.readFileSync(path.join(dir, read(dir).files[a.graph])), { executionProviders: ["wasm"] });
const own = await create(a.model), feed = (c) => ({ mel: new ort.Tensor("float32", c.mel, [1, c.n, N_MELS]) });
for (const c of clips) { const { logits } = await own.run(feed(c)); c.logits = Float32Array.from(logits.data); c.steps = logits.dims[1]; }
const timed = a.encoder ? await create(a.encoder) : own;
const mel = await time((c) => logMel(c.wave)), enc = await time((c) => timed.run(feed(c)));
console.log(`${clips.length} clips, ${seconds.toFixed(0)} s of audio; real-time factor: mel ${(seconds * 1000 / mel).toFixed(0)}x, encoder ${(seconds * 1000 / enc).toFixed(1)}x (${enc.toFixed(0)} ms)`);
const words = new WordList(gunzipSync(file(card.words.file)).toString("utf8")), table = whole(file(card.context.file)), dummy = makeDummyHeadMeta(card.pieces.length, card.file_reader.blank_penalty);
const bigru = new HomophoneBiGRU(file(card.homophone_bigru.file), parseWordsTsvCounts(gunzipSync(file(card.homophone_bigru.lexicon.file)).toString("utf8")));
if (!bigru.attachWasm(fs.readFileSync(new URL("homophone_bigru.wasm", JS)))) throw new Error("Bi-GRU WASM not attached");
for (const width of a.widths.split(",").map(Number)) {
  const fh = new FilePrefixHead(dummy.meta, dummy.weights, card.pieces, words, card.words, card.file_reader.blank_penalty);
  fh.useContext(new WordContext(table), { ...card.context, width, weight: Number(a.weight) });
  fh.pureCtc = fh.prefix.pureCtc = true;
  attachWasmBeam(fh.prefix, new WebAssembly.Module(fs.readFileSync(new URL("beam_decoder.wasm", JS))), table, { useHead: false, acousticToLexical, dictationHead: fh });
  for (const nbest of a.k.split(",").map(Number)) {
    const beam = await time((c) => { c.out = fh.readWithNBest(c.logits, null, c.steps, { nbest, metric: "lexical" }); });
    const text = await time((c) => applyHomophoneStack(bigru, c.out.nbest.candidates, acousticToLexical(c.out.text), { wHom: 0, wGen: 0.5, wFin: 0.3, tau: 2.5, minWordCount: 25 }));
    const all = mel + enc + beam + text;
    console.log(`beam ${width}, K=${nbest}: beam ${beam.toFixed(0)} ms, Bi-GRU ${text.toFixed(0)} ms, whole chain from PCM ${(seconds * 1000 / all).toFixed(1)}x  (mel ${(100 * mel / all).toFixed(0)}%, encoder ${(100 * enc / all).toFixed(0)}%, beam ${(100 * beam / all).toFixed(0)}%, Bi-GRU ${(100 * text / all).toFixed(0)}%)`);
  }
}
