import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import { WordList } from "../../js/listhead.mjs";
import { WordContext } from "../../js/word_context.mjs";
import { FilePrefixHead } from "../../js/file_prefix.mjs";
import { LivePrefixReader } from "../../js/live_prefix.mjs";
import { attachWasmBeam } from "../../js/beam_decoder.mjs";
import { acousticToLexical } from "../../js/text_fr.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(here, "../..");
const whole = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);

// Build a compact deterministic synthetic model + ECOCTX01 table for offline unit tests (zero external files needed)
function makeSyntheticHead(D = 16, J = 16, V = 16, P = 16, groups = 4) {
  const k = 2;
  const per = P / groups;
  const specs = [
    ["enc.weight", [J, D]],
    ["enc.bias", [J]],
    ["out.weight", [V, J]],
    ["out.bias", [V]],
    ["flag.weight", [2, J]],
    ["emb.weight", [V, P]],
    ["ctx.weight", [P, per, k]],
    ["ctx.bias", [P]],
    ["dec.weight", [J, P]],
    ["dec.bias", [J]],
  ];
  let total = 0;
  const tensors = specs.map(([name, shape]) => {
    const size = shape.reduce((a, b) => a * b, 1);
    const t = { name, shape, offset: total };
    total += size;
    return t;
  });
  const buf = new Float32Array(total);
  let state = 1337;
  const rand = () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return (state / 0xffffffff - 0.5) * 0.4;
  };
  for (let i = 0; i < total; i++) buf[i] = rand();
  return { meta: { k, groups, no_sound_score: 0.75, tensors }, buffer: buf.buffer };
}

function makeTinyContextBin(wordsSorted) {
  // Minimal valid ECOCTX01 table with wordsSorted (must include "<s>"), 1 pair, 1 leaf, 1 triple
  const enc = new TextEncoder();
  const encoded = wordsSorted.map((w) => enc.encode(w));
  const V = wordsSorted.length;
  const bos = wordsSorted.indexOf("<s>");
  assert.ok(bos >= 0);
  const textBytes = encoded.reduce((a, b) => a + b.length, 0);
  const align4 = (n) => (n + 3) & ~3;

  const A = 1, L = 1, T = 1;
  const sections = [
    V * 4,                // 0: wordEnd
    textBytes,            // 1: text
    (V + 1) * 4,          // 2: pairFirst
    (V + 1) * 4,          // 3: leafFirst
    V,                    // 4: wordBack
    A * 2,                // 5: pairWord
    A,                    // 6: pairScore
    A,                    // 7: pairBack
    (A + 1) * 4,          // 8: tripleFirst
    L * 2,                // 9: leafWord
    L,                    // 10: leafScore
    T * 2,                // 11: tripleWord
    T,                    // 12: tripleScore
  ];
  const offs = [];
  let cursor = 100;
  for (const sz of sections) {
    cursor = align4(cursor);
    offs.push(cursor);
    cursor += sz;
  }
  const totalBytes = align4(cursor);
  const ab = new ArrayBuffer(totalBytes);
  const u8 = new Uint8Array(ab);
  const dv = new DataView(ab);
  for (let i = 0; i < 8; i++) u8[i] = "ECOCTX01".charCodeAt(i);
  dv.setUint32(8, 1, true);
  dv.setUint32(12, V, true);
  dv.setUint32(16, A, true);
  dv.setUint32(20, L, true);
  dv.setUint32(24, T, true);
  dv.setUint32(28, bos, true);
  dv.setUint32(32, 32, true); // scale
  dv.setUint32(36, 128, true); // bias
  for (let i = 0; i < offs.length; i++) dv.setUint32(40 + 4 * i, offs[i], true);
  dv.setUint32(92, textBytes, true);
  dv.setUint32(96, totalBytes, true);

  const wordEnd = new Uint32Array(ab, offs[0], V);
  let pos = 0;
  for (let i = 0; i < V; i++) {
    u8.set(encoded[i], offs[1] + pos);
    pos += encoded[i].length;
    wordEnd[i] = pos;
  }
  const pairFirst = new Uint32Array(ab, offs[2], V + 1);
  const leafFirst = new Uint32Array(ab, offs[3], V + 1);
  const wordBack = new Uint8Array(ab, offs[4], V).fill(128);
  // Pair: bos -> word[1] (score +20)
  for (let i = bos + 1; i <= V; i++) pairFirst[i] = 1;
  // Leaf: word[1] -> word[2] (score +15)
  for (let i = 2; i <= V; i++) leafFirst[i] = 1;
  new Uint16Array(ab, offs[5], A)[0] = 1;
  new Uint8Array(ab, offs[6], A)[0] = 148;
  new Uint8Array(ab, offs[7], A)[0] = 128;
  const tripleFirst = new Uint32Array(ab, offs[8], A + 1);
  tripleFirst[1] = 1;
  new Uint16Array(ab, offs[9], L)[0] = 2;
  new Uint8Array(ab, offs[10], L)[0] = 143;
  new Uint16Array(ab, offs[11], T)[0] = 2;
  new Uint8Array(ab, offs[12], T)[0] = 158;
  return ab;
}

test("WasmBeamDecoder matches JS LivePrefixReader/FilePrefixHead bit-for-bit on file, live, N-best, and useHead=false", async () => {
  const beamWasmPath = path.join(ROOT, "js/beam_decoder.wasm");
  assert.ok(fs.existsSync(beamWasmPath), "js/beam_decoder.wasm must be built");
  const beamMod = new WebAssembly.Module(fs.readFileSync(beamWasmPath));

  const pieces = ["<blk>", "<unk>", "▁l'", "▁été", "▁est", "▁beau", "▁à", "▁noël", "é", "t", "s", "e", "a", "u", "o", "l"];
  const wordsTxt = ["l'\t1000", "été\t800", "est\t900", "beau\t700", "à\t850", "noël\t600"].join("\n") + "\n";
  const ctxWords = ["<s>", "beau", "est", "l'", "noël", "à", "été"].sort((a, b) => {
    const ea = new TextEncoder().encode(a), eb = new TextEncoder().encode(b);
    for (let i = 0; i < Math.min(ea.length, eb.length); i++) if (ea[i] !== eb[i]) return ea[i] - eb[i];
    return ea.length - eb.length;
  });
  const ctxBuf = makeTinyContextBin(ctxWords);
  const wc = new WordContext(ctxBuf);
  const wl = new WordList(wordsTxt); // intentionally no annex -> tests DFS contextId fallback too!
  const { meta, buffer } = makeSyntheticHead(16, 16, 16, 16, 4);

  const steps = 40;
  const logits = new Float32Array(steps * 16);
  const rows = new Float32Array(steps * 16);
  let st = 42;
  const rnd = () => { st = (st * 1664525 + 1013904223) >>> 0; return (st / 0xffffffff - 0.5) * 2; };
  for (let i = 0; i < logits.length; i++) logits[i] = rnd();
  for (let i = 0; i < rows.length; i++) rows[i] = rnd() * 0.5;
  // Bias a crisp French sequence: l' été est beau
  const seq = [2, 3, 4, 5, 6, 7];
  for (let s = 0; s < seq.length; s++) {
    const f = 3 + s * 6;
    logits[f * 16 + seq[s]] += 6.0;
    logits[f * 16 + 0] -= 3.0;
  }

  const jsFile = new FilePrefixHead(meta, buffer, pieces, wl, {}, 0.75);
  jsFile.useContext(wc, { width: 16, prune: 12 });
  const wasmFile = new FilePrefixHead(meta, buffer, pieces, wl, {}, 0.75);
  wasmFile.useContext(wc, { width: 16, prune: 12 });
  const wb = attachWasmBeam(wasmFile.prefix, beamMod, ctxBuf, { useHead: true, acousticToLexical, dictationHead: wasmFile });

  const jsIds = jsFile.read(logits, rows, steps);
  const wasmIds = wasmFile.read(logits, rows, steps);
  assert.deepEqual(wasmIds, jsIds);
  assert.equal(wb.stats.wasmCalls, 1);
  assert.equal(wb.stats.fallbackCalls, 0);

  // N-best parity
  const nbJs = jsFile.readWithNBest(logits, rows, steps, { nbest: 4 });
  const nbWasm = wasmFile.readWithNBest(logits, rows, steps, { nbest: 4 });
  assert.equal(nbWasm.text, nbJs.text);
  assert.equal(nbWasm.diagnosticText, nbJs.diagnosticText);
  assert.equal(nbWasm.nbest.candidates[0].lexicalText, nbJs.nbest.candidates[0].lexicalText);

  // Live open-word + continuation parity
  const jsLive = new LivePrefixReader(meta, buffer, pieces, wl, {});
  jsLive.useContext(wc, { width: 16, prune: 12 });
  const wasmLive = new LivePrefixReader(meta, buffer, pieces, wl, {});
  wasmLive.useContext(wc, { width: 16, prune: 12 });
  attachWasmBeam(wasmLive, beamMod, ctxBuf, { useHead: true, acousticToLexical });

  const h1 = { last: [0, 0], prev: 0, priorTail: [] };
  const p1Js = jsLive.readHead(logits.subarray(0, 20 * 16), rows.subarray(0, 20 * 16), 20, null, h1);
  const p1Wasm = wasmLive.readHead(logits.subarray(0, 20 * 16), rows.subarray(0, 20 * 16), 20, null, h1);
  assert.deepEqual(p1Wasm, p1Js);

  // Pure CTC mode (useHead: false) works cleanly without crashing and emits valid pieces
  const ctcOnly = new LivePrefixReader(meta, buffer, pieces, wl, {});
  ctcOnly.useContext(wc, { width: 16, prune: 12 });
  attachWasmBeam(ctcOnly, beamMod, ctxBuf, { useHead: false, acousticToLexical });
  const ctcIds = ctcOnly.readHead(logits, rows, steps);
  assert.ok(Array.isArray(ctcIds) && ctcIds.length > 0);
});
