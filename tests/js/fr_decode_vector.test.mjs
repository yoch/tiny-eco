import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { WordList } from "../../js/listhead.mjs";
import { FilePrefixHead } from "../../js/file_prefix.mjs";
import { exactProjection } from "../../js/head_projection.mjs";
import { acousticToLexical } from "../../js/text_fr.mjs";
import { makeZeroHead } from "./helpers.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "../..");
const VEC_PATH = path.join(ROOT, "tests/fixtures/fr_decode_vector.json");

test("Deterministic non-encoder French decode vector replays identically across runs and SIMD vs scalar", (t) => {
  if (!fs.existsSync(VEC_PATH)) {
    t.skip("FR decode vector fixture not yet recorded");
    return;
  }
  const vec = JSON.parse(fs.readFileSync(VEC_PATH, "utf8"));
  const raw = Buffer.from(vec.logits_f32_b64, "base64");
  const logits = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
  assert.equal(logits.length, vec.steps * vec.V);

  // 1. Greedy piece-ID replay must be bit-identical
  const greedyIds = [];
  let prev = 0;
  for (let s = 0; s < vec.steps; s++) {
    let bestId = 0, bestVal = -Infinity;
    for (let v = 0; v < vec.V; v++) {
      const val = logits[s * vec.V + v];
      if (val > bestVal) { bestVal = val; bestId = v; }
    }
    if (bestId !== 0 && bestId !== prev) greedyIds.push(bestId);
    prev = bestId;
  }
  assert.deepEqual(greedyIds, vec.expected_greedy_ids);

  // 2. Prefix reader replay (scalar vs WASM SIMD V=256) must be strictly deterministic and equal
  const { meta, buffer } = makeZeroHead(vec.V, 160, 192, 128, 2, 32);
  const rows = new Float32Array(vec.steps * 160);
  const greedyText = greedyIds.map((id) => vec.pieces[id]).join("").replaceAll("▁", " ").trim();
  const vocabWords = [...new Set(greedyText.split(/\s+/).filter(Boolean))];
  const tsv = vocabWords.map((w, i) => `${w}\t${100 - i}`).join("\n") + "\n";
  const words = new WordList(tsv);

  const scalarHead = new FilePrefixHead(meta, buffer, vec.pieces, words, {}, 0.0);
  const run1 = scalarHead.read(logits, rows, vec.steps);
  const run2 = scalarHead.read(logits, rows, vec.steps);
  assert.deepEqual(run1, run2);

  const wasmBytes = fs.readFileSync(path.join(ROOT, "js/head_projection_256.wasm"));
  const simdHead = new FilePrefixHead(meta, buffer, vec.pieces, words, {}, 0.0);
  assert.equal(exactProjection(simdHead.prefix, new WebAssembly.Module(wasmBytes)), true);
  const runSimd = simdHead.read(logits, rows, vec.steps);
  assert.deepEqual(runSimd, run1);

  const lexical = acousticToLexical(scalarHead.textOf(run1));
  assert.equal(lexical, lexical.normalize("NFC"));
  assert.ok(lexical.length > 0, "Expected non-empty French lexical decode from recorded pilot logits");
});
