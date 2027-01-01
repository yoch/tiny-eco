// Numeric checks of the Bi-GRU WASM kernel on a synthetic model: they run in any clean checkout (LOT G.5).
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { createHash } from "node:crypto";
import { HomophoneBiGRU, applyHomophoneStack } from "../../js/homophone_bigru.mjs";
import { syntheticBigru, syntheticNBest } from "./synthetic_bigru.mjs";

const WASM = fs.readFileSync(new URL("../../js/homophone_bigru.wasm", import.meta.url));
const WEIGHTS = { wHom: 0.3, wGen: 0.5, wFin: 0.3, tau: 0.5, minWordCount: 25 };

function open(options) {
  const syn = syntheticBigru(options);
  const model = new HomophoneBiGRU(syn.bytes, syn.counts);
  assert.equal(model.attachWasm(WASM), true);
  return { syn, model };
}

test("the synthetic model is the same on every machine", () => {
  assert.equal(createHash("sha256").update(syntheticBigru().bytes).digest("hex"), "fd6aad339e54eb8a4ff344c8c0e8d17f8f9de201820f773ae5a49d5e55dd380c");
});

test("JS and WASM reproduce the values of the Python implementation", () => {
  // Reference: BiGRUScorer.score_sentence_features on the same file (src/tiny_eco/homophone_fr.py, torch CPU).
  const { model } = open();
  for (const [text, hom, gen, resolved] of [
    ["il a parlé et son chat dort", -0.16001074, -156.83955383, "il a parlé et son chat dort"],
    ["c'est la grande maison où elles ont présents vibravox", -38.84378183, -243.16702271, "s'est là grandes maison ou elles on présents vibravox"],
    ["est", -0.02167618, -16.44617653, "est"],
  ]) {
    for (const useWasm of [false, true]) {
      const [s] = model.scoreNBestCandidates([text.split(" ")], { useTrie: true, useWasm });
      assert.ok(Math.abs(s.homLogP - hom) < 1e-3, `${text}: hom ${s.homLogP} (wasm ${useWasm})`);
      assert.ok(Math.abs(s.genLogP - gen) < 2e-3, `${text}: gen ${s.genLogP} (wasm ${useWasm})`);
      assert.equal(model.resolveHomophones(text.split(" "), { tau: 0.5, minWordCount: 25, useWasm }).words.join(" "), resolved);
    }
  }
});

for (const options of [{}, { seed: 11, hidden: 64, wordDim: 32, sufDim: 16, proj: 32, mlp: 64 }, { seed: 12, hidden: 48, wordDim: 20, sufDim: 12, proj: 24, mlp: 40 }]) {
  test(`WASM, JS tries and plain JS agree on random N-best lists ${JSON.stringify(options)}`, () => {
    const { syn, model } = open(options);
    let changed = 0, worst = 0;
    for (const cands of syntheticNBest(syn.vocabulary)) {
      const words = cands.map((c) => c.text.split(" "));
      const [plain, trie, wasm] = [[false, false], [true, false], [true, true]].map(([useTrie, useWasm]) => model.scoreNBestCandidates(words, { useTrie, useWasm }));
      plain.forEach((p, i) => {
        assert.deepEqual([trie[i].homLogP, trie[i].genLogP], [p.homLogP, p.genLogP], "tries share states without changing a bit");
        worst = Math.max(worst, Math.abs(wasm[i].homLogP - p.homLogP), Math.abs(wasm[i].genLogP - p.genLogP));
      });
      const fin = cands[cands.length - 1].text;
      const a = applyHomophoneStack(model, cands, fin, { ...WEIGHTS, useTrie: false, useWasm: false });
      const b = applyHomophoneStack(model, cands, fin, WEIGHTS);
      assert.equal(b.text, a.text);
      assert.equal(b.rerankedText, a.rerankedText);
      changed += a.text !== cands[0].text;
    }
    assert.ok(worst < 2e-3, `largest WASM difference ${worst}`);
    assert.ok(changed > 20, "the lists must exercise reranking and homophone edits");
    assert.ok(model.stats.wasmCalls > 0 && model.stats.fwdStepsShared > 0 && model.stats.bwdStepsShared > 0);
  });
}

test("a sentence longer than the kernel's limit gives the same result", () => {
  const { syn, model } = open();
  const long = Array.from({ length: 400 }, (_, i) => syn.vocabulary[(7 * i) % syn.vocabulary.length]);
  const [a] = model.scoreNBestCandidates([long], { useTrie: false, useWasm: false });
  const [b] = model.scoreNBestCandidates([long], { useTrie: true, useWasm: true });
  assert.ok(Math.abs(a.genLogP - b.genLogP) < 0.05 && Math.abs(a.homLogP - b.homLogP) < 0.05, `${a.genLogP} ${b.genLogP}`);
});

test("dimensions the kernel does not support are refused, and plain JS still answers", () => {
  const syn = syntheticBigru({ hidden: 50 });
  const model = new HomophoneBiGRU(syn.bytes, syn.counts);
  assert.equal(model.attachWasm(WASM), false);
  assert.equal(model.wasmActive, false);
  const [s] = model.scoreNBestCandidates([["il", "a", "dort"]], { useTrie: true, useWasm: true });
  assert.ok(Number.isFinite(s.genLogP) && model.stats.wasmCalls === 0);
});
