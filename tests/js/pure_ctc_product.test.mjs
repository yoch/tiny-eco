import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { HomophoneBiGRU, applyHomophoneStack, openCardBigru, parseWordsTsvCounts } from "../../js/homophone_bigru.mjs";

test("applyHomophoneStack preserves rank-2 raw beam score on final_text collision", () => {
  // Stub BiGRU returning 0 hom/gen scores so only beamScore + wFin*isFinal decide
  const fakeBigru = {
    scoreSentence: () => ({ homLogP: 0, genLogP: 0 }),
    resolveHomophones: (ws) => ({ words: ws, edits: [] }),
  };
  const rawCands = [
    { text: "le chat dort", lexicalText: "le chat dort", score: -1.0 },
    { text: "le chat dord", lexicalText: "le chat dord", score: -5.0 }, // final_text collides at rank 2!
  ];
  // With wFin = 0.0, rank 1 (-1.0) MUST beat rank 2 (-5.0) — proves rank 2 did NOT inherit rank 1's -1.0!
  const r0 = applyHomophoneStack(fakeBigru, rawCands, "le chat dord", { wHom: 0, wGen: 0, wFin: 0.0 });
  assert.equal(r0.rerankedText, "le chat dort");
  // With wFin = 5.0, rank 2 (-5.0 + 5.0 = 0.0) beats rank 1 (-1.0)
  const r5 = applyHomophoneStack(fakeBigru, rawCands, "le chat dord", { wHom: 0, wGen: 0, wFin: 5.0 });
  assert.equal(r5.rerankedText, "le chat dord");
});

test("parseWordsTsvCounts parses NFC French counts cleanly", () => {
  const m = parseWordsTsvCounts("e\u0301te\u0301\t42\nbonjour\t100\nbadline\n");
  assert.equal(m.get("été"), 42);
  assert.equal(m.get("bonjour"), 100);
  assert.equal(m.size, 2);
});

test("a card Bi-GRU uses its own lexical list and never falls back to the acoustic one", (t) => {
  const cfg = { file: "b.bin", lexicon: { file: "l.tsv.gz", words: 4 } };
  const tsv = "c'est\t900\ns'est\t300\nsait\t200\nses\t100\n";
  assert.throws(() => openCardBigru({ file: "b.bin" }, null, null), /lexical word list/);
  assert.throws(() => openCardBigru(cfg, null, null), /lexical word list/);
  assert.throws(() => openCardBigru(cfg, null, "c'est\t900\n"), /Incomplete model files/);
  const bin = ["runs", "../tiny-eco/runs"].map((d) => path.resolve(d, "v2_p2_homophone_bigru/homophone_bigru.int8.bin")).find((f) => fs.existsSync(f));
  if (!bin) return t.skip("BiGRU binary absent in clean checkout");
  const g = openCardBigru(cfg, fs.readFileSync(bin), tsv);
  const key = g.wordToKey.get("c'est");
  assert.ok(key !== undefined && g.classes.get(key).includes("s'est"), "c'est and s'est must share a homophone class");
});

test("HomophoneBiGRU D1/D2 trie & D3 WASM SIMD128 match reference JS numerically and on decisions", (t) => {
  // `runs/` is not versioned: a git worktree finds it in the main checkout next to it.
  const runs = ["runs", "../tiny-eco/runs"].map((d) => path.resolve(d)).find((d) => fs.existsSync(d)) ?? "runs";
  const binPath = path.join(runs, "v2_p2_homophone_bigru/homophone_bigru.int8.bin");
  const wordsPath = path.join(runs, "s2_200h_lm/words.tsv.gz");
  const wasmPath = path.resolve("js/homophone_bigru.wasm");
  if (!fs.existsSync(binPath) || !fs.existsSync(wordsPath) || !fs.existsSync(wasmPath)) {
    t.skip("BiGRU binary or lexicon asset absent in clean checkout");
    return;
  }
  const bigru = new HomophoneBiGRU(
    fs.readFileSync(binPath),
    parseWordsTsvCounts(gunzipSync(fs.readFileSync(wordsPath)).toString("utf8"))
  );
  assert.equal(bigru.attachWasm(fs.readFileSync(wasmPath)), true);
  assert.equal(bigru.wasmActive, true);

  const cands = [
    { text: "il a pris son temps et il est prêt pour le départ", score: -12.4 },
    { text: "il à pris son temps et il est prêt pour le départ", score: -12.1 },
    { text: "il a pris sont temps et il et prêt pour le départ", score: -12.2 },
    { text: "il a pris son tant et il est près pour le départ", score: -12.5 },
    { text: "ils ont pris leur temps et ils sont prêts pour le départ", score: -13.1 },
  ];
  const wordsList = cands.map((c) => c.text.split(" "));
  const scRef = bigru.scoreNBestCandidates(wordsList, { useTrie: false, useWasm: false });
  const scTrie = bigru.scoreNBestCandidates(wordsList, { useTrie: true, useWasm: false });
  const scWasm = bigru.scoreNBestCandidates(wordsList, { useTrie: true, useWasm: true });

  for (let i = 0; i < wordsList.length; i++) {
    assert.equal(scTrie[i].homLogP, scRef[i].homLogP, "JS trie homLogP must be bit-exact");
    assert.equal(scTrie[i].genLogP, scRef[i].genLogP, "JS trie genLogP must be bit-exact");
    assert.ok(Math.abs(scWasm[i].homLogP - scRef[i].homLogP) < 1e-4, `WASM homLogP diff ${Math.abs(scWasm[i].homLogP - scRef[i].homLogP)}`);
    assert.ok(Math.abs(scWasm[i].genLogP - scRef[i].genLogP) < 5e-4, `WASM genLogP diff ${Math.abs(scWasm[i].genLogP - scRef[i].genLogP)}`);
  }
  assert.ok(bigru.stats.fwdStepsShared > 0, "Forward prefix trie must share states across N-best");
  assert.ok(bigru.stats.bwdStepsShared > 0, "Backward suffix trie must share states across N-best");

  const opts = { wHom: 0.0, wGen: 0.5, wFin: 0.3, tau: 2.5, minWordCount: 25 };
  const fin = cands[1].text;
  const rRef = applyHomophoneStack(bigru, cands, fin, { ...opts, useTrie: false, useWasm: false });
  const rTrie = applyHomophoneStack(bigru, cands, fin, { ...opts, useTrie: true, useWasm: false });
  const rWasm = applyHomophoneStack(bigru, cands, fin, { ...opts, useTrie: true, useWasm: true });
  assert.equal(rTrie.text, rRef.text);
  assert.equal(rWasm.text, rRef.text);
  assert.equal(rWasm.rerankedText, rRef.rerankedText);
});
