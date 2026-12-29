import test from "node:test";
import assert from "node:assert/strict";
import { WordList } from "../../js/listhead.mjs";
import { WordContext } from "../../js/word_context.mjs";
import { LivePrefixReader } from "../../js/live_prefix.mjs";
import { FilePrefixHead } from "../../js/file_prefix.mjs";
import { buildMiniContextBin, makeZeroHead } from "./helpers.mjs";

function wordEditDistance(a, b) {
  const aw = a.trim() ? a.trim().split(/\s+/) : [];
  const bw = b.trim() ? b.trim().split(/\s+/) : [];
  const prev = Array.from({ length: bw.length + 1 }, (_, j) => j);
  for (let i = 1; i <= aw.length; i++) {
    const cur = [i];
    for (let j = 1; j <= bw.length; j++) {
      cur.push(Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (aw[i - 1] === bw[j - 1] ? 0 : 1)));
    }
    for (let j = 0; j <= bw.length; j++) prev[j] = cur[j];
  }
  return prev[bw.length];
}

function oracleWer(segments, k) {
  let err = 0, refWords = 0;
  for (const seg of segments) {
    const refLen = seg.ref.trim() ? seg.ref.trim().split(/\s+/).length : 0;
    refWords += refLen;
    const cands = seg.candidates.slice(0, k);
    let best = Infinity;
    for (const c of cands) {
      const d = wordEditDistance(seg.ref, c.lexicalText);
      if (d < best) best = d;
    }
    err += best === Infinity ? refLen : best;
  }
  return refWords > 0 ? err / refWords : 0;
}

test("N-best preserves exact top-1, deduplicates after restoration, reports components & pruning, and satisfies oracle@32 <= oracle@8 <= top1", () => {
  const V = 256, D = 160;
  const pieces = [
    "<blank>", "<unk>",
    "▁il", "▁elle", "▁a", "▁est", "▁parle", "▁parlé",
    "▁d'", "▁l'", "▁été", "▁cœur", "▁œuf", "▁ami",
    "▁français", "▁déjà", "▁à", "▁un", "▁une", "▁bon",
  ];
  while (pieces.length < V) pieces.push(`▁w${pieces.length}`);

  const { meta, buffer: headBuf } = makeZeroHead(V, D);
  const words = ["il", "elle", "a", "est", "parle", "parlé", "d'", "l'", "été", "cœur", "œuf", "ami", "français", "déjà", "à", "un", "une", "bon"];
  const wl = new WordList(words.map((w, i) => `${w}\t${500 - i * 10}`).join("\n") + "\n");
  const { buffer: ctxBuf } = buildMiniContextBin({
    words,
    pairs: [["<s>", "il", 6, -1], ["il", "a", 8, -1], ["a", "parlé", 10, -1], ["il", "parle", 9, -1]],
    triples: [["<s>", "il", "a", 12], ["il", "a", "parlé", 14]],
  });
  const table = new WordContext(ctxBuf);

  // Build ambiguous acoustic frames so beam carries rich competing French hypotheses:
  // Frame 0: il (2) vs elle (3)
  // Frame 1: a (4) vs est (5) vs blank (0)
  // Frame 2: parlé (7) vs parle (6) vs déjà (15)
  // Frame 3: d' (8) vs l' (9) vs à (16)
  // Frame 4: été (10) vs ami (13) vs œuf (12) vs cœur (11)
  const steps = 5;
  const logits = new Float32Array(steps * V).fill(-10);
  const rows = new Float32Array(steps * D);
  const setFrame = (t, scores) => {
    for (const [id, val] of scores) logits[t * V + id] = val;
  };
  setFrame(0, [[2, 2.2], [3, 2.0], [0, 0.2]]);
  setFrame(1, [[4, 2.1], [5, 1.8], [0, 1.5]]);
  setFrame(2, [[7, 2.3], [6, 2.15], [15, 1.7], [0, 0.1]]);
  setFrame(3, [[8, 2.0], [9, 1.9], [16, 1.85], [0, 0.5]]);
  setFrame(4, [[10, 2.2], [13, 2.05], [12, 1.95], [11, 1.8]]);

  // 1. Production mode top-1 MUST equal N-best top-1 identically (with context)
  const fileProd = new FilePrefixHead(meta, headBuf, pieces, wl, {}, 0.0);
  const fileDiag = new FilePrefixHead(meta, headBuf, pieces, wl, {}, 0.0);
  fileProd.useContext(table, { width: 16, prune: 12 });
  fileDiag.useContext(table, { width: 16, prune: 12 });

  const prodIds = fileProd.read(logits, rows, steps);
  const prodText = fileProd.textOf(prodIds);
  const diag8 = fileDiag.readWithNBest(logits, rows, steps, { nbest: 8, beam: 16, shortlist: 12, metric: "lexical" });

  assert.deepEqual(diag8.ids, prodIds, "Top-1 piece IDs must be strictly identical to production mode");
  assert.equal(diag8.text, prodText, "Top-1 text must be strictly identical to production mode");
  assert.ok(diag8.nbest.effectiveK > 1 && diag8.nbest.effectiveK <= 8);
  assert.equal(diag8.nbest.requestedK, 8);
  assert.equal(diag8.nbest.beamSize, 16);
  assert.equal(diag8.nbest.shortlistSize, 12);

  // Verify deduplication, strictly non-increasing scores, and structured metadata
  const seenKeys = new Set();
  for (let i = 0; i < diag8.nbest.candidates.length; i++) {
    const c = diag8.nbest.candidates[i];
    assert.equal(c.rank, i + 1);
    assert.ok(!seenKeys.has(c.dedupKey), `Duplicate candidate text: ${c.dedupKey}`);
    seenKeys.add(c.dedupKey);
    assert.equal(typeof c.score, "number");
    assert.equal(typeof c.components.logAcousticMass, "number");
    assert.equal(typeof c.components.contextRank, "number");
    assert.equal(typeof c.components.units, "number");
    assert.equal(typeof c.pruning.beamWidthPruned, "number");
    if (i > 0) assert.ok(c.score <= diag8.nbest.candidates[i - 1].score + 1e-12);
  }

  // 2. Widened search: top 32 with beam 128, shortlist 32
  const diag32 = fileDiag.readWithNBest(logits, rows, steps, { nbest: 32, beam: 128, shortlist: 32, metric: "lexical" });
  assert.ok(diag32.nbest.effectiveK > diag8.nbest.effectiveK, "Widened search (beam 128) should expose more hypotheses");
  assert.equal(diag32.nbest.beamSize, 128);
  assert.equal(diag32.nbest.shortlistSize, 32);

  // 3. Monotonicity on ONE fixed ordered list: oracle@32 <= oracle@8 <= top1
  // Pick a target reference that appears deeper in the 32-best list!
  const ref = "elle est parle l'cœur";
  const seg = [{ ref, candidates: diag32.nbest.candidates }];
  const top1 = oracleWer(seg, 1);
  const o8 = oracleWer(seg, 8);
  const o32 = oracleWer(seg, 32);
  assert.ok(o32 <= o8 + 1e-12 && o8 <= top1 + 1e-12, `Expected oracle@32 (${o32}) <= oracle@8 (${o8}) <= top1 (${top1})`);

  // 4. Also verify non-context mode top-1 invariance and N-best works cleanly
  const noCtxProd = new LivePrefixReader(meta, headBuf, pieces, wl, {});
  const noCtxDiag = new LivePrefixReader(meta, headBuf, pieces, wl, {});
  const ncProd = noCtxProd.readHead(logits, rows, steps);
  const ncDiag = noCtxDiag.readHead(logits, rows, steps, null, null, { nbest: 3, beam: 3, shortlist: 12 });
  assert.deepEqual(ncDiag, ncProd);
  assert.ok(noCtxDiag.lastNBest.effectiveK >= 1);

  // 5. Silence (all frames blank) produces zero words deterministically
  const silLogits = new Float32Array(steps * V).fill(-10);
  for (let t = 0; t < steps; t++) silLogits[t * V + 0] = 10;
  const silRes = fileDiag.readWithNBest(silLogits, rows, steps, { nbest: 8 });
  assert.equal(silRes.text, "");
  assert.equal(silRes.ids.length, 0);
});
