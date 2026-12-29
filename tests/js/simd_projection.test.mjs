import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { WordList } from "../../js/listhead.mjs";
import { LivePrefixReader } from "../../js/live_prefix.mjs";
import { FilePrefixHead } from "../../js/file_prefix.mjs";
import { WordContext } from "../../js/word_context.mjs";
import { exactProjection, attachScalarFallbackStats, wasmFilenameForVocab } from "../../js/head_projection.mjs";
import { buildMiniContextBin } from "./helpers.mjs";

const ORDER = [
  "enc.weight", "enc.bias", "out.weight", "out.bias", "flag.weight",
  "emb.weight", "ctx.weight", "ctx.bias", "dec.weight", "dec.bias",
];

// Deterministic PRNG (mulberry32) so tests are 100% reproducible.
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeNonZeroHead(V, seed = 42, D = 160, J = 192, P = 128, k = 2, groups = 32) {
  const rand = mulberry32(seed);
  const per = P / groups;
  const shapes = {
    "enc.weight": [J, D],
    "enc.bias": [J],
    "out.weight": [V, J],
    "out.bias": [V],
    "flag.weight": [2, J],
    "emb.weight": [V, P],
    "ctx.weight": [P, per, k],
    "ctx.bias": [P],
    "dec.weight": [J, P],
    "dec.bias": [J],
  };
  const tensors = [];
  let offset = 0;
  for (const name of ORDER) {
    const shape = shapes[name];
    const size = shape.reduce((a, b) => a * b, 1);
    tensors.push({ name, shape, offset });
    offset += size;
  }
  const buffer = new ArrayBuffer(offset * 4);
  const f32 = new Float32Array(buffer);
  for (let i = 0; i < f32.length; i++) f32[i] = (rand() - 0.5) * 0.2;
  const meta = { k, groups, no_sound_score: 0.75, row_size: D, tensors };
  return { meta, buffer };
}

function loadWasm(V) {
  const file = wasmFilenameForVocab(V);
  assert.ok(file, `Expected wasm filename for V=${V}`);
  const bytes = fs.readFileSync(new URL(`../../js/${file}`, import.meta.url));
  return new WebAssembly.Module(bytes);
}

for (const V of [256, 384]) {
  test(`SIMD V=${V}: exact numerical parity across list lengths 1, 4, 12, 13, 16, 17, id=V-1, and fallback counters`, () => {
    const D = 160, J = 192, steps = 6;
    const { meta, buffer } = makeNonZeroHead(V, 100 + V);
    const pieces = ["<blank>", "<unk>", "▁ami", "▁cœur", "▁été", "▁œuf"];
    while (pieces.length < V) pieces.push(`▁t${pieces.length}`);
    const wl = new WordList("ami\t100\ncœur\t80\nété\t90\nœuf\t70\n");

    const simdReader = new LivePrefixReader(meta, buffer, pieces, wl, {});
    const scalarReader = new LivePrefixReader(meta, buffer, pieces, wl, {});
    attachScalarFallbackStats(scalarReader, "simd_disabled");

    const ok = exactProjection(simdReader, loadWasm(V), { strict: true });
    assert.equal(ok, true);
    assert.equal(simdReader.projectionStats.mode, "wasm-simd");
    assert.equal(simdReader.projectionStats.V, V);
    assert.equal(simdReader.projectionStats.K, 16);

    const rand = mulberry32(999 + V);
    const logits = new Float32Array(steps * V);
    const rows = new Float32Array(steps * D);
    for (let i = 0; i < logits.length; i++) logits[i] = (rand() - 0.5) * 4;
    for (let i = 0; i < rows.length; i++) rows[i] = (rand() - 0.5) * 2;

    for (const r of [simdReader, scalarReader]) {
      r.logits = logits;
      r.rows = rows;
      r.filled = 0;
      r.e = new Float64Array(steps * J);
    }

    // 1. Acoustic projection parity (exact binary64 sum order!)
    for (let f = 0; f < steps; f++) {
      simdReader.project(f);
      scalarReader.project(f);
      for (let j = 0; j < J; j++) {
        const diff = Math.abs(simdReader.e[f * J + j] - scalarReader.e[f * J + j]);
        assert.ok(diff <= 1e-13, `V=${V} frame=${f} j=${j} acoustic diff=${diff}`);
      }
    }
    assert.equal(simdReader.projectionStats.projectSimdCalls, steps);
    assert.equal(scalarReader.projectionStats.projectScalarCalls, steps);

    // 2. Shortlist lengths: 1, 4, 12, 13, 16 (SIMD path) and 17 (explicit scalar fallback, NO truncation!)
    const lengths = [1, 4, 12, 13, 16, 17];
    const ctx = simdReader.context([2, V - 1]);
    for (const len of lengths) {
      const ids = [0];
      if (len > 1) ids.push(V - 1); // Always exercise V - 1 (255 or 383)!
      let nextId = 1;
      while (ids.length < len) {
        if (nextId !== V - 1) ids.push(nextId);
        nextId++;
      }
      assert.equal(ids.length, len);

      for (const flag of [0, 1]) {
        const pSimd = Array.from(simdReader.probabilities(0, ids, ctx, flag)).slice(0, len);
        const pScalar = Array.from(scalarReader.probabilities(0, ids, ctx, flag)).slice(0, len);
        assert.equal(pSimd.length, len);
        for (let i = 0; i < len; i++) {
          const diff = Math.abs(pSimd[i] - pScalar[i]);
          assert.ok(diff <= 1e-13, `V=${V} len=${len} flag=${flag} i=${i} prob diff=${diff}`);
        }
      }
    }

    // Verify exact SIMD vs fallback counts:
    // 5 lengths (1,4,12,13,16) x 2 flags = 10 SIMD calls; length 17 x 2 flags = 2 shortlist_overflow fallbacks
    assert.equal(simdReader.projectionStats.probSimdCalls, 10);
    assert.equal(simdReader.projectionStats.fallbackReasons.shortlist_overflow, 2);
    assert.equal(simdReader.projectionStats.probFallbackCalls, 2);

    // 3. Blank-not-first fallback
    const noBlankIds = [2, 3, V - 1];
    const pNbSimd = Array.from(simdReader.probabilities(1, noBlankIds, ctx, 0)).slice(0, noBlankIds.length);
    const pNbScalar = Array.from(scalarReader.probabilities(1, noBlankIds, ctx, 0)).slice(0, noBlankIds.length);
    for (let i = 0; i < noBlankIds.length; i++) {
      assert.ok(Math.abs(pNbSimd[i] - pNbScalar[i]) <= 1e-13);
    }
    assert.equal(simdReader.projectionStats.fallbackReasons.blank_not_first, 1);

    // 4. Out-of-range token ID rejected safely before WASM gather
    assert.throws(() => simdReader.probabilities(1, [0, V], ctx, 0), RangeError);
    assert.throws(() => simdReader.probabilities(1, [0, -1], ctx, 0), RangeError);
    assert.equal(simdReader.projectionStats.fallbackReasons.invalid_id, 2);

    // 5. Full decoding parity in file & live modes (blank/repeat events + context table)
    const { buffer: ctxBuf } = buildMiniContextBin({ words: ["ami", "cœur", "été", "œuf"], pairs: [["<s>", "ami", 8, -1]] });
    const table = new WordContext(ctxBuf);
    const fileSimd = new FilePrefixHead(meta, buffer, pieces, wl, {}, 0.75);
    const fileScalar = new FilePrefixHead(meta, buffer, pieces, wl, {}, 0.75);
    fileSimd.useContext(table, { width: 16, prune: 12 });
    fileScalar.useContext(table, { width: 16, prune: 12 });
    assert.equal(exactProjection(fileSimd.prefix, loadWasm(V)), true);
    attachScalarFallbackStats(fileScalar.prefix, "simd_disabled");

    // Create deterministic logits with repeated pieces and blanks
    const seqSteps = 10;
    const seqLogits = new Float32Array(seqSteps * V).fill(-5);
    const seqRows = new Float32Array(seqSteps * D);
    const target = [2, 2, 0, 3, 3, 0, 4, 0, 5, V - 1];
    for (let t = 0; t < seqSteps; t++) seqLogits[t * V + target[t]] = 4.0;
    for (let i = 0; i < seqRows.length; i++) seqRows[i] = (rand() - 0.5) * 0.5;

    const idsSimd = fileSimd.read(seqLogits, seqRows, seqSteps);
    const idsScalar = fileScalar.read(seqLogits, seqRows, seqSteps);
    assert.deepEqual(idsSimd, idsScalar);
    assert.ok(fileSimd.prefix.projectionStats.probSimdCalls > 0);
    assert.equal(fileScalar.prefix.projectionStats.mode, "scalar-js");
    assert.ok(fileScalar.prefix.projectionStats.probFallbackCalls > 0);

    // Live pass with history (after piece repeat)
    const liveSimd = new LivePrefixReader(meta, buffer, pieces, wl, {});
    const liveScalar = new LivePrefixReader(meta, buffer, pieces, wl, {});
    liveSimd.useContext(table, { width: 16, prune: 12 });
    liveScalar.useContext(table, { width: 16, prune: 12 });
    exactProjection(liveSimd, loadWasm(V));
    attachScalarFallbackStats(liveScalar, "simd_disabled");

    const hist = { last: [0, 2], prev: 2, priorTail: [2] };
    const liveIdsSimd = liveSimd.readHead(seqLogits, seqRows, seqSteps, null, hist);
    const liveIdsScalar = liveScalar.readHead(seqLogits, seqRows, seqSteps, null, hist);
    assert.deepEqual(liveIdsSimd, liveIdsScalar);
    assert.ok(liveSimd.projectionStats.probSimdCalls > 0);
  });
}

test("SIMD module/vocab mismatch is refused BEFORE weight copy (256 vs 384)", () => {
  const wl = new WordList("ami\t10\n");
  const pieces256 = Array.from({ length: 256 }, (_, i) => (i < 2 ? `<s${i}>` : `▁a${i}`));
  const pieces384 = Array.from({ length: 384 }, (_, i) => (i < 2 ? `<s${i}>` : `▁a${i}`));

  const { meta: m256, buffer: b256 } = makeNonZeroHead(256, 1);
  const { meta: m384, buffer: b384 } = makeNonZeroHead(384, 2);

  const r256 = new LivePrefixReader(m256, b256, pieces256, wl, {});
  const r384 = new LivePrefixReader(m384, b384, pieces384, wl, {});

  assert.equal(exactProjection(r256, loadWasm(384)), false);
  assert.equal(r256.projectionStats.mode, "scalar-js");
  assert.equal(r256.projectionStats.fallbackReason, "vocab_mismatch");
  assert.throws(() => exactProjection(r256, loadWasm(384), { strict: true }), /vocab_mismatch/);

  assert.equal(exactProjection(r384, loadWasm(256)), false);
  assert.equal(r384.projectionStats.mode, "scalar-js");
  assert.equal(r384.projectionStats.fallbackReason, "vocab_mismatch");
  assert.throws(() => exactProjection(r384, loadWasm(256), { strict: true }), /vocab_mismatch/);
});
