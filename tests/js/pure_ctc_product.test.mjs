import test from "node:test";
import assert from "node:assert/strict";
import { applyHomophoneStack, parseWordsTsvCounts } from "../../js/homophone_bigru.mjs";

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
