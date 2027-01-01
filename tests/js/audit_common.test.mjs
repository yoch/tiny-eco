import test from "node:test";
import assert from "node:assert/strict";
import { checkIndex, resolveIndexEntries, summarize } from "../../scripts/audit_common.mjs";

// Three speakers read FLEURS sentence 7: the id alone does not identify a recording.
const index = [
  { id: 7, off: 0, n: 10, text: "l' été arrive" },
  { id: 9, off: 10, n: 12, text: "bonjour" },
  { id: 7, off: 22, n: 15, text: "l' été arrive" },
  { id: 7, off: 37, n: 11, text: "l' été arrive" },
];
const ref = { 7: "l'été arrive", 9: "bonjour" };
const row = (id, extra = {}) => ({ id: String(id), ref_lexical: ref[id], ...extra });
const offs = (rows, opt) => resolveIndexEntries(rows, index, opt).map((e) => e.off);

test("row_offset selects the exact recording, whatever the order of the speakers", () => {
  const rows = [row(7, { row_offset: 37 }), row(9, { row_offset: 10 }), row(7, { row_offset: 0 })];
  assert.deepEqual(offs(rows), [37, 10, 0]);
  assert.deepEqual(offs([...rows].reverse()), [0, 10, 37]);
});

test("a missing offset is accepted only for an id with one recording", () => {
  assert.deepEqual(offs([row(9)]), [10]);
  assert.throws(() => offs([row(7)]), /3 recordings share this id, row_offset is required/);
});

test("a companion file supplies offsets only when its content proves the match", () => {
  const said = (text) => ({ systems: { s: { final_text: text } } });
  const rows = [row(7, said("un")), row(7, said("deux"))];
  const companion = [row(7, { row_offset: 22, preds: { s: "un" } }), row(7, { row_offset: 0, preds: { s: "deux" } })];
  assert.deepEqual(offs(rows, { companion }), [22, 0]);
  // Two speakers of the same sentence swapped: ids and references still agree, the predictions do not.
  assert.throws(() => offs(rows, { companion: [...companion].reverse() }), /companion prediction differs/);
  assert.throws(() => offs([row(7)], { companion: [row(7, { row_offset: 22 })] }), /no common prediction to prove the match/);
  assert.throws(() => offs(rows, { companion: companion.slice(1) }), /1 rows, expected 2/);
  assert.throws(() => offs([row(9)], { companion: [row(7, { row_offset: 0 })] }), /another clip/);
});

test("contradictory, duplicated, unknown or inconsistent identities throw", () => {
  assert.throws(() => offs([row(7, { row_offset: 0 })], { companion: [row(7, { row_offset: 22 })] }), /contradicts companion/);
  assert.throws(() => offs([row(7, { row_offset: 0 }), row(7, { row_offset: 0 })]), /used twice/);
  assert.throws(() => offs([row(9), row(9)]), /used twice/);
  assert.throws(() => offs([row(9, { row_offset: 22 })]), /belongs to id 7/);
  assert.throws(() => offs([row(7, { row_offset: 5 })]), /no clip starts at offset 5/);
  assert.throws(() => offs([row(7, { row_offset: "0" })]), /invalid row_offset/);
  assert.throws(() => offs([row(7, { row_offset: 0, n_frames: 99 })]), /length 99 differs/);
  assert.throws(() => offs([{ id: "7", row_offset: 0, ref_lexical: "bonsoir" }]), /reference differs/);
});

test("a damaged index is refused", () => {
  const clip = (off, n) => ({ id: off, off, n, text: "" });
  assert.throws(() => checkIndex([clip(0, 5), clip(0, 5)]), /duplicated offset/);
  assert.throws(() => checkIndex([clip(0, 5), clip(3, 5)]), /overlaps/);
  assert.throws(() => checkIndex([clip(0, 5), clip(5, 5)], { melRows: 9 }), /features have 9 rows/);
  assert.throws(() => checkIndex([clip(0, 0)]), /no valid offset and length/);
});

test("the macro average uses exact domain values, not rounded ones", () => {
  // 1/3, 1/3 and 1/6 wrong: exact macro 27.7777..., from rounded domains 27.7776...
  const clips = [["a", 3], ["b", 3], ["c", 6]].map(([split, n]) => ({ split, ref: Array(n).fill("x") }));
  const s = summarize(clips, ["y x x", "y x x", "y x x x x x"]);
  assert.equal(s.macro_wer_pct, 27.778);
  assert.deepEqual(s.by_split, { a: 33.333, b: 33.333, c: 16.667 });
});
