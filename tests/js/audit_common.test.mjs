import test from "node:test";
import assert from "node:assert/strict";
import { resolveIndexEntries } from "../../scripts/audit_common.mjs";

// Three speakers read FLEURS sentence 7: the id alone does not identify a recording.
const index = [
  { id: 7, off: 0, n: 10, text: "l' été arrive" },
  { id: 9, off: 10, n: 12, text: "bonjour" },
  { id: 7, off: 22, n: 15, text: "l' été arrive" },
  { id: 7, off: 37, n: 11, text: "l' été arrive" },
];
const row = (id, ref_lexical, row_offset) => ({ id, ref_lexical, ...(row_offset === undefined ? {} : { row_offset }) });

test("repeated sentence ids resolve to distinct recordings, in index order", () => {
  const rows = [row("7", "l'été arrive"), row("9", "bonjour"), row("7", "l'été arrive")];
  assert.deepEqual(resolveIndexEntries(rows, index).map((e) => e.off), [0, 10, 22]);
});

test("row_offset (own or companion file) selects the exact recording", () => {
  assert.equal(resolveIndexEntries([row("7", "l'été arrive", 37)], index)[0].off, 37);
  assert.equal(resolveIndexEntries([row("7", "l'été arrive")], index, { offsets: [22] })[0].off, 22);
});

test("ambiguous or inconsistent identities throw instead of evaluating other audio", () => {
  assert.throws(() => resolveIndexEntries([row("7", "l'été arrive", 0), row("7", "l'été arrive", 0)], index), /resolved twice/);
  assert.throws(() => resolveIndexEntries([row("9", "bonjour", 22)], index), /cannot resolve/);
  assert.throws(() => resolveIndexEntries([row("7", "bonsoir", 0)], index), /reference mismatch/);
  assert.throws(() => resolveIndexEntries([row("9", "bonjour"), row("9", "bonjour")], index), /cannot resolve/);
});
