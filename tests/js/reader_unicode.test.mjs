import test from "node:test";
import assert from "node:assert/strict";
import { WordContext } from "../../js/word_context.mjs";
import { WordList, CONTEXT_ID_ABSENT } from "../../js/listhead.mjs";
import { LivePrefixReader } from "../../js/live_prefix.mjs";
import { FilePrefixHead } from "../../js/file_prefix.mjs";
import { makeZeroHead, buildMiniContextBin } from "./helpers.mjs";

function makeFrenchPieces(V = 256) {
  const pieces = ["<blank>", "<unk>", "▁ami", "▁cœur", "▁déjà", "▁fran", "çais", "▁parle", "▁à", "▁été", "▁œuf", "▁ornitho", "rynque", "▁dup", "ont", "▁l'", "▁homme"];
  while (pieces.length < V) pieces.push(`p${pieces.length}`);
  return pieces;
}

function makeLogitsForSequence(seq, V) {
  const steps = seq.length;
  const logits = new Float32Array(steps * V).fill(-12);
  for (let t = 0; t < steps; t++) logits[t * V + seq[t]] = 12;
  return logits;
}

test("WordContext NFC/NFD lookup finds all 8 French words, rejects prefixes, hits V-1", () => {
  const frWords = ["ami", "cœur", "déjà", "français", "parle", "à", "été", "œuf"];
  const { buffer, idOf, bos } = buildMiniContextBin({
    words: frWords,
    pairs: [["<s>", "ami", 10, -1], ["ami", "parle", 12, -2]],
    leaves: [["déjà", "été", 8], ["cœur", "œuf", 6]],
    triples: [["<s>", "ami", "parle", 16], ["ami", "parle", "français", 18]],
  });
  const table = new WordContext(buffer);
  assert.equal(table.bos, bos);
  for (const w of frWords) {
    assert.equal(table.id(w), idOf.get(w), `NFC lookup failed for ${w}`);
  }
  assert.equal(table.id("e\u0301te\u0301"), idOf.get("été"));
  assert.equal(table.id("de\u0301ja\u0300"), idOf.get("déjà"));
  assert.equal(table.id("franc\u0327ais"), idOf.get("français"));
  assert.equal(table.id("a\u0300"), idOf.get("à"));
  assert.equal(table.id("am"), -1);
  assert.equal(table.id("cœu"), -1);
  assert.equal(table.id("absent"), -1);
  assert.equal(table.id("œuf"), table.words - 1);
});

test("WordContext handles non-zero BOS ID from header (word starting with '!' or '\'' < '<')", () => {
  // "'" is ASCII 39 < '<' (60), so "<s>" is NOT ID 0!
  const { buffer, bos } = buildMiniContextBin({ words: ["'test", "été", "œuf"] });
  const table = new WordContext(buffer);
  assert.equal(table.bos, bos);
  assert.equal(table.bos, 1);
  assert.notEqual(table.bos, 0);
});

test("LivePrefixReader full system: end-of-word, EOF closure, live tail resumption, trie-known/table-absent, annex parity, and OOV survival", () => {
  const V = 256, D = 160;
  const pieces = makeFrenchPieces(V);
  const { meta, buffer: headBuf } = makeZeroHead(V, D);

  const frWords = ["ami", "cœur", "déjà", "français", "parle", "à", "été", "œuf"];
  const { buffer: ctxBuf } = buildMiniContextBin({
    words: frWords,
    pairs: [["<s>", "ami", 10, -1], ["ami", "parle", 12, -2]],
    leaves: [["déjà", "été", 8], ["cœur", "œuf", 6]],
    triples: [["<s>", "ami", "parle", 16], ["ami", "parle", "français", 18]],
  });
  const table = new WordContext(ctxBuf);

  // words.tsv.gz strictly 2 columns; includes "ornithorynque" (known in trie, absent in context.bin!)
  const tsvLines = [
    ...frWords.map((w, i) => `${w}\t${1000 - i * 10}`),
    "ornithorynque\t50",
    "l'\t2000",
    "homme\t500",
  ];
  const tsvText = tsvLines.join("\n") + "\n";
  const annexIds = new Uint16Array(tsvLines.length);
  tsvLines.forEach((line, i) => {
    const word = line.split("\t")[0];
    const cid = table.id(word);
    annexIds[i] = cid >= 0 ? cid : CONTEXT_ID_ABSENT;
  });

  const wlDirect = new WordList(tsvText);
  const wlAnnex = new WordList(tsvText, annexIds);

  const readerDirect = new LivePrefixReader(meta, headBuf, pieces, wlDirect, {});
  const readerAnnex = new LivePrefixReader(meta, headBuf, pieces, wlAnnex, {});
  readerDirect.useContext(table, { width: 8, prune: 12 });
  readerAnnex.useContext(table, { width: 8, prune: 12 });

  // 1. Sequence: "ami parle français ornithorynque déjà été" (multi-piece word "fran"+"çais" and "ornitho"+"rynque")
  // Piece IDs: 2=▁ami, 7=▁parle, 5=▁fran, 6=çais, 11=▁ornitho, 12=rynque, 4=▁déjà, 9=▁été
  const seq = [2, 0, 7, 0, 5, 6, 0, 11, 12, 0, 4, 0, 9];
  const logits = makeLogitsForSequence(seq, V);
  const rows = new Float32Array(seq.length * D);

  const outDirect = readerDirect.readHead(logits, rows, seq.length);
  const outAnnex = readerAnnex.readHead(logits, rows, seq.length);
  assert.deepEqual(outDirect, [2, 7, 5, 6, 11, 12, 4, 9]);
  assert.deepEqual(outAnnex, outDirect);
  assert.ok(readerAnnex.wordContext.stats.annexLookups > 0, "Annex lookup path must be exercised");

  // 2. Verify known-in-trie but absent-from-context word ("ornithorynque"):
  //    listed === true (off === 0), backoff applied, table state reset to (-1, -1) for C0!
  const fakeParent = { id: 0, parent: null, units: 0, count: 0, off: 0, tw: table.bos, tp: -1, open: "ornithorynque", node: wlAnnex.findNode("ornithorynque") };
  const done = readerAnnex.finishWord(fakeParent);
  assert.equal(done.off, 0, "Trie-known word absent from context.bin must remain lexically known (off=0)");
  assert.equal(done.count, 1);
  assert.equal(done.tw, -1, "C0 backoff resets tw to -1 on missing context ID");
  assert.equal(done.tp, -1, "C0 backoff resets tp to -1 on missing context ID");
  assert.equal(done.units, -2, "Word backoff from bos applied");

  // 3. Live tail resumption: < 24 pieces preserves BOS and scores committed French words;
  //    open word ("fran") stays open in committedWords.
  const shortTail = [2, 7, 5]; // "ami", "parle", open "fran"
  const stShort = readerAnnex.committedWords(shortTail);
  assert.equal(stShort.open, "fran");
  assert.equal(stShort.tw, table.id("parle"));
  assert.ok(stShort.tp >= 0, "Pair ('ami', 'parle') state preserved after live resumption");

  // >= 24 pieces drops BOS and skips incomplete leading piece
  const longTail = [6, ...new Array(21).fill(2), 4, 9]; // starts with continuation 'çais', total length 24
  assert.equal(longTail.length, 24);
  const stLong = readerAnnex.committedWords(longTail);
  assert.equal(stLong.open, "été");
  assert.equal(stLong.tw, table.id("déjà"));

  // 4. Out-of-lexicon proper noun ("dupont" = pieces 13, 14) is NOT permanently pruned in LivePrefixReader!
  const oovSeq = [2, 0, 13, 14]; // "ami dupont"
  const oovLogits = makeLogitsForSequence(oovSeq, V);
  const oovRows = new Float32Array(oovSeq.length * D);
  const oovIds = readerAnnex.readHead(oovLogits, oovRows, oovSeq.length);
  assert.deepEqual(oovIds, [2, 13, 14], "Out-of-lexicon proper noun must survive prefix search");

  // Also test second-pass FilePrefixHead with WordList check: when no listed word matches strong OOV frames,
  // unknown proper noun is preserved!
  const fileHead = new FilePrefixHead(meta, headBuf, pieces, wlAnnex, {}, 0.0);
  fileHead.useContext(table, { width: 8, prune: 12 });
  const changes = [];
  const fileIds = fileHead.read(oovLogits, oovRows, oovSeq.length, null, changes);
  assert.equal(fileHead.textOf(fileIds), "ami dupont");
  assert.equal(changes.length, 0);
});
