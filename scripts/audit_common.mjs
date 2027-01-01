// Shared helpers for the 41c1b01 audit evaluators (frozen logits, lots B/C, lot E phase study).
//
// Clip identity: FLEURS ids are SENTENCE ids (several speakers read the same sentence: 200 dev clips, 107 ids).
// A clip is therefore identified by (split, row_offset). Nothing is guessed: an id shared by several recordings needs an
// explicit offset, its own or that of a verified companion file.
import fs from "node:fs";
import path from "node:path";
import { acousticToLexical } from "../js/text_fr.mjs";

export const N_MELS = 80;
export const MEL_U8_OFFSET = 23.1;
export const MEL_U8_SCALE = 7.0;
export const whole = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
export const splitWords = (t) => t.split(/\s+/).filter(Boolean);
export const readJsonl = (p) => fs.readFileSync(p, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));

export function makeDummyHeadMeta(vocab, blankPenalty = 0.75) {
  const D = 4, J = 4, P = 4, K = 2, G = 2;
  const tensors = [
    { name: "enc.weight", shape: [J, D] }, { name: "enc.bias", shape: [J] },
    { name: "out.weight", shape: [vocab, J] }, { name: "out.bias", shape: [vocab] },
    { name: "flag.weight", shape: [2, J] }, { name: "emb.weight", shape: [vocab, P] },
    { name: "ctx.weight", shape: [P, K * P] }, { name: "ctx.bias", shape: [P] },
    { name: "dec.weight", shape: [J, P] }, { name: "dec.bias", shape: [J] },
  ];
  let total = 0;
  for (const t of tensors) total += t.shape.reduce((a, b) => a * b, 1);
  return { meta: { k: K, groups: G, no_sound_score: blankPenalty, tensors }, weights: new ArrayBuffer(total * 4) };
}

export function editDist(a, b) {
  const m = a.length, n = b.length;
  let prev = new Int32Array(n + 1), cur = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    cur[0] = i;
    const ai = a[i - 1];
    for (let j = 1; j <= n; j++) {
      const sub = prev[j - 1] + (ai === b[j - 1] ? 0 : 1);
      cur[j] = Math.min(sub, prev[j] + 1, cur[j - 1] + 1);
    }
    [prev, cur] = [cur, prev];
  }
  return prev[n];
}

export function f16ToF32(h) {
  const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

const offsetOf = (v, where) => {
  if (v === undefined || v === null) return null;
  if (!Number.isInteger(v) || v < 0) throw new Error(`${where}: invalid row_offset ${v}`);
  return v;
};

/** Offsets of an index must be unique, in bounds and must not overlap. */
export function checkIndex(index, { split = "", melRows = null } = {}) {
  const byOff = new Map();
  for (const it of index) {
    const off = offsetOf(it.off, `${split} index`);
    if (off === null || !Number.isInteger(it.n) || it.n <= 0) throw new Error(`${split} index: clip ${it.id} has no valid offset and length`);
    if (byOff.has(off)) throw new Error(`${split} index: duplicated offset ${off}`);
    byOff.set(off, it);
  }
  let end = 0;
  for (const off of [...byOff.keys()].sort((x, y) => x - y)) {
    if (off < end) throw new Error(`${split} index: clip at offset ${off} overlaps the previous one`);
    end = off + byOff.get(off).n;
  }
  if (melRows !== null && end > melRows) throw new Error(`${split} index: clips end at row ${end}, features have ${melRows} rows`);
  return byOff;
}

/**
 * The exact index entry of every row. `companion` holds one record per row, in the same order; for an id shared by several
 * recordings it must also carry the row's own prediction (`preds[s]` against `systems[s].final_text`), as order proves nothing.
 * Same rules as `resolve_clips` in scripts/eval_common.py: anything ambiguous or contradictory throws.
 */
export function resolveIndexEntries(rows, index, { split = "", companion = null, melRows = null } = {}) {
  const byOff = checkIndex(index, { split, melRows });
  const byId = new Map();
  for (const it of index) {
    const k = String(it.id);
    if (!byId.has(k)) byId.set(k, []);
    byId.get(k).push(it);
  }
  if (companion && companion.length !== rows.length) throw new Error(`${split}: companion file has ${companion.length} rows, expected ${rows.length}`);
  const used = new Set();
  return rows.map((r, i) => {
    const id = String(r.id);
    const where = `${split} row ${i} (id ${id})`;
    const own = offsetOf(r.row_offset, where);
    const c = companion?.[i];
    if (c) {
      if (String(c.id) !== id || (c.split ?? split) !== split) throw new Error(`${where}: companion row is another clip (${c.split}, ${c.id})`);
      if (c.ref_lexical != null && r.ref_lexical != null && c.ref_lexical !== r.ref_lexical) throw new Error(`${where}: companion reference differs`);
    }
    const other = c ? offsetOf(c.row_offset, `${where}, companion`) : null;
    if (c) {
      const shared = Object.keys(r.systems ?? {}).filter((s) => c.preds?.[s] !== undefined);
      if (shared.some((s) => r.systems[s].final_text !== c.preds[s])) throw new Error(`${where}: companion prediction differs, the two files are not aligned`);
      const same = byId.get(id)?.length ?? 0;
      if (own === null && !shared.length && same > 1) throw new Error(`${where}: ${same} recordings share this id and the companion has no common prediction to prove the match`);
    }
    if (own !== null && other !== null && own !== other) throw new Error(`${where}: row_offset ${own} contradicts companion offset ${other}`);
    const off = own ?? other;
    let it;
    if (off === null) {
      const found = byId.get(id) ?? [];
      if (found.length > 1) throw new Error(`${where}: ${found.length} recordings share this id, row_offset is required`);
      if (!found.length) throw new Error(`${where}: not in the index`);
      it = found[0];
    } else {
      it = byOff.get(off);
      if (!it) throw new Error(`${where}: no clip starts at offset ${off}`);
      if (String(it.id) !== id) throw new Error(`${where}: offset ${off} belongs to id ${it.id}`);
    }
    if (used.has(it.off)) throw new Error(`${where}: offset ${it.off} is used twice`);
    used.add(it.off);
    for (const src of c ? [r, c] : [r]) {
      if (src.n_frames != null && src.n_frames !== it.n) throw new Error(`${where}: length ${src.n_frames} differs from the index (${it.n})`);
      const wrongText = (src.ref_acoustic != null && src.ref_acoustic !== it.text)
        || (src.ref_lexical != null && it.text != null && acousticToLexical(it.text) !== src.ref_lexical);
      if (wrongText) throw new Error(`${where}: reference differs from the index`);
    }
    return it;
  });
}

/** Load the clips of an N-best JSONL with their mels. `perClipPath` is a companion file (same rows, same order) that
 * supplies the offsets of an older N-best; `perSplit` / `skipPerSplit` select rows of every split. */
export function loadClips(nbestPath, featsDir, { perClipPath = null, perSplit = Infinity, skipPerSplit = 0 } = {}) {
  const rows = readJsonl(nbestPath);
  const companion = perClipPath ? readJsonl(perClipPath) : null;
  if (companion && companion.length !== rows.length) throw new Error("per-clip and N-best files differ in length");
  const bySplit = new Map();
  rows.forEach((r, i) => {
    if (!bySplit.has(r.split)) bySplit.set(r.split, []);
    bySplit.get(r.split).push(i);
  });
  const clips = new Array(rows.length);
  for (const [split, list] of bySplit) {
    const index = JSON.parse(fs.readFileSync(path.join(featsDir, `${split}.index.json`), "utf8"));
    const u8Path = path.join(featsDir, `${split}.mel.u8`);
    const isU8 = fs.existsSync(u8Path);
    const buf = fs.readFileSync(isU8 ? u8Path : path.join(featsDir, `${split}.mel.f16`));
    const entries = resolveIndexEntries(list.map((i) => rows[i]), index, {
      split, companion: companion && list.map((i) => companion[i]), melRows: Math.floor(buf.length / (N_MELS * (isU8 ? 1 : 2))),
    });
    const u16 = isU8 ? null : new Uint16Array(whole(buf));
    list.forEach((i, k) => {
      if (k < skipPerSplit || k >= skipPerSplit + perSplit) return;
      const it = entries[k], r = rows[i];
      const off = it.off * N_MELS, len = it.n * N_MELS;
      const mel = new Float32Array(len);
      if (isU8) for (let j = 0; j < len; j++) mel[j] = buf[off + j] / MEL_U8_SCALE - MEL_U8_OFFSET;
      else for (let j = 0; j < len; j++) mel[j] = f16ToF32(u16[off + j]);
      clips[i] = {
        split, id: String(r.id), row_offset: it.off, speaker_id: r.speaker_id ?? null,
        n: it.n, seconds: it.n * 0.01, mel, ref_lexical: r.ref_lexical, ref: splitWords(r.ref_lexical),
      };
    });
  }
  return clips.filter(Boolean);
}

export function summarize(clips, hyps) {
  const byS = new Map();
  let te = 0, tw = 0;
  clips.forEach((c, i) => {
    const e = editDist(c.ref, splitWords(hyps[i]));
    te += e; tw += c.ref.length;
    if (!byS.has(c.split)) byS.set(c.split, [0, 0]);
    const st = byS.get(c.split); st[0] += e; st[1] += c.ref.length;
  });
  const exact = [...byS.entries()].sort().map(([k, [e, w]]) => [k, 100 * e / Math.max(1, w)]);
  const round = (x) => Number(x.toFixed(3)); // for display: the macro average uses the exact values
  return {
    macro_wer_pct: round(exact.reduce((a, [, x]) => a + x, 0) / exact.length),
    micro_wer_pct: round(100 * te / Math.max(1, tw)),
    errors: te, words: tw, by_split: Object.fromEntries(exact.map(([k, x]) => [k, round(x)])),
  };
}
