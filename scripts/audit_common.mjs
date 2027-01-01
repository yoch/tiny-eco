// Shared helpers for the 41c1b01 audit evaluators (frozen logits, lots B/C, lot E phase study).
//
// Clip identity: FLEURS ids are SENTENCE ids (several speakers read the same sentence: 200 dev clips, 107 ids).
// Looking a clip up by id alone silently returns the LAST recording of that sentence. Clips must be resolved by
// `row_offset` (unique mel offset); without one, the k-th row of an id maps to the k-th index entry of that id.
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

/** Map every evaluation row to its exact index entry; throws instead of guessing when identity is ambiguous. */
export function resolveIndexEntries(rows, index, { split = "", offsets = null } = {}) {
  const byOff = new Map(index.map((it) => [it.off, it]));
  const byId = new Map();
  for (const it of index) {
    const k = String(it.id);
    if (!byId.has(k)) byId.set(k, []);
    byId.get(k).push(it);
  }
  const taken = new Map();
  const used = new Set();
  return rows.map((r, i) => {
    const id = String(r.id);
    const occurrence = taken.get(id) ?? 0;
    taken.set(id, occurrence + 1);
    const off = r.row_offset ?? offsets?.[i] ?? null;
    const it = off !== null ? byOff.get(off) : byId.get(id)?.[occurrence];
    if (!it || String(it.id) !== id) throw new Error(`${split}: cannot resolve clip ${id} (offset ${off}, occurrence ${occurrence})`);
    if (used.has(it.off)) throw new Error(`${split}: clip ${id} at offset ${it.off} resolved twice`);
    if (r.ref_lexical !== undefined && it.text !== undefined && acousticToLexical(it.text) !== r.ref_lexical) {
      throw new Error(`${split}: reference mismatch for clip ${id} at offset ${it.off}`);
    }
    used.add(it.off);
    return it;
  });
}

/** Load the clips of an N-best JSONL with their mels. `perClipPath` (same order) supplies row offsets if absent;
 * `perSplit` / `skipPerSplit` select rows of every split. */
export function loadClips(nbestPath, featsDir, { perClipPath = null, perSplit = Infinity, skipPerSplit = 0 } = {}) {
  const rows = readJsonl(nbestPath);
  let offsets = null;
  if (perClipPath) {
    const pc = readJsonl(perClipPath);
    if (pc.length !== rows.length) throw new Error("per-clip and N-best files differ in length");
    offsets = pc.map((p, i) => {
      if (p.split !== rows[i].split || String(p.id) !== String(rows[i].id)) throw new Error(`per-clip row ${i} is not aligned`);
      return p.row_offset;
    });
  }
  const bySplit = new Map();
  rows.forEach((r, i) => {
    if (!bySplit.has(r.split)) bySplit.set(r.split, []);
    bySplit.get(r.split).push(i);
  });
  const clips = new Array(rows.length);
  for (const [split, list] of bySplit) {
    const index = JSON.parse(fs.readFileSync(path.join(featsDir, `${split}.index.json`), "utf8"));
    // Resolve the whole split before selecting, so that the k-th occurrence of an id stays the same clip.
    const entries = resolveIndexEntries(list.map((i) => rows[i]), index, { split, offsets: offsets && list.map((i) => offsets[i]) });
    const u8Path = path.join(featsDir, `${split}.mel.u8`);
    const isU8 = fs.existsSync(u8Path);
    const buf = fs.readFileSync(isU8 ? u8Path : path.join(featsDir, `${split}.mel.f16`));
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
  const sp = {};
  for (const [s, [e, w]] of [...byS.entries()].sort()) sp[s] = Number((100 * e / Math.max(1, w)).toFixed(3));
  const vals = Object.values(sp);
  return {
    macro_wer_pct: Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(3)),
    micro_wer_pct: Number((100 * te / Math.max(1, tw)).toFixed(3)),
    errors: te, words: tw, by_split: sp,
  };
}
