// Shared deterministic helpers for French reader/SIMD/N-best Node tests and benchmarks.

const ORDER = [
  "enc.weight", "enc.bias", "out.weight", "out.bias", "flag.weight",
  "emb.weight", "ctx.weight", "ctx.bias", "dec.weight", "dec.bias",
];

export function makeZeroHead(V = 256, D = 160, J = 192, P = 128, k = 2, groups = 32) {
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
  const meta = { k, groups, no_sound_score: 0.0, row_size: D, tensors };
  return { meta, buffer };
}

// Build a valid ECOCTX01 binary table directly in JS for self-contained Node tests.
export function buildMiniContextBin({ words, pairs = [], leaves = [], triples = [], wordBack = {}, bosWord = "<s>" }) {
  const enc = new TextEncoder();
  const entries = [...words.map((w) => w.normalize("NFC")), bosWord];
  entries.sort((a, b) => {
    const ba = enc.encode(a), bb = enc.encode(b);
    for (let i = 0; i < ba.length && i < bb.length; i++) if (ba[i] !== bb[i]) return ba[i] - bb[i];
    return ba.length - bb.length;
  });
  const V = entries.length;
  const idOf = new Map(entries.map((w, i) => [w, i]));
  const bos = idOf.get(bosWord);
  const scale = 16, bias = 128;
  const encByte = (units) => Math.max(0, Math.min(255, Math.round(units) + bias));

  const encoded = entries.map((w) => enc.encode(w));
  const wordEnd = new Uint32Array(V);
  let textLen = 0;
  for (let i = 0; i < V; i++) {
    textLen += encoded[i].length;
    wordEnd[i] = textLen;
  }
  const text = new Uint8Array(textLen);
  let pos = 0;
  for (const b of encoded) {
    text.set(b, pos);
    pos += b.length;
  }

  const normPairs = pairs
    .map(([a, b, sc, bo]) => ({ a: idOf.get(a), b: idOf.get(b), sc, bo }))
    .sort((x, y) => x.a - y.a || x.b - y.b);
  const pairIndex = new Map(normPairs.map((p, i) => [`${p.a}:${p.b}`, i]));

  const normLeaves = leaves
    .map(([a, b, sc]) => ({ a: idOf.get(a), b: idOf.get(b), sc }))
    .sort((x, y) => x.a - y.a || x.b - y.b);

  const normTriples = triples
    .map(([a, b, c, sc]) => ({ p: pairIndex.get(`${idOf.get(a)}:${idOf.get(b)}`), c: idOf.get(c), sc }))
    .sort((x, y) => x.p - y.p || x.c - y.c);

  const A = normPairs.length, L = normLeaves.length, T = normTriples.length;
  const pairFirst = new Uint32Array(V + 1);
  for (const p of normPairs) pairFirst[p.a + 1]++;
  for (let i = 1; i <= V; i++) pairFirst[i] += pairFirst[i - 1];

  const leafFirst = new Uint32Array(V + 1);
  for (const l of normLeaves) leafFirst[l.a + 1]++;
  for (let i = 1; i <= V; i++) leafFirst[i] += leafFirst[i - 1];

  const wordBackArr = new Uint8Array(V);
  for (let i = 0; i < V; i++) wordBackArr[i] = encByte(wordBack[entries[i]] ?? -2);

  const pairWord = new Uint16Array(A);
  const pairScore = new Uint8Array(A);
  const pairBack = new Uint8Array(A);
  normPairs.forEach((p, i) => {
    pairWord[i] = p.b;
    pairScore[i] = encByte(p.sc);
    pairBack[i] = encByte(p.bo);
  });

  const tripleFirst = new Uint32Array(A + 1);
  for (const t of normTriples) tripleFirst[t.p + 1]++;
  for (let i = 1; i <= A; i++) tripleFirst[i] += tripleFirst[i - 1];

  const leafWord = new Uint16Array(L);
  const leafScore = new Uint8Array(L);
  normLeaves.forEach((l, i) => {
    leafWord[i] = l.b;
    leafScore[i] = encByte(l.sc);
  });

  const tripleWord = new Uint16Array(T);
  const tripleScore = new Uint8Array(T);
  normTriples.forEach((t, i) => {
    tripleWord[i] = t.c;
    tripleScore[i] = encByte(t.sc);
  });

  const sections = [
    new Uint8Array(wordEnd.buffer),
    text,
    new Uint8Array(pairFirst.buffer),
    new Uint8Array(leafFirst.buffer),
    wordBackArr,
    new Uint8Array(pairWord.buffer),
    pairScore,
    pairBack,
    new Uint8Array(tripleFirst.buffer),
    new Uint8Array(leafWord.buffer),
    leafScore,
    new Uint8Array(tripleWord.buffer),
    tripleScore,
  ];
  const HEADER = 128;
  const offsets = [];
  let at = HEADER;
  for (const s of sections) {
    at += (4 - (at % 4)) % 4;
    offsets.push(at);
    at += s.byteLength;
  }
  const total = at + ((4 - (at % 4)) % 4);
  const buf = new ArrayBuffer(total);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);
  const magic = "ECOCTX01";
  for (let i = 0; i < 8; i++) view.setUint8(i, magic.charCodeAt(i));
  const hdr = [1, V, A, L, T, bos, scale, bias, ...offsets, textLen, total];
  hdr.forEach((v, i) => view.setUint32(8 + 4 * i, v, true));
  sections.forEach((s, i) => bytes.set(s, offsets[i]));
  return { buffer: buf, idOf, bos };
}
