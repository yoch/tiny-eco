// A small random Bi-GRU in the product's binary format (`ECOHBG01`), identical on every machine for a given seed.
// It makes no sense linguistically: it exists to check the numerics of the JS and WASM kernels without private weights.

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const HOMOPHONES = ["a", "à", "et", "est", "son", "sont", "ces", "ses", "c'est", "s'est", "ou", "où", "on", "ont", "la", "là", "l'a", "ce", "se"];
const OTHERS = ["il", "elle", "le", "chat", "dort", "temps", "parlé", "parler", "parlée", "grande", "grandes", "départ", "pour", "maison", "jardin", "enfants"];

export function syntheticBigru({ seed = 7, hidden = 96, wordDim = 48, sufDim = 24, morphDim = 8, proj = 64, mlp = 128, fillers = 160 } = {}) {
  const rnd = mulberry32(seed);
  const filler = Array.from({ length: fillers }, (_, i) => `mot${i}`);
  const words = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", ...HOMOPHONES, ...OTHERS, ...filler];
  const suffixes = ["", "s", "e", "é", "er", "ée", "es", "nt", "t", "a", "n"];
  // `absent` words have a count but no table entry; words of `unknown` have neither.
  const absent = ["présent", "présents", "cours", "court"];
  const counts = new Map([...HOMOPHONES, ...OTHERS, ...filler, ...absent].map((w, i) => [w, 5000 - 23 * i > 40 ? 5000 - 23 * i : 41 + i]));
  const dIn = wordDim + sufDim + morphDim;
  const cfg = { num_words: words.length, num_suffixes: suffixes.length, word_dim: wordDim, suf_dim: sufDim, morph_dim: morphDim, hidden_dim: hidden, num_layers: 2, proj_dim: proj, ctx_mlp_dim: mlp };
  const spec = [
    ["emb_word.weight", [words.length, wordDim], 1], ["emb_suf.weight", [suffixes.length, sufDim], 1],
    ["morph_proj.weight", [morphDim, 16], 0.5], ["morph_proj.bias", [morphDim], 0.1],
    ["ctx_fc1.weight", [mlp, 2 * hidden], 0.3], ["ctx_fc1.bias", [mlp], 0.1],
    ["ctx_fc2.weight", [proj, mlp], 0.4], ["ctx_fc2.bias", [proj], 0.1],
    ["cand_proj.weight", [proj, dIn], 0.3], ["cand_proj.bias", [proj], 0.1],
    ["word_bias.weight", [words.length, 1], 0.5], ["suf_bias.weight", [suffixes.length, 1], 0.5], ["log_uni_alpha", [1], 0.3],
  ];
  for (const dir of ["fwd", "bwd"]) {
    for (const [l, width] of [[0, dIn], [1, hidden]]) {
      spec.push([`${dir}_gru.weight_ih_l${l}`, [3 * hidden, width], 0.25], [`${dir}_gru.weight_hh_l${l}`, [3 * hidden, hidden], 0.25]);
      spec.push([`${dir}_gru.bias_ih_l${l}`, [3 * hidden], 0.2], [`${dir}_gru.bias_hh_l${l}`, [3 * hidden], 0.2]);
    }
  }
  const tensors = [], chunks = [];
  let at = 0;
  const push = (typed) => { const b = Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength); chunks.push(b); const off = at; at += b.length; return off; };
  for (const [name, shape, scale] of spec) {
    const size = shape.reduce((a, b) => a * b, 1);
    if (shape.length >= 2 && size >= 64) { // same rule as export_int8_binary
      const q = Int8Array.from({ length: size }, () => Math.round((2 * rnd() - 1) * 127));
      const s = Float32Array.from({ length: shape[0] }, () => scale * (0.5 + rnd()) / 127);
      tensors.push({ name, dtype: "i8_row", shape, q_off: push(q), q_len: q.length, s_off: push(s), s_len: 4 * s.length });
    } else {
      const f = Float32Array.from({ length: size }, () => scale * (2 * rnd() - 1));
      tensors.push({ name, dtype: "f32", shape, off: push(f), len: 4 * f.length });
    }
  }
  const header = JSON.stringify({ cfg, words, suffixes, tensors });
  const head = Buffer.alloc(16);
  head.write("ECOHBG01", 0, "latin1");
  head.writeUInt32LE(1, 8);
  head.writeUInt32LE(Buffer.byteLength(header), 12);
  return { bytes: Buffer.concat([head, Buffer.from(header), ...chunks]), counts, vocabulary: [...counts.keys(), "inconnu", "vibravox"] };
}

/** Random N-best lists that share prefixes and suffixes, like those of a beam. */
export function syntheticNBest(vocabulary, { seed = 1, lists = 60, size = 8 } = {}) {
  const rnd = mulberry32(seed);
  const pick = () => vocabulary[Math.floor(rnd() * vocabulary.length)];
  return Array.from({ length: lists }, (_, k) => {
    const base = Array.from({ length: k === 0 ? 1 : 2 + Math.floor(rnd() * 28) }, pick);
    return Array.from({ length: size }, (_, i) => {
      const w = [...base];
      if (i) w[Math.floor(rnd() * w.length)] = pick();
      if (i > 5 && w.length > 2) w.splice(Math.floor(rnd() * w.length), 1);
      return { text: w.join(" "), score: -10 - 0.3 * i - rnd() };
    });
  });
}
