// Zero-dependency JS + optional WASM SIMD128 runtime for tiny-eco-fr Cloze Homophone Bi-GRU (`ECOHBG01`, <= 0.50 MB INT8).
// Exact mathematical parity with Python `src/tiny_eco/homophone_fr.py`:
//   - Same `frHomophoneKey` precision-audited French homophone equivalence classes
//   - Same 16 deterministic morphological flags + longest-match suffix table (512) + top-2048 word table
//   - Zero-leakage 2-layer causal Forward GRU + 2-layer causal Backward GRU (h=96)
//   - Optimizations (LOT D, bit-exact / <1e-5 parity, all 128 anchors & full N-best preserved):
//       D1: Precompiled contiguous 128-anchor matrix + bias, cached token features, precomputed BOS/EOS GRU states,
//           elimination of unused final step L, reusable scratch buffers, pass-0 Q reuse in guarded resolve.
//       D2: Exact forward-prefix & backward-suffix GRU trie state sharing across N-best hypotheses.
//       D3: Optional WASM SIMD128 kernel (`homophone_bigru.wasm`, ~13 KB) with automatic pure-JS D1+D2 fallback.

const MAGIC = "ECOHBG01";
const PAD_ID = 0;
const UNK_ID = 1;
const BOS_ID = 2;
const EOS_ID = 3;
const NUM_MORPH = 16;

export const EXACT_HOMOPHONE_KEYS = Object.freeze({
  le: "CL_LE", les: "CL_LES",
  de: "CL_DE", des: "CL_DES", dès: "CL_DES", dé: "CL_DE_AC", dés: "CL_DE_AC",
  du: "CL_DU", dû: "CL_DU",
  me: "CL_ME", te: "CL_TE", ne: "CL_NE", je: "CL_JE", que: "CL_QUE",
  un: "CL_UN", une: "CL_UNE", unes: "CL_UNE",
  en: "CL_EN", an: "CL_EN", ans: "CL_EN",
  au: "CL_AU", aux: "CL_AU", eau: "CL_AU", eaux: "CL_AU", haut: "CL_AU", hauts: "CL_AU", o: "CL_AU", oh: "CL_AU",
  a: "H_A", à: "H_A", as: "H_A",
  et: "H_E", est: "H_E", es: "H_E", ai: "H_E", aie: "H_E", aies: "H_E", aient: "H_E", ait: "H_E", ais: "H_E",
  ou: "H_OU", où: "H_OU", août: "H_OU",
  on: "H_ON", ont: "H_ON",
  son: "H_SON", sont: "H_SON", sons: "H_SON",
  se: "H_SE", ce: "H_SE",
  ses: "H_SES", ces: "H_SES", "c'est": "H_SES", "s'est": "H_SES", sais: "H_SES", sait: "H_SES",
  sa: "H_SA", ça: "H_SA", çà: "H_SA",
  la: "H_LA", là: "H_LA", "l'a": "H_LA", "l'as": "H_LA", las: "H_LA",
  ma: "H_MA", "m'a": "H_MA", "m'as": "H_MA",
  ta: "H_TA", "t'a": "H_TA", "t'as": "H_TA", tas: "H_TA",
  ni: "H_NI", "n'y": "H_NI", nid: "H_NI", nids: "H_NI",
  si: "H_SI", "s'y": "H_SI", ci: "H_SI", six: "H_SIX",
  peu: "H_PEU", peux: "H_PEU", peut: "H_PEU",
  tout: "H_TOUT", tous: "H_TOUT", toux: "H_TOUT",
  toute: "H_TOUTE", toutes: "H_TOUTE",
  leur: "H_LEUR", leurs: "H_LEUR",
  sans: "H_SANS", cent: "H_SANS", cents: "H_SANS", sens: "H_SANS", sent: "H_SANS", "s'en": "H_SANS", sang: "H_SANS",
  dans: "H_DANS", "d'en": "H_DANS", dent: "H_DANS", dents: "H_DANS",
  quand: "H_QUAND", quant: "H_QUAND", "qu'en": "H_QUAND", camp: "H_QUAND", camps: "H_QUAND",
  quel: "H_QUEL", quelle: "H_QUEL", quels: "H_QUEL", quelles: "H_QUEL", "qu'elle": "H_QUEL", "qu'elles": "H_QUEL",
  mais: "H_MAIS", mes: "H_MAIS", met: "H_MAIS", mets: "H_MAIS", "m'est": "H_MAIS", mai: "H_MAIS",
  tes: "H_TES", "t'es": "H_TES", "t'est": "H_TES", tais: "H_TES", tait: "H_TES",
  dont: "H_DONT", don: "H_DONT", dons: "H_DONT", donc: "CL_DONC",
  plus: "H_PLUS", plu: "H_PLUS",
  tant: "H_TANT", temps: "H_TANT", tend: "H_TANT", tends: "H_TANT", "t'en": "H_TANT",
  vers: "H_VERS", verre: "H_VERS", verres: "H_VERS", vert: "H_VERS", verts: "H_VERS", ver: "H_VERS",
  fois: "H_FOIS", foi: "H_FOIS", foie: "H_FOIS",
  voix: "H_VOIX", voie: "H_VOIX", voies: "H_VOIX", voit: "H_VOIX", vois: "H_VOIX",
  mer: "H_MER", mers: "H_MER", mère: "H_MER", mères: "H_MER", maire: "H_MER", maires: "H_MER",
  compte: "H_COMPTE", comptes: "H_COMPTE", comptent: "H_COMPTE", conte: "H_COMPTE", contes: "H_COMPTE", comte: "H_COMPTE", comtes: "H_COMPTE",
  court: "H_COUR", courts: "H_COUR", cour: "H_COUR", cours: "H_COUR", courent: "H_COUR",
  point: "H_POINT", points: "H_POINT", poing: "H_POINT", poings: "H_POINT",
  fin: "H_FIN", fins: "H_FIN", faim: "H_FIN",
  fait: "H_FAIT", faits: "H_FAIT", fais: "H_FAIT",
  faite: "H_FAITE", faites: "H_FAITE", fête: "H_FAITE", fêtes: "H_FAITE",
  sûr: "H_SUR", sur: "H_SUR", sûrs: "H_SUR", sûre: "H_SUR", sûres: "H_SUR",
  mur: "H_MUR", murs: "H_MUR", mûr: "H_MUR", mûrs: "H_MUR", mûre: "H_MUR", mûres: "H_MUR",
  près: "H_PRES", prêt: "H_PRES", prêts: "H_PRES",
  prête: "H_PRETE", prêtes: "H_PRETE", prêtent: "H_PRETE",
  très: "H_TRES", trait: "H_TRES", traits: "H_TRES",
  ceux: "CL_CEUX", eux: "CL_EUX", deux: "CL_DEUX",
  mon: "H_MON", mont: "H_MON", monts: "H_MON", "m'ont": "H_MON",
  ton: "H_TON", tons: "H_TON", "t'ont": "H_TON", thon: "H_TON",
  non: "H_NON", nom: "H_NON", noms: "H_NON",
  moi: "H_MOI", mois: "H_MOI",
  toi: "H_TOI", toit: "H_TOI", toits: "H_TOI",
  soi: "H_SOI", soit: "H_SOI", sois: "H_SOI", soie: "H_SOI", soient: "H_SOI",
  quoi: "CL_QUOI",
  oui: "H_OUI", ouï: "H_OUI", ouïe: "H_OUI",
  pas: "CL_PAS", par: "H_PAR", part: "H_PAR", parts: "H_PAR", pars: "H_PAR",
  pour: "CL_POUR", nous: "CL_NOUS", vous: "CL_VOUS", nos: "CL_NOS", vos: "CL_VOS",
  auquel: "CL_AUQUEL", auxquels: "CL_AUQUEL", auxquelles: "CL_AUQUEL",
  duquel: "CL_DUQUEL", desquels: "CL_DESQUEL", desquelles: "CL_DESQUEL",
  y: "CL_Y", il: "H_IL", ils: "H_IL", elle: "H_ELLE", elles: "H_ELLE",
  qui: "CL_QUI", "qu'il": "H_QUIL", "qu'ils": "H_QUIL",
  "qu'on": "H_QUON", "qu'ont": "H_QUON",
  "c'était": "H_CETAIT", "s'était": "H_CETAIT", "c'étaient": "H_CETAIT", "s'étaient": "H_CETAIT",
  "n'est": "H_NEST", naît: "H_NEST", nais: "H_NEST",
  "d'un": "CL_DUN", "d'une": "CL_DUNE", "l'un": "CL_LUN", "l'une": "CL_LUNE",
  bon: "H_BON", bons: "H_BON", bond: "H_BON", bonds: "H_BON",
  bonne: "H_BONNE", bonnes: "H_BONNE",
});

const ELIDED_HEADS = new Set(["l", "d", "n", "s", "c", "j", "m", "t", "qu"]);

export function frHomophoneKey(word) {
  let w = String(word ?? "").normalize("NFC").toLowerCase().trim();
  if (!w) return "";
  w = w.replaceAll("’", "'");
  if (Object.prototype.hasOwnProperty.call(EXACT_HOMOPHONE_KEYS, w)) return EXACT_HOMOPHONE_KEYS[w];
  const noHyphen = w.replaceAll("-", "");
  if (Object.prototype.hasOwnProperty.call(EXACT_HOMOPHONE_KEYS, noHyphen)) return EXACT_HOMOPHONE_KEYS[noHyphen];

  let prefix = "";
  const ap = noHyphen.indexOf("'");
  if (ap > 0) {
    const head = noHyphen.slice(0, ap);
    const tail = noHyphen.slice(ap + 1);
    if (ELIDED_HEADS.has(head) && tail) {
      prefix = head.toUpperCase() + "'";
      w = tail;
    } else {
      w = noHyphen.replaceAll("'", "");
    }
  } else {
    w = noHyphen;
  }
  if (w.length <= 2) return prefix + w.toUpperCase();

  w = w.replace(/ge(?=[aouàâô])/g, "J");
  w = w.replace(/g(?=[eiéèêëy])/g, "J");
  w = w.replace(/c(?=[eiéèêëy])/g, "S");

  w = w.replace(/(?:erait|eraient|erais)$/, "ERE");
  w = w.replace(/(?:aient|ais|ait)$/, "E");
  w = w.replace(/(?:ées|ée|és|é|er|ez|ai)$/, "E");
  if (w.length > 4 && w.endsWith("ent") && !w.endsWith("ment")) w = w.slice(0, -2);
  w = w.replace(/eaux?$/, "O");
  w = w.replace(/aux?$/, "O");

  const reps = [
    [/eau/g, "O"], [/au/g, "O"], [/ou/g, "U"], [/où/g, "U"], [/oû/g, "U"],
    [/oeu/g, "EU"], [/œu/g, "EU"], [/eu/g, "EU"], [/œ/g, "EU"],
    [/oin(?![aeiouyéèêëàâîïôûù])/g, "W4"],
    [/ien(?![aeiouyéèêëàâîïôûùn])/g, "I3"],
    [/ain(?![aeiouyéèêëàâîïôûùn])/g, "3"],
    [/ein(?![aeiouyéèêëàâîïôûùn])/g, "3"],
    [/aim(?![aeiouyéèêëàâîïôûùm])/g, "3"],
    [/eim(?![aeiouyéèêëàâîïôûùm])/g, "3"],
    [/tion/g, "SI2"], [/sion/g, "SI2"],
    [/ch/g, "SH"], [/ph/g, "F"], [/qu/g, "K"], [/gu(?=[eiéèêëy])/g, "G"], [/gn/g, "NY"],
    [/ç/g, "S"], [/c/g, "K"], [/k/g, "K"], [/x/g, "KS"],
    [/(?<=[aeiouyéèêëàâîïôûù])s(?=[aeiouyéèêëàâîïôûù])/g, "Z"],
    [/ss/g, "S"],
    [/an(?![aeiouyéèêëàâîïôûùn])/g, "1"], [/am(?![aeiouyéèêëàâîïôûùm])/g, "1"],
    [/en(?![aeiouyéèêëàâîïôûùn])/g, "1"], [/em(?![aeiouyéèêëàâîïôûùm])/g, "1"],
    [/on(?![aeiouyéèêëàâîïôûùn])/g, "2"], [/om(?![aeiouyéèêëàâîïôûùm])/g, "2"],
    [/in(?![aeiouyéèêëàâîïôûùn])/g, "3"], [/im(?![aeiouyéèêëàâîïôûùm])/g, "3"],
    [/un(?![aeiouyéèêëàâîïôûùn])/g, "3"], [/yn(?![aeiouyéèêëàâîïôûùm])/g, "3"],
    [/h/g, ""],
    [/[éèêë]/g, "E"], [/[àâä]/g, "A"], [/[îïy]/g, "I"], [/[ôö]/g, "O"], [/[ùûü]/g, "Y"],
  ];
  for (const [pat, rep] of reps) w = w.replace(pat, rep);

  if (w.length >= 3) {
    if (w.endsWith("es") && w.length >= 4) w = w.slice(0, -2);
    else if (w.endsWith("e") && w.length >= 4) w = w.slice(0, -1);
    else w = w.replace(/[sxtpdgz]+$/, "");
  }
  w = w.replace(/([a-zA-Z])\1+/g, "$1");
  return prefix + w.toUpperCase();
}

export function extractMorphFlags(word, out, offset = 0) {
  const w = word.toLowerCase();
  const n = w.length;
  out[offset + 0] = w.endsWith("s") ? 1 : 0;
  out[offset + 1] = w.endsWith("x") ? 1 : 0;
  out[offset + 2] = w.endsWith("ent") ? 1 : 0;
  out[offset + 3] = w.endsWith("e") ? 1 : 0;
  out[offset + 4] = w.endsWith("es") ? 1 : 0;
  out[offset + 5] = w.endsWith("ée") ? 1 : 0;
  out[offset + 6] = w.endsWith("ées") ? 1 : 0;
  out[offset + 7] = w.endsWith("er") ? 1 : 0;
  out[offset + 8] = w.endsWith("ez") ? 1 : 0;
  out[offset + 9] = w.endsWith("é") ? 1 : 0;
  out[offset + 10] = w.endsWith("és") ? 1 : 0;
  out[offset + 11] = (w.endsWith("ais") || w.endsWith("ait")) ? 1 : 0;
  out[offset + 12] = w.endsWith("aient") ? 1 : 0;
  out[offset + 13] = w.includes("'") ? 1 : 0;
  out[offset + 14] = n <= 3 ? 1 : 0;
  out[offset + 15] = n >= 7 ? 1 : 0;
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

function dequantRowI8(bytes, qOff, qLen, sOff, rows, cols) {
  const out = new Float32Array(rows * cols);
  const q = new Int8Array(bytes.buffer, bytes.byteOffset + qOff, qLen);
  const dv = new DataView(bytes.buffer, bytes.byteOffset + sOff, rows * 4);
  for (let r = 0; r < rows; r++) {
    const s = dv.getFloat32(r * 4, true);
    const base = r * cols;
    for (let c = 0; c < cols; c++) out[base + c] = q[base + c] * s;
  }
  return out;
}

function readF32(bytes, off, len) {
  const n = len >> 2;
  const out = new Float32Array(n);
  const dv = new DataView(bytes.buffer, bytes.byteOffset + off, len);
  for (let i = 0; i < n; i++) out[i] = dv.getFloat32(i * 4, true);
  return out;
}

// 4-row blocked matvec in JS (rows & cols divisible by 4, with scalar tail fallback)
function matvecAddBiasJs(W, x, xOff, bias, out, rows, cols) {
  let r = 0;
  const r4 = rows & ~3;
  const c4 = cols & ~3;
  for (; r < r4; r += 4) {
    let s0 = bias[r], s1 = bias[r + 1], s2 = bias[r + 2], s3 = bias[r + 3];
    let b0 = r * cols, b1 = b0 + cols, b2 = b1 + cols, b3 = b2 + cols;
    let c = 0;
    for (; c < c4; c += 4) {
      const x0 = x[xOff + c], x1 = x[xOff + c + 1], x2 = x[xOff + c + 2], x3 = x[xOff + c + 3];
      s0 += W[b0 + c] * x0 + W[b0 + c + 1] * x1 + W[b0 + c + 2] * x2 + W[b0 + c + 3] * x3;
      s1 += W[b1 + c] * x0 + W[b1 + c + 1] * x1 + W[b1 + c + 2] * x2 + W[b1 + c + 3] * x3;
      s2 += W[b2 + c] * x0 + W[b2 + c + 1] * x1 + W[b2 + c + 2] * x2 + W[b2 + c + 3] * x3;
      s3 += W[b3 + c] * x0 + W[b3 + c + 1] * x1 + W[b3 + c + 2] * x2 + W[b3 + c + 3] * x3;
    }
    for (; c < cols; c++) {
      const xv = x[xOff + c];
      s0 += W[b0 + c] * xv;
      s1 += W[b1 + c] * xv;
      s2 += W[b2 + c] * xv;
      s3 += W[b3 + c] * xv;
    }
    out[r] = s0;
    out[r + 1] = s1;
    out[r + 2] = s2;
    out[r + 3] = s3;
  }
  for (; r < rows; r++) {
    let s = bias[r];
    const base = r * cols;
    for (let c = 0; c < cols; c++) s += W[base + c] * x[xOff + c];
    out[r] = s;
  }
}

function gruStepJs(x, xOff, dIn, hPrev, hPrevOff, hOut, hOutOff, H, wIH, wHH, bIH, bHH, gatesI, gatesH) {
  const H3 = 3 * H;
  matvecAddBiasJs(wIH, x, xOff, bIH, gatesI, H3, dIn);
  matvecAddBiasJs(wHH, hPrev, hPrevOff, bHH, gatesH, H3, H);
  for (let j = 0; j < H; j++) {
    const r = sigmoid(gatesI[j] + gatesH[j]);
    const z = sigmoid(gatesI[H + j] + gatesH[H + j]);
    const n = Math.tanh(gatesI[2 * H + j] + r * gatesH[2 * H + j]);
    hOut[hOutOff + j] = (1 - z) * n + z * hPrev[hPrevOff + j];
  }
}

export class HomophoneBiGRU {
  constructor(binaryBuffer, lexCounts = null) {
    const bytes = binaryBuffer instanceof Uint8Array
      ? binaryBuffer
      : new Uint8Array(binaryBuffer instanceof ArrayBuffer ? binaryBuffer : binaryBuffer.buffer);
    const magic = new TextDecoder().decode(bytes.subarray(0, 8));
    if (magic !== MAGIC) throw new Error(`Invalid HomophoneBiGRU magic: ${magic}`);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const ver = dv.getUint32(8, true);
    const hdrLen = dv.getUint32(12, true);
    if (ver !== 1) throw new Error(`Unsupported HomophoneBiGRU version: ${ver}`);
    const hdr = JSON.parse(new TextDecoder().decode(bytes.subarray(16, 16 + hdrLen)));
    const payload = bytes.subarray(16 + hdrLen);

    this.cfg = hdr.cfg;
    this.wordsTable = hdr.words;
    this.suffixTable = hdr.suffixes;
    this.wordToId = new Map(this.wordsTable.map((w, i) => [w, i]));
    this.sufToId = new Map(this.suffixTable.map((s, i) => [s, i]));

    this.t = {};
    for (const td of hdr.tensors) {
      if (td.dtype === "i8_row") {
        const rows = td.shape[0];
        const cols = td.shape.slice(1).reduce((a, b) => a * b, 1);
        this.t[td.name] = dequantRowI8(payload, td.q_off, td.q_len, td.s_off, rows, cols);
      } else {
        this.t[td.name] = readF32(payload, td.off, td.len);
      }
    }
    this.dIn = this.cfg.word_dim + this.cfg.suf_dim + this.cfg.morph_dim;
    this.alpha = this.t["log_uni_alpha"][0];

    // Anchor words (top-128 words) for general cloze scoring
    this._anchorWords = this.wordsTable.slice(4, 132);
    this._morphTmp = new Float32Array(NUM_MORPH);
    this._featTmp = new Float32Array(this.dIn);
    this._zeroMorph = new Float32Array(NUM_MORPH);
    this._candProjCache = new Map();
    this._tokFeatCache = new Map();

    // D1: Reusable scratch buffers (zero steady-state TypedArray allocations)
    const H = this.cfg.hidden_dim;
    const M = this.cfg.ctx_mlp_dim;
    const P = this.cfg.proj_dim;
    this._gatesI = new Float32Array(3 * H);
    this._gatesH = new Float32Array(3 * H);
    this._zeroH = new Float32Array(H);
    this._ctxIn = new Float32Array(2 * H);
    this._hid = new Float32Array(M);
    this._ancScores = new Float64Array(this._anchorWords.length);
    this._homScores = new Float64Array(32);

    // Precompute BOS/EOS input features and step-0 forward/backward GRU hidden states ONCE!
    this._bosFeat = new Float32Array(this.dIn);
    this._eosFeat = new Float32Array(this.dIn);
    this._writeTokenFeat(BOS_ID, 0, this._zeroMorph, this._bosFeat, 0);
    this._writeTokenFeat(EOS_ID, 0, this._zeroMorph, this._eosFeat, 0);

    this._bosF0 = new Float32Array(H);
    this._bosF1 = new Float32Array(H);
    this._eosB0 = new Float32Array(H);
    this._eosB1 = new Float32Array(H);
    gruStepJs(this._bosFeat, 0, this.dIn, this._zeroH, 0, this._bosF0, 0, H,
      this.t["fwd_gru.weight_ih_l0"], this.t["fwd_gru.weight_hh_l0"], this.t["fwd_gru.bias_ih_l0"], this.t["fwd_gru.bias_hh_l0"],
      this._gatesI, this._gatesH);
    gruStepJs(this._bosF0, 0, H, this._zeroH, 0, this._bosF1, 0, H,
      this.t["fwd_gru.weight_ih_l1"], this.t["fwd_gru.weight_hh_l1"], this.t["fwd_gru.bias_ih_l1"], this.t["fwd_gru.bias_hh_l1"],
      this._gatesI, this._gatesH);
    gruStepJs(this._eosFeat, 0, this.dIn, this._zeroH, 0, this._eosB0, 0, H,
      this.t["bwd_gru.weight_ih_l0"], this.t["bwd_gru.weight_hh_l0"], this.t["bwd_gru.bias_ih_l0"], this.t["bwd_gru.bias_hh_l0"],
      this._gatesI, this._gatesH);
    gruStepJs(this._eosB0, 0, H, this._zeroH, 0, this._eosB1, 0, H,
      this.t["bwd_gru.weight_ih_l1"], this.t["bwd_gru.weight_hh_l1"], this.t["bwd_gru.bias_ih_l1"], this.t["bwd_gru.bias_hh_l1"],
      this._gatesI, this._gatesH);

    // Reusable sequence & trie pools for JS D1/D2
    this._seqCap = 0;
    this._f0Buf = null; this._f1Buf = null; this._b0Buf = null; this._b1Buf = null; this._qBuf = null;
    this._ensureSeqCap(64);

    this._trieCap = 0;
    this._fwdPoolH0 = null; this._fwdPoolH1 = null; this._fwdChildren = [];
    this._bwdPoolH0 = null; this._bwdPoolH1 = null; this._bwdChildren = [];
    this._ensureTrieCap(256);

    // Precompiled contiguous 128-anchor matrix + bias
    this._anchorMat = new Float32Array(this._anchorWords.length * P);
    this._anchorBias = new Float32Array(this._anchorWords.length);

    // Optional WASM SIMD128 backend
    this._wasm = null;
    this.stats = {
      fwdStepsComputed: 0,
      fwdStepsShared: 0,
      bwdStepsComputed: 0,
      bwdStepsShared: 0,
      wasmCalls: 0,
      jsFallbackCalls: 0,
    };

    // Optional homophone classes & log-unigram map (can be attached via attachLexicon)
    this.lexLogUni = new Map();
    this.lexCounts = new Map();
    this.classes = new Map();
    this.wordToKey = new Map();
    if (lexCounts) {
      this.attachLexicon(lexCounts);
    } else {
      this._rebuildAnchorMatrix();
    }
  }

  _ensureSeqCap(L) {
    if (L <= this._seqCap) return;
    const cap = Math.max(L, this._seqCap * 2, 64);
    const H = this.cfg.hidden_dim;
    const P = this.cfg.proj_dim;
    this._seqCap = cap;
    this._f0Buf = new Float32Array(cap * H);
    this._f1Buf = new Float32Array(cap * H);
    this._b0Buf = new Float32Array(cap * H);
    this._b1Buf = new Float32Array(cap * H);
    this._qBuf = new Float32Array(cap * P);
  }

  _ensureTrieCap(n) {
    if (n <= this._trieCap) return;
    const cap = Math.max(n, this._trieCap * 2, 256);
    const H = this.cfg.hidden_dim;
    const oldF0 = this._fwdPoolH0, oldF1 = this._fwdPoolH1;
    const oldB0 = this._bwdPoolH0, oldB1 = this._bwdPoolH1;
    this._fwdPoolH0 = new Float32Array(cap * H);
    this._fwdPoolH1 = new Float32Array(cap * H);
    this._bwdPoolH0 = new Float32Array(cap * H);
    this._bwdPoolH1 = new Float32Array(cap * H);
    if (oldF0) {
      this._fwdPoolH0.set(oldF0);
      this._fwdPoolH1.set(oldF1);
      this._bwdPoolH0.set(oldB0);
      this._bwdPoolH1.set(oldB1);
    }
    while (this._fwdChildren.length < cap) {
      this._fwdChildren.push(new Map());
      this._bwdChildren.push(new Map());
    }
    this._trieCap = cap;
  }

  _rebuildAnchorMatrix() {
    const P = this.cfg.proj_dim;
    const anc = this._anchorWords;
    for (let a = 0; a < anc.length; a++) {
      const { vec, bias } = this._candRep(anc[a]);
      this._anchorMat.set(vec, a * P);
      this._anchorBias[a] = bias;
    }
    this._syncWasmAnchors();
  }

  _syncWasmAnchors() {
    if (!this._wasm) return;
    const { ex, mem } = this._wasm;
    new Float32Array(mem.buffer, ex.ptr_anc_w(), this._anchorMat.length).set(this._anchorMat);
    new Float32Array(mem.buffer, ex.ptr_anc_b(), this._anchorBias.length).set(this._anchorBias);
  }

  /**
   * Attach compiled WASM SIMD128 kernel (`homophone_bigru.wasm` Module or ArrayBuffer/Uint8Array).
   * Returns true if active, false if dimensions are incompatible (gracefully keeps JS D1+D2 fallback).
   */
  attachWasm(wasmModuleOrBytes, { maxNodes = 1024, maxLen = 256 } = {}) {
    const mod = wasmModuleOrBytes instanceof WebAssembly.Module
      ? wasmModuleOrBytes
      : new WebAssembly.Module(wasmModuleOrBytes);
    const inst = new WebAssembly.Instance(mod, {});
    const ex = inst.exports;
    if (typeof ex.abi_version !== "function" || ex.abi_version() !== 1) {
      throw new Error(`Unsupported homophone_bigru.wasm ABI: ${ex.abi_version?.()}`);
    }
    const ok = ex.init_model(
      this.dIn,
      this.cfg.hidden_dim,
      this.cfg.ctx_mlp_dim,
      this.cfg.proj_dim,
      this._anchorWords.length,
      maxNodes,
      maxLen
    );
    if (!ok) return false;
    const mem = ex.memory;
    const copy = (ptrFn, arr) => new Float32Array(mem.buffer, ex[ptrFn](), arr.length).set(arr);
    copy("ptr_fwd_wih0", this.t["fwd_gru.weight_ih_l0"]);
    copy("ptr_fwd_whh0", this.t["fwd_gru.weight_hh_l0"]);
    copy("ptr_fwd_bih0", this.t["fwd_gru.bias_ih_l0"]);
    copy("ptr_fwd_bhh0", this.t["fwd_gru.bias_hh_l0"]);
    copy("ptr_fwd_wih1", this.t["fwd_gru.weight_ih_l1"]);
    copy("ptr_fwd_whh1", this.t["fwd_gru.weight_hh_l1"]);
    copy("ptr_fwd_bih1", this.t["fwd_gru.bias_ih_l1"]);
    copy("ptr_fwd_bhh1", this.t["fwd_gru.bias_hh_l1"]);
    copy("ptr_bwd_wih0", this.t["bwd_gru.weight_ih_l0"]);
    copy("ptr_bwd_whh0", this.t["bwd_gru.weight_hh_l0"]);
    copy("ptr_bwd_bih0", this.t["bwd_gru.bias_ih_l0"]);
    copy("ptr_bwd_bhh0", this.t["bwd_gru.bias_hh_l0"]);
    copy("ptr_bwd_wih1", this.t["bwd_gru.weight_ih_l1"]);
    copy("ptr_bwd_whh1", this.t["bwd_gru.weight_hh_l1"]);
    copy("ptr_bwd_bih1", this.t["bwd_gru.bias_ih_l1"]);
    copy("ptr_bwd_bhh1", this.t["bwd_gru.bias_hh_l1"]);
    copy("ptr_fc1_w", this.t["ctx_fc1.weight"]);
    copy("ptr_fc1_b", this.t["ctx_fc1.bias"]);
    copy("ptr_fc2_w", this.t["ctx_fc2.weight"]);
    copy("ptr_fc2_b", this.t["ctx_fc2.bias"]);
    this._wasm = {
      ex,
      mem,
      maxNodes: ex.get_max_nodes(),
      maxLen: ex.get_max_len(),
      xPtr: ex.ptr_x(),
      fSlotsPtr: ex.ptr_f_slots(),
      bSlotsPtr: ex.ptr_b_slots(),
      ownVecPtr: ex.ptr_own_vec(),
      ownBiasPtr: ex.ptr_own_bias(),
      qOutPtr: ex.ptr_q_out(),
    };
    this._syncWasmAnchors();
    // Precompute BOS -> fwd slot 0, EOS -> bwd slot 0 once in WASM linear memory!
    new Float32Array(mem.buffer, this._wasm.xPtr, this.dIn).set(this._bosFeat);
    ex.trie_step(0, -1, 0);
    new Float32Array(mem.buffer, this._wasm.xPtr, this.dIn).set(this._eosFeat);
    ex.trie_step(1, -1, 0);
    return true;
  }

  get wasmActive() {
    return this._wasm !== null;
  }

  attachLexicon(lexCountsObj, { minClassCount = 40, maxClassSize = 12 } = {}) {
    const entries = lexCountsObj instanceof Map ? Array.from(lexCountsObj.entries()) : Object.entries(lexCountsObj);
    let total = 0;
    for (const [, c] of entries) total += c;
    this.lexCounts.clear();
    this.lexLogUni.clear();
    this.classes.clear();
    this.wordToKey.clear();
    const grouped = new Map();
    for (const [w, c] of entries) {
      this.lexCounts.set(w, c);
      this.lexLogUni.set(w, Math.log(Math.max(c, 1) / Math.max(total, 1)));
      const inExact = Object.prototype.hasOwnProperty.call(EXACT_HOMOPHONE_KEYS, w);
      if (c < minClassCount && !inExact) continue;
      if (inExact && c < 5) continue;
      const k = frHomophoneKey(w);
      if (!k) continue;
      let arr = grouped.get(k);
      if (!arr) { arr = []; grouped.set(k, arr); }
      arr.push([w, c]);
    }
    for (const [k, items] of grouped.entries()) {
      if (items.length < 2) continue;
      items.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
      const cands = items.slice(0, maxClassSize).map((x) => x[0]);
      if (cands.length >= 2) {
        this.classes.set(k, cands);
        for (const w of cands) this.wordToKey.set(w, k);
      }
    }
    this._candProjCache.clear();
    this._rebuildAnchorMatrix();
  }

  _lookupSuf(word) {
    const n = word.length;
    for (let k = 5; k >= 1; k--) {
      if (n >= k) {
        const sid = this.sufToId.get(word.slice(n - k));
        if (sid !== undefined) return sid;
      }
    }
    return 0;
  }

  _writeTokenFeat(wid, sid, morph, out, off) {
    const { word_dim: WD, suf_dim: SD, morph_dim: MD } = this.cfg;
    const ew = this.t["emb_word.weight"];
    const es = this.t["emb_suf.weight"];
    const mpW = this.t["morph_proj.weight"];
    const mpB = this.t["morph_proj.bias"];
    for (let i = 0; i < WD; i++) out[off + i] = ew[wid * WD + i];
    for (let i = 0; i < SD; i++) out[off + WD + i] = es[sid * SD + i];
    for (let i = 0; i < MD; i++) {
      let s = mpB[i];
      const base = i * NUM_MORPH;
      for (let m = 0; m < NUM_MORPH; m++) s += mpW[base + m] * morph[m];
      out[off + WD + SD + i] = Math.tanh(s);
    }
  }

  _tokenFeat(word) {
    let f = this._tokFeatCache.get(word);
    if (f) return f;
    const wid = this.wordToId.get(word) ?? UNK_ID;
    const sid = this._lookupSuf(word);
    extractMorphFlags(word, this._morphTmp, 0);
    f = new Float32Array(this.dIn);
    this._writeTokenFeat(wid, sid, this._morphTmp, f, 0);
    if (this._tokFeatCache.size < 20000) this._tokFeatCache.set(word, f);
    return f;
  }

  _candRep(word) {
    let cached = this._candProjCache.get(word);
    if (cached) return cached;
    const wid = this.wordToId.get(word) ?? UNK_ID;
    const sid = this._lookupSuf(word);
    const feat = this._tokenFeat(word);
    const P = this.cfg.proj_dim;
    const D = this.dIn;
    const cpW = this.t["cand_proj.weight"];
    const cpB = this.t["cand_proj.bias"];
    const vec = new Float32Array(P);
    for (let p = 0; p < P; p++) {
      let s = cpB[p];
      const base = p * D;
      for (let d = 0; d < D; d++) s += cpW[base + d] * feat[d];
      vec[p] = s;
    }
    const luni = this.lexLogUni.get(word) ?? -16.0;
    const bias = this.t["word_bias.weight"][wid] + this.t["suf_bias.weight"][sid] + this.alpha * luni;
    cached = { vec, bias };
    if (this._candProjCache.size < 20000) this._candProjCache.set(word, cached);
    return cached;
  }

  _ctxProjectOneJs(f1Arr, fOff, b1Arr, bOff, qOut, qOff) {
    const H = this.cfg.hidden_dim;
    const M = this.cfg.ctx_mlp_dim;
    const P = this.cfg.proj_dim;
    const ctxIn = this._ctxIn;
    for (let j = 0; j < H; j++) {
      ctxIn[j] = f1Arr[fOff + j];
      ctxIn[H + j] = b1Arr[bOff + j];
    }
    const hid = this._hid;
    matvecAddBiasJs(this.t["ctx_fc1.weight"], ctxIn, 0, this.t["ctx_fc1.bias"], hid, M, 2 * H);
    for (let m = 0; m < M; m++) hid[m] = Math.tanh(hid[m]);
    const fc2W = this.t["ctx_fc2.weight"];
    const fc2B = this.t["ctx_fc2.bias"];
    const m4 = M & ~3;
    for (let p = 0; p < P; p += 4) {
      let s0 = fc2B[p], s1 = fc2B[p + 1], s2 = fc2B[p + 2], s3 = fc2B[p + 3];
      const b0 = p * M, b1 = b0 + M, b2 = b1 + M, b3 = b2 + M;
      for (let m = 0; m < m4; m += 4) {
        const h0 = hid[m], h1 = hid[m + 1], h2 = hid[m + 2], h3 = hid[m + 3];
        s0 += fc2W[b0 + m] * h0 + fc2W[b0 + m + 1] * h1 + fc2W[b0 + m + 2] * h2 + fc2W[b0 + m + 3] * h3;
        s1 += fc2W[b1 + m] * h0 + fc2W[b1 + m + 1] * h1 + fc2W[b1 + m + 2] * h2 + fc2W[b1 + m + 3] * h3;
        s2 += fc2W[b2 + m] * h0 + fc2W[b2 + m + 1] * h1 + fc2W[b2 + m + 2] * h2 + fc2W[b2 + m + 3] * h3;
        s3 += fc2W[b3 + m] * h0 + fc2W[b3 + m + 1] * h1 + fc2W[b3 + m + 2] * h2 + fc2W[b3 + m + 3] * h3;
      }
      qOut[qOff + p] = s0;
      qOut[qOff + p + 1] = s1;
      qOut[qOff + p + 2] = s2;
      qOut[qOff + p + 3] = s3;
    }
  }

  _scoreOne(q, pos, word) {
    const P = this.cfg.proj_dim;
    const { vec, bias } = this._candRep(word);
    const qBase = pos * P;
    let dot = bias;
    for (let p = 0; p < P; p++) dot += q[qBase + p] * vec[p];
    return dot;
  }

  _scoreHomPositions(q, words) {
    let homLogP = 0;
    const scores = this._homScores;
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      const k = this.wordToKey.get(w);
      if (k === undefined) continue;
      const cands = this.classes.get(k);
      let maxS = -Infinity;
      let targetIdx = 0;
      for (let c = 0; c < cands.length; c++) {
        const s = this._scoreOne(q, i, cands[c]);
        scores[c] = s;
        if (s > maxS) maxS = s;
        if (cands[c] === w) targetIdx = c;
      }
      let sumExp = 0;
      for (let c = 0; c < cands.length; c++) sumExp += Math.exp(scores[c] - maxS);
      homLogP += scores[targetIdx] - (maxS + Math.log(sumExp));
    }
    return homLogP;
  }

  // D1: Blocked 4-row matvec against precompiled contiguous 128-anchor matrix + zero allocations
  _scoreGenPositionsJs(q, words) {
    const P = this.cfg.proj_dim;
    const nAnc = this._anchorWords.length;
    const ancMat = this._anchorMat;
    const ancBias = this._anchorBias;
    const aScores = this._ancScores;
    const a4 = nAnc & ~3;
    const p4 = P & ~3;
    let genLogP = 0;
    for (let i = 0; i < words.length; i++) {
      const qBase = i * P;
      const ownS = this._scoreOne(q, i, words[i]);
      let maxA = ownS;
      let a = 0;
      for (; a < a4; a += 4) {
        let s0 = ancBias[a], s1 = ancBias[a + 1], s2 = ancBias[a + 2], s3 = ancBias[a + 3];
        const b0 = a * P, b1 = b0 + P, b2 = b1 + P, b3 = b2 + P;
        for (let p = 0; p < p4; p += 4) {
          const q0 = q[qBase + p], q1 = q[qBase + p + 1], q2 = q[qBase + p + 2], q3 = q[qBase + p + 3];
          s0 += ancMat[b0 + p] * q0 + ancMat[b0 + p + 1] * q1 + ancMat[b0 + p + 2] * q2 + ancMat[b0 + p + 3] * q3;
          s1 += ancMat[b1 + p] * q0 + ancMat[b1 + p + 1] * q1 + ancMat[b1 + p + 2] * q2 + ancMat[b1 + p + 3] * q3;
          s2 += ancMat[b2 + p] * q0 + ancMat[b2 + p + 1] * q1 + ancMat[b2 + p + 2] * q2 + ancMat[b2 + p + 3] * q3;
          s3 += ancMat[b3 + p] * q0 + ancMat[b3 + p + 1] * q1 + ancMat[b3 + p + 2] * q2 + ancMat[b3 + p + 3] * q3;
        }
        aScores[a] = s0; if (s0 > maxA) maxA = s0;
        aScores[a + 1] = s1; if (s1 > maxA) maxA = s1;
        aScores[a + 2] = s2; if (s2 > maxA) maxA = s2;
        aScores[a + 3] = s3; if (s3 > maxA) maxA = s3;
      }
      for (; a < nAnc; a++) {
        let s = ancBias[a];
        const b = a * P;
        for (let p = 0; p < P; p++) s += ancMat[b + p] * q[qBase + p];
        aScores[a] = s;
        if (s > maxA) maxA = s;
      }
      let sumA = Math.exp(ownS - maxA);
      for (let k = 0; k < nAnc; k++) sumA += Math.exp(aScores[k] - maxA);
      genLogP += ownS - (maxA + Math.log(sumA));
    }
    return genLogP;
  }

  encodeCloze(words, { useWasm = true, copyOut = true } = {}) {
    const L = words.length;
    const P = this.cfg.proj_dim;
    if (L === 0) return new Float32Array(0);

    // Fast path: WASM SIMD128
    if (useWasm && this._wasm && L <= this._wasm.maxLen && L < this._wasm.maxNodes) {
      const w = this._wasm;
      const { ex, mem } = w;
      const xBuf = new Float32Array(mem.buffer, w.xPtr, this.dIn);
      const fSlots = new Int32Array(mem.buffer, w.fSlotsPtr, L);
      const bSlots = new Int32Array(mem.buffer, w.bSlotsPtr, L);
      fSlots[0] = 0; // precomputed BOS
      for (let i = 0; i < L - 1; i++) {
        xBuf.set(this._tokenFeat(words[i]));
        ex.trie_step(0, i, i + 1);
        fSlots[i + 1] = i + 1;
      }
      bSlots[L - 1] = 0; // precomputed EOS
      for (let k = 1; k < L; k++) {
        xBuf.set(this._tokenFeat(words[L - k]));
        ex.trie_step(1, k - 1, k);
        bSlots[L - 1 - k] = k;
      }
      ex.ctx_and_anchors(L, 0);
      this.stats.wasmCalls++;
      const qView = new Float32Array(mem.buffer, w.qOutPtr, L * P);
      return copyOut ? Float32Array.from(qView) : qView;
    }

    // Pure JS D1 path (skips unused step L, precomputed BOS/EOS, zero steady-state allocs)
    const D = this.dIn;
    const H = this.cfg.hidden_dim;
    this._ensureSeqCap(L);
    const f0 = this._f0Buf, f1 = this._f1Buf;
    const b0 = this._b0Buf, b1 = this._b1Buf;
    f0.set(this._bosF0, 0);
    f1.set(this._bosF1, 0);
    for (let i = 0; i < L - 1; i++) {
      const feat = this._tokenFeat(words[i]);
      const pOff = i * H, cOff = (i + 1) * H;
      gruStepJs(feat, 0, D, f0, pOff, f0, cOff, H,
        this.t["fwd_gru.weight_ih_l0"], this.t["fwd_gru.weight_hh_l0"], this.t["fwd_gru.bias_ih_l0"], this.t["fwd_gru.bias_hh_l0"],
        this._gatesI, this._gatesH);
      gruStepJs(f0, cOff, H, f1, pOff, f1, cOff, H,
        this.t["fwd_gru.weight_ih_l1"], this.t["fwd_gru.weight_hh_l1"], this.t["fwd_gru.bias_ih_l1"], this.t["fwd_gru.bias_hh_l1"],
        this._gatesI, this._gatesH);
    }
    b0.set(this._eosB0, 0);
    b1.set(this._eosB1, 0);
    for (let k = 1; k < L; k++) {
      const feat = this._tokenFeat(words[L - k]);
      const pOff = (k - 1) * H, cOff = k * H;
      gruStepJs(feat, 0, D, b0, pOff, b0, cOff, H,
        this.t["bwd_gru.weight_ih_l0"], this.t["bwd_gru.weight_hh_l0"], this.t["bwd_gru.bias_ih_l0"], this.t["bwd_gru.bias_hh_l0"],
        this._gatesI, this._gatesH);
      gruStepJs(b0, cOff, H, b1, pOff, b1, cOff, H,
        this.t["bwd_gru.weight_ih_l1"], this.t["bwd_gru.weight_hh_l1"], this.t["bwd_gru.bias_ih_l1"], this.t["bwd_gru.bias_hh_l1"],
        this._gatesI, this._gatesH);
    }
    const q = copyOut ? new Float32Array(L * P) : this._qBuf;
    for (let i = 0; i < L; i++) {
      this._ctxProjectOneJs(f1, i * H, b1, (L - 1 - i) * H, q, i * P);
    }
    this.stats.jsFallbackCalls++;
    return copyOut ? q : q.subarray(0, L * P);
  }

  scoreSentence(words, { useWasm = true } = {}) {
    const L = words.length;
    if (!L) return { homLogP: 0, genLogP: 0 };
    const P = this.cfg.proj_dim;
    if (useWasm && this._wasm && L <= this._wasm.maxLen && L < this._wasm.maxNodes) {
      const w = this._wasm;
      const { ex, mem } = w;
      const xBuf = new Float32Array(mem.buffer, w.xPtr, this.dIn);
      const fSlots = new Int32Array(mem.buffer, w.fSlotsPtr, L);
      const bSlots = new Int32Array(mem.buffer, w.bSlotsPtr, L);
      const ownVec = new Float32Array(mem.buffer, w.ownVecPtr, L * P);
      const ownBias = new Float32Array(mem.buffer, w.ownBiasPtr, L);
      fSlots[0] = 0;
      for (let i = 0; i < L - 1; i++) {
        xBuf.set(this._tokenFeat(words[i]));
        ex.trie_step(0, i, i + 1);
        fSlots[i + 1] = i + 1;
      }
      bSlots[L - 1] = 0;
      for (let k = 1; k < L; k++) {
        xBuf.set(this._tokenFeat(words[L - k]));
        ex.trie_step(1, k - 1, k);
        bSlots[L - 1 - k] = k;
      }
      for (let i = 0; i < L; i++) {
        const rep = this._candRep(words[i]);
        ownVec.set(rep.vec, i * P);
        ownBias[i] = rep.bias;
      }
      const genLogP = ex.ctx_and_anchors(L, 1);
      this.stats.wasmCalls++;
      const qView = new Float32Array(mem.buffer, w.qOutPtr, L * P);
      const homLogP = this._scoreHomPositions(qView, words);
      return { homLogP, genLogP };
    }
    const q = this.encodeCloze(words, { useWasm: false, copyOut: false });
    const homLogP = this._scoreHomPositions(q, words);
    const genLogP = this._scoreGenPositionsJs(q, words);
    return { homLogP, genLogP };
  }

  /**
   * D2 (+ D3 WASM SIMD): Score a batch of N-best hypotheses for one utterance using exact
   * forward-prefix & backward-suffix GRU trie state sharing (100% mathematically equivalent).
   * Optional `onScored(idx, homLogP, genLogP, qView)` receives the live Cloze matrix `qView`
   * so callers can retain the winner's `q` without re-encoding pass 0 of `resolveHomophones`.
   */
  scoreNBestCandidates(wordsList, { useTrie = true, useWasm = true, onScored = null } = {}) {
    const K = wordsList.length;
    const out = new Array(K);
    if (!K) return out;
    if (!useTrie || K === 1) {
      for (let c = 0; c < K; c++) {
        const ws = wordsList[c];
        if (!ws.length) {
          out[c] = { homLogP: 0, genLogP: 0 };
          if (onScored) onScored(c, 0, 0, null);
          continue;
        }
        const L = ws.length;
        const P = this.cfg.proj_dim;
        if (useWasm && this._wasm && L <= this._wasm.maxLen && L < this._wasm.maxNodes) {
          const r = this.scoreSentence(ws, { useWasm: true });
          out[c] = r;
          if (onScored) onScored(c, r.homLogP, r.genLogP, new Float32Array(this._wasm.mem.buffer, this._wasm.qOutPtr, L * P));
        } else {
          const q = this.encodeCloze(ws, { useWasm: false, copyOut: false });
          const homLogP = this._scoreHomPositions(q, ws);
          const genLogP = this._scoreGenPositionsJs(q, ws);
          out[c] = { homLogP, genLogP };
          if (onScored) onScored(c, homLogP, genLogP, q);
        }
      }
      return out;
    }

    // Estimate max length & worst-case unique trie nodes
    let maxL = 0;
    let sumL = 0;
    for (let c = 0; c < K; c++) {
      const L = wordsList[c].length;
      if (L > maxL) maxL = L;
      sumL += L;
    }
    if (maxL === 0) {
      for (let c = 0; c < K; c++) {
        out[c] = { homLogP: 0, genLogP: 0 };
        if (onScored) onScored(c, 0, 0, null);
      }
      return out;
    }

    const P = this.cfg.proj_dim;
    const H = this.cfg.hidden_dim;
    const D = this.dIn;
    const canWasm = Boolean(useWasm && this._wasm && maxL <= this._wasm.maxLen && (sumL + 2) <= this._wasm.maxNodes);

    // Ensure JS trie child maps exist up to worst-case sumL + 1
    this._ensureTrieCap(sumL + 2);
    this._fwdChildren[0].clear();
    this._bwdChildren[0].clear();
    let fwdCount = 1;
    let bwdCount = 1;

    if (!canWasm) {
      this._fwdPoolH0.set(this._bosF0, 0);
      this._fwdPoolH1.set(this._bosF1, 0);
      this._bwdPoolH0.set(this._eosB0, 0);
      this._bwdPoolH1.set(this._eosB1, 0);
      this._ensureSeqCap(maxL);
    }

    const wasm = canWasm ? this._wasm : null;
    const wasmX = wasm ? new Float32Array(wasm.mem.buffer, wasm.xPtr, D) : null;

    // 1. Build exact Forward Prefix Trie & Backward Suffix Trie across all K candidates
    const candFSlots = new Array(K);
    const candBSlots = new Array(K);

    for (let c = 0; c < K; c++) {
      const ws = wordsList[c];
      const L = ws.length;
      if (!L) {
        candFSlots[c] = null;
        candBSlots[c] = null;
        continue;
      }
      const fs = new Int32Array(L);
      const bs = new Int32Array(L);
      fs[0] = 0;
      let fNode = 0;
      for (let i = 0; i < L - 1; i++) {
        const w = ws[i];
        let next = this._fwdChildren[fNode].get(w);
        if (next === undefined) {
          next = fwdCount++;
          this._fwdChildren[next].clear();
          this._fwdChildren[fNode].set(w, next);
          const feat = this._tokenFeat(w);
          if (wasm) {
            wasmX.set(feat);
            wasm.ex.trie_step(0, fNode, next);
          } else {
            const pOff = fNode * H, cOff = next * H;
            gruStepJs(feat, 0, D, this._fwdPoolH0, pOff, this._fwdPoolH0, cOff, H,
              this.t["fwd_gru.weight_ih_l0"], this.t["fwd_gru.weight_hh_l0"], this.t["fwd_gru.bias_ih_l0"], this.t["fwd_gru.bias_hh_l0"],
              this._gatesI, this._gatesH);
            gruStepJs(this._fwdPoolH0, cOff, H, this._fwdPoolH1, pOff, this._fwdPoolH1, cOff, H,
              this.t["fwd_gru.weight_ih_l1"], this.t["fwd_gru.weight_hh_l1"], this.t["fwd_gru.bias_ih_l1"], this.t["fwd_gru.bias_hh_l1"],
              this._gatesI, this._gatesH);
          }
          this.stats.fwdStepsComputed++;
        } else {
          this.stats.fwdStepsShared++;
        }
        fNode = next;
        fs[i + 1] = fNode;
      }

      bs[L - 1] = 0;
      let bNode = 0;
      for (let k = 1; k < L; k++) {
        const w = ws[L - k];
        let next = this._bwdChildren[bNode].get(w);
        if (next === undefined) {
          next = bwdCount++;
          this._bwdChildren[next].clear();
          this._bwdChildren[bNode].set(w, next);
          const feat = this._tokenFeat(w);
          if (wasm) {
            wasmX.set(feat);
            wasm.ex.trie_step(1, bNode, next);
          } else {
            const pOff = bNode * H, cOff = next * H;
            gruStepJs(feat, 0, D, this._bwdPoolH0, pOff, this._bwdPoolH0, cOff, H,
              this.t["bwd_gru.weight_ih_l0"], this.t["bwd_gru.weight_hh_l0"], this.t["bwd_gru.bias_ih_l0"], this.t["bwd_gru.bias_hh_l0"],
              this._gatesI, this._gatesH);
            gruStepJs(this._bwdPoolH0, cOff, H, this._bwdPoolH1, pOff, this._bwdPoolH1, cOff, H,
              this.t["bwd_gru.weight_ih_l1"], this.t["bwd_gru.weight_hh_l1"], this.t["bwd_gru.bias_ih_l1"], this.t["bwd_gru.bias_hh_l1"],
              this._gatesI, this._gatesH);
          }
          this.stats.bwdStepsComputed++;
        } else {
          this.stats.bwdStepsShared++;
        }
        bNode = next;
        bs[L - 1 - k] = bNode;
      }

      candFSlots[c] = fs;
      candBSlots[c] = bs;
    }

    // 2. Score every candidate using the shared forward/backward trie hidden states
    for (let c = 0; c < K; c++) {
      const ws = wordsList[c];
      const L = ws.length;
      if (!L) {
        out[c] = { homLogP: 0, genLogP: 0 };
        if (onScored) onScored(c, 0, 0, null);
        continue;
      }
      const fs = candFSlots[c];
      const bs = candBSlots[c];
      if (wasm) {
        const { ex, mem } = wasm;
        new Int32Array(mem.buffer, wasm.fSlotsPtr, L).set(fs);
        new Int32Array(mem.buffer, wasm.bSlotsPtr, L).set(bs);
        const ownVec = new Float32Array(mem.buffer, wasm.ownVecPtr, L * P);
        const ownBias = new Float32Array(mem.buffer, wasm.ownBiasPtr, L);
        for (let i = 0; i < L; i++) {
          const rep = this._candRep(ws[i]);
          ownVec.set(rep.vec, i * P);
          ownBias[i] = rep.bias;
        }
        const genLogP = ex.ctx_and_anchors(L, 1);
        this.stats.wasmCalls++;
        const qView = new Float32Array(mem.buffer, wasm.qOutPtr, L * P);
        const homLogP = this._scoreHomPositions(qView, ws);
        out[c] = { homLogP, genLogP };
        if (onScored) onScored(c, homLogP, genLogP, qView);
      } else {
        const q = this._qBuf;
        for (let i = 0; i < L; i++) {
          this._ctxProjectOneJs(this._fwdPoolH1, fs[i] * H, this._bwdPoolH1, bs[i] * H, q, i * P);
        }
        const qView = q.subarray(0, L * P);
        const homLogP = this._scoreHomPositions(qView, ws);
        const genLogP = this._scoreGenPositionsJs(qView, ws);
        this.stats.jsFallbackCalls++;
        out[c] = { homLogP, genLogP };
        if (onScored) onScored(c, homLogP, genLogP, qView);
      }
    }
    return out;
  }

  resolveHomophones(words, {
    tau = 1.5,
    minWordCount = 25,
    protectedWords = null,
    passes = 2,
    precomputedQ = null,
    useWasm = true,
  } = {}) {
    const cur = Array.from(words);
    const edits = [];
    if (!cur.length) return { words: cur, edits };
    const prot = protectedWords instanceof Set ? protectedWords : new Set(protectedWords ?? []);
    const scores = this._homScores;
    for (let pass = 0; pass < passes; pass++) {
      const q = (pass === 0 && precomputedQ && precomputedQ.length >= cur.length * this.cfg.proj_dim)
        ? precomputedQ
        : this.encodeCloze(cur, { useWasm, copyOut: false });
      const proposed = [];
      for (let i = 0; i < cur.length; i++) {
        const w = cur[i];
        if (prot.has(w)) continue;
        if ((this.lexCounts.get(w) ?? 0) < minWordCount) continue;
        const k = this.wordToKey.get(w);
        if (k === undefined) continue;
        const cands = this.classes.get(k);
        let maxS = -Infinity, curIdx = -1, bestIdx = 0;
        for (let c = 0; c < cands.length; c++) {
          const s = this._scoreOne(q, i, cands[c]);
          scores[c] = s;
          if (s > maxS) { maxS = s; bestIdx = c; }
          if (cands[c] === w) curIdx = c;
        }
        if (curIdx < 0 || bestIdx === curIdx) continue;
        const candW = cands[bestIdx];
        if (prot.has(candW)) continue;
        const margin = scores[bestIdx] - scores[curIdx];
        if (margin >= tau) proposed.push([margin, i, w, candW]);
      }
      if (!proposed.length) break;
      proposed.sort((a, b) => b[0] - a[0]);
      const touched = new Set();
      let changed = false;
      for (const [margin, i, oldW, newW] of proposed) {
        if (touched.has(i - 1) || touched.has(i + 1)) continue;
        cur[i] = newW;
        touched.add(i);
        edits.push({ index: i, from: oldW, to: newW, margin: Number(margin.toFixed(3)) });
        changed = true;
      }
      if (!changed) break;
    }
    return { words: cur, edits };
  }
}

export function parseWordsTsvCounts(tsvText) {
  const counts = new Map();
  for (const rawLine of tsvText.split("\n")) {
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    const tab = line.indexOf("\t");
    if (tab <= 0) continue;
    const c = Number(line.slice(tab + 1).trim());
    if (!Number.isFinite(c) || c <= 0) continue;
    counts.set(line.slice(0, tab).normalize("NFC"), c);
  }
  return counts;
}

/**
 * Open the Bi-GRU declared in a model card (`card.homophone_bigru`).
 * It scores LEXICAL words (`c'est`, `d'un`) and needs their counts. The reader's words.tsv.gz is an ACOUSTIC list
 * (`c'` + `est`): with it those words have no count and leave their homophone class, so it is never used instead.
 */
export function openCardBigru(cfg, weights, lexiconTsv) {
  if (!cfg.lexicon?.file || typeof lexiconTsv !== "string") {
    throw new Error("Inconsistent model card: homophone_bigru needs its lexical word list (homophone_bigru.lexicon)");
  }
  const counts = parseWordsTsvCounts(lexiconTsv);
  if (counts.size !== cfg.lexicon.words) throw new Error("Incomplete model files (homophone_bigru lexicon)");
  return new HomophoneBiGRU(weights, counts);
}

/**
 * Full-stack pure-CTC/beam N-best reranking + guarded homophone pass.
 * Preserves exact raw beam scores (never overwrites a rank>=2 candidate's score on collision).
 * Uses D1+D2 exact prefix/suffix GRU state sharing (+ D3 WASM SIMD128 if attached) & reuses winner's Cloze Q on pass 0.
 */
export function applyHomophoneStack(bigru, rawCandidates, finalText, {
  wHom = 0.6,
  wGen = 0.2,
  wFin = 0.6,
  tau = 1.5,
  minWordCount = 25,
  protectedWords = null,
  passes = 2,
  useTrie = true,
  useWasm = true,
  maxCandidates = Infinity,
} = {}) {
  const cands = Array.isArray(rawCandidates) ? rawCandidates : [];
  const topBeamScore = cands.length > 0 ? Number(cands[0].score ?? 0) : 0;
  const seen = new Set();
  const entries = [];
  let finMatched = false;
  const limit = Math.min(cands.length, maxCandidates);
  for (let i = 0; i < limit; i++) {
    const txt = String(cands[i].lexicalText ?? cands[i].text ?? "").trim();
    if (seen.has(txt)) continue;
    seen.add(txt);
    const isFin = txt === finalText;
    if (isFin) finMatched = true;
    entries.push({ text: txt, beamScore: Number(cands[i].score ?? 0), isFinal: isFin ? 1 : 0 });
  }
  if (!finMatched && typeof finalText === "string") {
    entries.push({ text: finalText, beamScore: topBeamScore, isFinal: 1 });
  }
  const wordsList = entries.map((e) => (e.text ? e.text.split(/\s+/).filter(Boolean) : []));
  let bestText = finalText ?? (entries[0]?.text ?? "");
  let bestWords = bestText ? bestText.split(/\s+/).filter(Boolean) : [];
  let bestScore = -Infinity;
  let bestQ = null;

  if (typeof bigru.scoreNBestCandidates === "function") {
    bigru.scoreNBestCandidates(wordsList, {
      useTrie,
      useWasm,
      onScored(idx, homLogP, genLogP, qView) {
        const e = entries[idx];
        const s = e.beamScore + wHom * homLogP + wGen * genLogP + wFin * e.isFinal;
        if (s > bestScore) {
          bestScore = s;
          bestText = e.text;
          bestWords = wordsList[idx];
          bestQ = qView ? Float32Array.from(qView) : null;
        }
      },
    });
  } else {
    for (let idx = 0; idx < entries.length; idx++) {
      const e = entries[idx];
      const { homLogP, genLogP } = bigru.scoreSentence(wordsList[idx]);
      const s = e.beamScore + wHom * homLogP + wGen * genLogP + wFin * e.isFinal;
      if (s > bestScore) {
        bestScore = s;
        bestText = e.text;
        bestWords = wordsList[idx];
      }
    }
  }

  const { words: resolved, edits } = bigru.resolveHomophones(bestWords, {
    tau,
    minWordCount,
    protectedWords,
    passes,
    precomputedQ: bestQ,
    useWasm,
  });
  return { text: resolved.join(" "), rerankedText: bestText, edits };
}
