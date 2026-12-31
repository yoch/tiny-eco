// Zero-dependency JS runtime for tiny-eco-fr Cloze Homophone Bi-GRU (`ECOHBG01`, <= 0.50 MB INT8).
// Exact mathematical parity with Python `src/tiny_eco/homophone_fr.py`:
//   - Same `frHomophoneKey` precision-audited French homophone equivalence classes
//   - Same 16 deterministic morphological flags + longest-match suffix table (512) + top-2048 word table
//   - Zero-leakage 2-layer causal Forward GRU + 2-layer causal Backward GRU (h=96)
//   - Supports BOTH frozen N-best reranking AND guarded top-1 homophone substitution protecting custom domain terms.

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

function gruLayer(xSeq, L, dIn, H, wIH, wHH, bIH, bHH) {
  const out = new Float32Array(L * H);
  const hPrev = new Float32Array(H);
  const gatesI = new Float32Array(3 * H);
  const gatesH = new Float32Array(3 * H);
  for (let t = 0; t < L; t++) {
    const xBase = t * dIn;
    for (let g = 0; g < 3 * H; g++) {
      let si = bIH[g];
      const wiBase = g * dIn;
      for (let c = 0; c < dIn; c++) si += wIH[wiBase + c] * xSeq[xBase + c];
      gatesI[g] = si;
      let sh = bHH[g];
      const whBase = g * H;
      for (let c = 0; c < H; c++) sh += wHH[whBase + c] * hPrev[c];
      gatesH[g] = sh;
    }
    const oBase = t * H;
    for (let j = 0; j < H; j++) {
      const r = sigmoid(gatesI[j] + gatesH[j]);
      const z = sigmoid(gatesI[H + j] + gatesH[H + j]);
      const n = Math.tanh(gatesI[2 * H + j] + r * gatesH[2 * H + j]);
      const hNew = (1 - z) * n + z * hPrev[j];
      hPrev[j] = hNew;
      out[oBase + j] = hNew;
    }
  }
  return out;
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

    // Precompute anchor candidate features (top-128 words) for general cloze scoring
    this._anchorWords = this.wordsTable.slice(4, 132);
    this._morphTmp = new Float32Array(NUM_MORPH);
    this._featTmp = new Float32Array(this.dIn);
    this._candProjCache = new Map();

    // Optional homophone classes & log-unigram map (can be attached via attachLexicon)
    this.lexLogUni = new Map();
    this.lexCounts = new Map();
    this.classes = new Map();
    this.wordToKey = new Map();
    if (lexCounts) this.attachLexicon(lexCounts);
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

  _candRep(word) {
    let cached = this._candProjCache.get(word);
    if (cached) return cached;
    const wid = this.wordToId.get(word) ?? UNK_ID;
    const sid = this._lookupSuf(word);
    extractMorphFlags(word, this._morphTmp, 0);
    this._writeTokenFeat(wid, sid, this._morphTmp, this._featTmp, 0);
    const P = this.cfg.proj_dim;
    const D = this.dIn;
    const cpW = this.t["cand_proj.weight"];
    const cpB = this.t["cand_proj.bias"];
    const vec = new Float32Array(P);
    for (let p = 0; p < P; p++) {
      let s = cpB[p];
      const base = p * D;
      for (let d = 0; d < D; d++) s += cpW[base + d] * this._featTmp[d];
      vec[p] = s;
    }
    const luni = this.lexLogUni.get(word) ?? -16.0;
    const bias = this.t["word_bias.weight"][wid] + this.t["suf_bias.weight"][sid] + this.alpha * luni;
    cached = { vec, bias };
    if (this._candProjCache.size < 20000) this._candProjCache.set(word, cached);
    return cached;
  }

  encodeCloze(words) {
    const L = words.length;
    const D = this.dIn;
    const H = this.cfg.hidden_dim;
    const M = this.cfg.ctx_mlp_dim;
    const P = this.cfg.proj_dim;
    const T = L + 2;
    const feats = new Float32Array(T * D);
    const zeroMorph = new Float32Array(NUM_MORPH);
    this._writeTokenFeat(BOS_ID, 0, zeroMorph, feats, 0);
    for (let i = 0; i < L; i++) {
      const w = words[i];
      const wid = this.wordToId.get(w) ?? UNK_ID;
      const sid = this._lookupSuf(w);
      extractMorphFlags(w, this._morphTmp, 0);
      this._writeTokenFeat(wid, sid, this._morphTmp, feats, (i + 1) * D);
    }
    this._writeTokenFeat(EOS_ID, 0, zeroMorph, feats, (L + 1) * D);

    // Forward 2-layer GRU on [BOS, w_0, ..., w_{L-1}]
    const fwdIn = feats.subarray(0, (L + 1) * D);
    const f0 = gruLayer(fwdIn, L + 1, D, H, this.t["fwd_gru.weight_ih_l0"], this.t["fwd_gru.weight_hh_l0"], this.t["fwd_gru.bias_ih_l0"], this.t["fwd_gru.bias_hh_l0"]);
    const f1 = gruLayer(f0, L + 1, H, H, this.t["fwd_gru.weight_ih_l1"], this.t["fwd_gru.weight_hh_l1"], this.t["fwd_gru.bias_ih_l1"], this.t["fwd_gru.bias_hh_l1"]);

    // Backward 2-layer GRU on [EOS, w_{L-1}, ..., w_0]
    const bwdIn = new Float32Array((L + 1) * D);
    for (let k = 0; k <= L; k++) {
      const src = (L + 1 - k) * D;
      bwdIn.set(feats.subarray(src, src + D), k * D);
    }
    const b0 = gruLayer(bwdIn, L + 1, D, H, this.t["bwd_gru.weight_ih_l0"], this.t["bwd_gru.weight_hh_l0"], this.t["bwd_gru.bias_ih_l0"], this.t["bwd_gru.bias_hh_l0"]);
    const b1 = gruLayer(b0, L + 1, H, H, this.t["bwd_gru.weight_ih_l1"], this.t["bwd_gru.weight_hh_l1"], this.t["bwd_gru.bias_ih_l1"], this.t["bwd_gru.bias_hh_l1"]);

    // Cloze query q[i] = ctx_fc2(tanh(ctx_fc1([f1[i], b1[L-1-i]])))
    const q = new Float32Array(L * P);
    const fc1W = this.t["ctx_fc1.weight"], fc1B = this.t["ctx_fc1.bias"];
    const fc2W = this.t["ctx_fc2.weight"], fc2B = this.t["ctx_fc2.bias"];
    const hid = new Float32Array(M);
    for (let i = 0; i < L; i++) {
      const fBase = i * H;
      const bBase = (L - 1 - i) * H;
      for (let m = 0; m < M; m++) {
        let s = fc1B[m];
        const wBase = m * 2 * H;
        for (let j = 0; j < H; j++) s += fc1W[wBase + j] * f1[fBase + j];
        for (let j = 0; j < H; j++) s += fc1W[wBase + H + j] * b1[bBase + j];
        hid[m] = Math.tanh(s);
      }
      const qBase = i * P;
      for (let p = 0; p < P; p++) {
        let s = fc2B[p];
        const wBase = p * M;
        for (let m = 0; m < M; m++) s += fc2W[wBase + m] * hid[m];
        q[qBase + p] = s;
      }
    }
    return q;
  }

  _scoreOne(q, pos, word) {
    const P = this.cfg.proj_dim;
    const { vec, bias } = this._candRep(word);
    const qBase = pos * P;
    let dot = bias;
    for (let p = 0; p < P; p++) dot += q[qBase + p] * vec[p];
    return dot;
  }

  scoreSentence(words) {
    if (!words.length) return { homLogP: 0, genLogP: 0 };
    const q = this.encodeCloze(words);
    let homLogP = 0;
    let genLogP = 0;
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      const k = this.wordToKey.get(w);
      if (k !== undefined) {
        const cands = this.classes.get(k);
        let maxS = -Infinity;
        const scores = new Float64Array(cands.length);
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
      const ownS = this._scoreOne(q, i, w);
      let maxA = ownS;
      const anc = this._anchorWords;
      const aScores = new Float64Array(anc.length);
      for (let a = 0; a < anc.length; a++) {
        const s = this._scoreOne(q, i, anc[a]);
        aScores[a] = s;
        if (s > maxA) maxA = s;
      }
      let sumA = Math.exp(ownS - maxA);
      for (let a = 0; a < anc.length; a++) sumA += Math.exp(aScores[a] - maxA);
      genLogP += ownS - (maxA + Math.log(sumA));
    }
    return { homLogP, genLogP };
  }

  resolveHomophones(words, { tau = 1.5, minWordCount = 25, protectedWords = null, passes = 2 } = {}) {
    const cur = Array.from(words);
    const edits = [];
    if (!cur.length) return { words: cur, edits };
    const prot = protectedWords instanceof Set ? protectedWords : new Set(protectedWords ?? []);
    for (let pass = 0; pass < passes; pass++) {
      const q = this.encodeCloze(cur);
      const proposed = [];
      for (let i = 0; i < cur.length; i++) {
        const w = cur[i];
        if (prot.has(w)) continue;
        if ((this.lexCounts.get(w) ?? 0) < minWordCount) continue;
        const k = this.wordToKey.get(w);
        if (k === undefined) continue;
        const cands = this.classes.get(k);
        let maxS = -Infinity, curIdx = -1, bestIdx = 0;
        const scores = new Float64Array(cands.length);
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
 * Full-stack pure-CTC/beam N-best reranking + guarded homophone pass.
 * Preserves exact raw beam scores (never overwrites a rank>=2 candidate's score on collision).
 */
export function applyHomophoneStack(bigru, rawCandidates, finalText, {
  wHom = 0.6,
  wGen = 0.2,
  wFin = 0.6,
  tau = 1.5,
  minWordCount = 25,
  protectedWords = null,
  passes = 2,
} = {}) {
  const cands = Array.isArray(rawCandidates) ? rawCandidates : [];
  const topBeamScore = cands.length > 0 ? Number(cands[0].score ?? 0) : 0;
  const seen = new Set();
  const entries = [];
  let finMatched = false;
  for (let i = 0; i < cands.length; i++) {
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
  let bestText = finalText ?? (entries[0]?.text ?? "");
  let bestScore = -Infinity;
  for (const e of entries) {
    const ws = e.text ? e.text.split(/\s+/).filter(Boolean) : [];
    const { homLogP, genLogP } = bigru.scoreSentence(ws);
    const s = e.beamScore + wHom * homLogP + wGen * genLogP + wFin * e.isFinal;
    if (s > bestScore) {
      bestScore = s;
      bestText = e.text;
    }
  }
  const wsBest = bestText ? bestText.split(/\s+/).filter(Boolean) : [];
  const { words: resolved, edits } = bigru.resolveHomophones(wsBest, {
    tau,
    minWordCount,
    protectedWords,
    passes,
  });
  return { text: resolved.join(" "), rerankedText: bestText, edits };
}
