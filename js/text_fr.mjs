// French text normalisation contract (fr-v1) — JavaScript mirror of src/tiny_eco/text_fr.py.
// Keeps exact parity on NFC/NFD, apostrophe/hyphen harmonisation, clitic splitting,
// lexical reattachment, and explicit REVIEW/EMPTY rejection reasons.

export const CONTRACT_VERSION = "fr-v1";
export const CONTRACT_VERSION_NUM = "fr-v1+num";

const FR_UNITS = [
  "", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
  "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize",
  "dix-sept", "dix-huit", "dix-neuf",
];
const FR_TENS = { 2: "vingt", 3: "trente", 4: "quarante", 5: "cinquante", 6: "soixante" };
const FR_MONTHS = [
  "", "janvier", "février", "mars", "avril", "mai", "juin",
  "juillet", "août", "septembre", "octobre", "novembre", "décembre",
];
const ROMAN_CENTURY = {
  i: 1, ii: 2, iii: 3, iv: 4, v: 5, vi: 6, vii: 7, viii: 8,
  ix: 9, x: 10, xi: 11, xii: 12, xiii: 13, xiv: 14, xv: 15,
  xvi: 16, xvii: 17, xviii: 18, xix: 19, xx: 20, xxi: 21,
};

function frBelow100(n, final = true) {
  if (n < 20) return FR_UNITS[n];
  const t = Math.floor(n / 10);
  const u = n % 10;
  if (t < 7) {
    if (u === 0) return FR_TENS[t];
    if (u === 1) return `${FR_TENS[t]} et un`;
    return `${FR_TENS[t]}-${FR_UNITS[u]}`;
  }
  if (t === 7) {
    if (u === 1) return "soixante et onze";
    return `soixante-${FR_UNITS[10 + u]}`;
  }
  if (n === 80) return final ? "quatre-vingts" : "quatre-vingt";
  return `quatre-vingt-${FR_UNITS[n - 80]}`;
}

function frBelow1000(n, final = true) {
  const h = Math.floor(n / 100);
  const rem = n % 100;
  if (h === 0) return frBelow100(rem, final);
  const head = h === 1 ? "cent" : `${FR_UNITS[h]} cent${rem === 0 && final ? "s" : ""}`;
  return rem === 0 ? head : `${head} ${frBelow100(rem, final)}`;
}

export function intToFr(n) {
  if (!Number.isInteger(n) || n < 0 || n >= 1e12) {
    throw new RangeError(`intToFr out of range: ${n}`);
  }
  if (n === 0) return "zéro";
  const parts = [];
  const billions = Math.floor(n / 1e9);
  let rem = n % 1e9;
  if (billions) parts.push(`${frBelow1000(billions, true)} milliard${billions > 1 ? "s" : ""}`);
  const millions = Math.floor(rem / 1e6);
  rem %= 1e6;
  if (millions) parts.push(`${frBelow1000(millions, true)} million${millions > 1 ? "s" : ""}`);
  const thousands = Math.floor(rem / 1e3);
  rem %= 1e3;
  if (thousands) parts.push(thousands === 1 ? "mille" : `${frBelow1000(thousands, false)} mille`);
  if (rem) parts.push(frBelow1000(rem, true));
  return parts.join(" ");
}

export function ordinalToFr(n, { feminine = false } = {}) {
  if (!Number.isInteger(n) || n < 1 || n >= 1e9) {
    throw new RangeError(`ordinalToFr out of range: ${n}`);
  }
  if (n === 1) return feminine ? "première" : "premier";
  let base = intToFr(n);
  if (base.endsWith("s")) base = base.slice(0, -1);
  if (base.endsWith("e")) base = base.slice(0, -1);
  else if (base.endsWith("cinq")) base += "u";
  else if (base.endsWith("neuf")) base = base.slice(0, -1) + "v";
  return base + "ième";
}

function verbaliseDigitsStr(intPart, fracPart = null, neg = false) {
  if (intPart.length > 12) return null;
  let intWords;
  if (intPart.length > 1 && intPart[0] === "0") {
    let zeros = 0;
    while (zeros < intPart.length && intPart[zeros] === "0") zeros++;
    const rest = intPart.slice(zeros);
    intWords = rest
      ? `${Array(zeros).fill("zéro").join(" ")} ${intToFr(Number(rest))}`
      : Array(zeros).fill("zéro").join(" ");
  } else {
    intWords = intToFr(Number(intPart));
  }
  let body;
  if (fracPart !== null && fracPart !== undefined) {
    if (fracPart.length > 9) return null;
    let zeros = 0;
    while (zeros < fracPart.length && fracPart[zeros] === "0") zeros++;
    const rest = fracPart.slice(zeros);
    let fracWords;
    if (!rest) fracWords = Array(zeros).fill("zéro").join(" ");
    else if (zeros > 0) fracWords = `${Array(zeros).fill("zéro").join(" ")} ${intToFr(Number(rest))}`;
    else fracWords = intToFr(Number(rest));
    body = `${intWords} virgule ${fracWords}`;
  } else {
    body = intWords;
  }
  return neg ? `moins ${body}` : body;
}

const GROUPED_THOUSANDS_RE = /(?<!\d)(\d{1,3}(?:[\u00a0\u202f ]\d{3})+)(?!\d)/g;
const ROMAN_CENTURY_RE = /\b(xxi|xx|xix|xviii|xvii|xvi|xv|xiv|xiii|xii|xi|x|ix|viii|vii|vi|v|iv|iii|ii|i)(?:ème|eme|e)\s+(siècles?)\b/g;
const DATE_RE = /\b(\d{1,2})\/(\d{1,2})\/(\d{4})\b/g;
const TIME_RE = /\b(\d{1,2})\s*h(?:\s*(\d{2}))?(?=$|[\s.,;:!?)\]»"'])/g;
const PREFIX_CURR_RE = /(€|\$|£)\s*(\d+(?:[,.]\d+)?)/g;
const SUFFIX_UNIT_RE = /(^|[\s(\[«"'])(-)?(\d+)(?:([,.])(\d+))?\s*(%|€|\$|£|°c|°|km\/h|km|cm|mm|kg|m)(?=$|[\s.,;:!?)\]»"'])/g;
const ORDINAL_RE = /\b(\d+)(er|ère|re|ème|eme|e)\b/g;
const RANGE_RE = /\b(\d+)-(\d+)\b/g;
const PLAIN_NUMBER_RE = /(^|[\s(\[«"'])(-)?(\d+)(?:([,.])(\d+))?(?=$|[\s.,;:!?)\]»"'/-])/g;

function unitWord(unit, plural) {
  const map = {
    "€": ["euro", "euros"],
    "$": ["dollar", "dollars"],
    "£": ["livre", "livres"],
    "%": ["pour cent", "pour cent"],
    "°c": ["degré celsius", "degrés celsius"],
    "°": ["degré", "degrés"],
    "km/h": ["kilomètre heure", "kilomètres heure"],
    "km": ["kilomètre", "kilomètres"],
    "cm": ["centimètre", "centimètres"],
    "mm": ["millimètre", "millimètres"],
    "kg": ["kilogramme", "kilogrammes"],
    "m": ["mètre", "mètres"],
  };
  return map[unit][plural ? 1 : 0];
}

export function verbaliseFrNumbers(text) {
  const orig = text;
  let s = text.replace(GROUPED_THOUSANDS_RE, (_, g) => g.replace(/[\u00a0\u202f ]/g, ""));
  s = s.replace(ROMAN_CENTURY_RE, (_, rom, word) => `${ordinalToFr(ROMAN_CENTURY[rom])} ${word}`);
  s = s.replace(DATE_RE, (full, ds, ms, ys) => {
    const d = Number(ds), mo = Number(ms), y = Number(ys);
    if (d < 1 || d > 31 || mo < 1 || mo > 12) return full;
    const dayW = d === 1 ? "premier" : intToFr(d);
    return `${dayW} ${FR_MONTHS[mo]} ${intToFr(y)}`;
  });
  s = s.replace(TIME_RE, (full, hs, ms) => {
    const h = Number(hs);
    const mi = ms !== undefined ? Number(ms) : null;
    if (h > 23 || (mi !== null && mi > 59)) return full;
    const hW = h === 1 ? "une heure" : h === 0 ? "zéro heure" : `${intToFr(h)} heures`;
    return mi === null || mi === 0 ? hW : `${hW} ${intToFr(mi)}`;
  });
  s = s.replace(PREFIX_CURR_RE, (full, sym, num) => {
    const parts = num.split(/[,.]/);
    const ip = parts[0], fp = parts.length > 1 ? parts[1] : null;
    const words = verbaliseDigitsStr(ip, fp, false);
    if (words === null) return full;
    const plural = Number(ip) > 1 || (fp !== null && Number(ip) >= 2);
    return `${words} ${unitWord(sym, plural)}`;
  });
  s = s.replace(SUFFIX_UNIT_RE, (full, pre, negS, ip, _sep, fp, unit) => {
    const words = verbaliseDigitsStr(ip, fp ?? null, Boolean(negS));
    if (words === null) return full;
    const plural = Number(ip) > 1 || (fp !== undefined && Number(ip) >= 2);
    return `${pre}${words} ${unitWord(unit, plural)}`;
  });
  s = s.replace(ORDINAL_RE, (full, ns, suf) => {
    if (ns.length > 9) return full;
    const n = Number(ns);
    if (n < 1) return full;
    if ((suf === "er" || suf === "re" || suf === "ère") && n !== 1) return full;
    return ordinalToFr(n, { feminine: suf === "re" || suf === "ère" });
  });
  s = s.replace(RANGE_RE, (full, a, b) => {
    const w1 = verbaliseDigitsStr(a, null, false);
    const w2 = verbaliseDigitsStr(b, null, false);
    return w1 === null || w2 === null ? full : `${w1} ${w2}`;
  });
  for (let pass = 0; pass < 2; pass++) {
    const s2 = s.replace(PLAIN_NUMBER_RE, (full, pre, negS, ip, _sep, fp) => {
      const words = verbaliseDigitsStr(ip, fp ?? null, Boolean(negS));
      return words === null ? full : `${pre}${words}`;
    });
    if (s2 === s) break;
    s = s2;
  }
  return { text: s, changed: s !== orig };
}

export const FR_CORE_LETTERS = new Set("abcdefghijklmnopqrstuvwxyzàâæçéèêëîïôœùûüÿ");
export const FR_EXTENDED_LATIN = new Set("áíóúýñãõäöåøìò");

const APOSTROPHE_RE = /[\u2019\u2018\u02bc]/g;
const HYPHEN_RE = /[\u2010\u2011]/g;
const SPOKEN_SYMBOLS = new Set("%$&@+=#/\\<>*^~|£€¥¢°§µ±×÷‰");
const SEPARATING_PUNCT = new Set(",.;:!?…«»\"“”„‹›()[]{}—–―·•_");

export const CLITICS = [
  "jusqu'",
  "lorsqu'",
  "puisqu'",
  "quelqu'",
  "qu'",
  "l'",
  "d'",
  "j'",
  "n'",
  "s'",
  "m'",
  "t'",
  "c'",
];
const CLITICS_SET = new Set(CLITICS);

const NUMBER_RE = /\p{N}/u;
const CURRENCY_OR_MATH_RE = /[\p{Sc}\p{Sm}]/u;
const LETTER_RE = /\p{L}/u;
const WHITESPACE_RE = /\s/u;

function stripEdgeMarks(tok) {
  let a = 0;
  let b = tok.length;
  while (a < b && (tok[a] === "'" || tok[a] === "-")) a++;
  while (b > a && (tok[b - 1] === "'" || tok[b - 1] === "-")) b--;
  return tok.slice(a, b);
}

function splitCliticsWord(word) {
  const parts = [];
  let cur = word;
  let changed = false;
  while (true) {
    let matched = false;
    for (const clitic of CLITICS) {
      if (cur.startsWith(clitic) && cur.length > clitic.length) {
        parts.push(clitic);
        cur = cur.slice(clitic.length);
        matched = true;
        changed = true;
        break;
      }
    }
    if (!matched) {
      parts.push(cur);
      break;
    }
  }
  return { parts, changed };
}

export function acousticToLexical(acoustic) {
  if (!acoustic) return "";
  const out = [];
  const pending = [];
  for (const tok of acoustic.split(/\s+/).filter(Boolean)) {
    if (CLITICS_SET.has(tok)) {
      pending.push(tok);
    } else if (pending.length) {
      out.push(pending.join("") + tok);
      pending.length = 0;
    } else {
      out.push(tok);
    }
  }
  if (pending.length) out.push(...pending);
  return out.join(" ");
}

/**
 * Streaming clitic reattachment for French live captions (fr-v1).
 * Works cleanly for both word-level (HeadWords) and partial-word (PieceText / Core) updates:
 * tracks the complete current token across deltas and suppresses the separating space
 * only when the full preceding token is a recognised left elided clitic (never retracts text).
 */
export class CliticDisplayStream {
  constructor() {
    this.currentToken = "";
    this.suppressNextSpaces = false;
  }

  _consume(text) {
    let out = "";
    let i = 0;
    while (i < text.length) {
      if (WHITESPACE_RE.test(text[i])) {
        while (i < text.length && WHITESPACE_RE.test(text[i])) i++;
        if (this.currentToken) {
          if (CLITICS_SET.has(this.currentToken)) {
            this.suppressNextSpaces = true;
          } else {
            out += " ";
            this.suppressNextSpaces = false;
          }
          this.currentToken = "";
        } else if (!this.suppressNextSpaces) {
          out += " ";
        }
      } else {
        const start = i;
        while (i < text.length && !WHITESPACE_RE.test(text[i])) i++;
        const seg = text.slice(start, i);
        out += seg;
        this.currentToken += seg;
        this.suppressNextSpaces = false;
      }
    }
    return out;
  }

  pushFinal(chunk) {
    if (!chunk) return "";
    return this._consume(chunk);
  }

  formatPending(pending) {
    if (!pending) return "";
    const clone = new CliticDisplayStream();
    clone.currentToken = this.currentToken;
    clone.suppressNextSpaces = this.suppressNextSpaces;
    return clone._consume(pending);
  }
}

export function normaliseFr(raw, { allowExtendedLatin = false, verbalizeNumbers = false } = {}) {
  if (typeof raw !== "string") {
    throw new TypeError(`Expected string, got ${typeof raw}`);
  }
  const contract = verbalizeNumbers ? CONTRACT_VERSION_NUM : CONTRACT_VERSION;
  const transformations = [];
  let s = raw.normalize("NFC");
  if (s !== raw) transformations.push("NFC");

  const lowered = s.toLowerCase().normalize("NFC");
  if (lowered !== s) transformations.push("minuscules");
  s = lowered;

  if (APOSTROPHE_RE.test(s)) {
    s = s.replace(APOSTROPHE_RE, "'");
    transformations.push("apostrophe");
  }
  if (HYPHEN_RE.test(s)) {
    s = s.replace(HYPHEN_RE, "-");
    transformations.push("tiret");
  }

  if (verbalizeNumbers) {
    const v = verbaliseFrNumbers(s);
    s = v.text;
    if (v.changed) transformations.push("nombres");
  }

  const allowed = allowExtendedLatin
    ? new Set([...FR_CORE_LETTERS, ...FR_EXTENDED_LATIN])
    : FR_CORE_LETTERS;

  const chars = [];
  let punctRemoved = false;
  for (const ch of s) {
    if (NUMBER_RE.test(ch)) {
      return { normalizer: contract, raw, status: "REVIEW", orth: null, acoustic: null, lexical: null, transformations, reason: "digits" };
    }
    if (SPOKEN_SYMBOLS.has(ch) || CURRENCY_OR_MATH_RE.test(ch)) {
      return { normalizer: contract, raw, status: "REVIEW", orth: null, acoustic: null, lexical: null, transformations, reason: "spoken_symbol" };
    }
    if (allowed.has(ch) || ch === "'" || ch === "-") {
      chars.push(ch);
    } else if (WHITESPACE_RE.test(ch)) {
      chars.push(" ");
    } else if (SEPARATING_PUNCT.has(ch)) {
      chars.push(" ");
      punctRemoved = true;
    } else if (LETTER_RE.test(ch)) {
      return { normalizer: contract, raw, status: "REVIEW", orth: null, acoustic: null, lexical: null, transformations, reason: "unknown_letter" };
    } else {
      return { normalizer: contract, raw, status: "REVIEW", orth: null, acoustic: null, lexical: null, transformations, reason: "unknown_symbol" };
    }
  }

  let cleaned = chars.join("");
  if (/-{2,}/.test(cleaned)) {
    cleaned = cleaned.replace(/-{2,}/g, " ");
    punctRemoved = true;
  }
  if (/'{2,}/.test(cleaned)) {
    cleaned = cleaned.replace(/'{2,}/g, " ");
    punctRemoved = true;
  }

  const tokens = [];
  for (const rawTok of cleaned.split(/\s+/).filter(Boolean)) {
    const tok = stripEdgeMarks(rawTok);
    if (!tok) {
      punctRemoved = true;
      continue;
    }
    if (tok !== rawTok) punctRemoved = true;
    const parts = tok.replaceAll("'-", " ").replaceAll("-'", " ").split(/\s+/).filter(Boolean);
    for (const sub of parts) {
      const subClean = stripEdgeMarks(sub);
      if (subClean) tokens.push(subClean);
    }
  }

  if (punctRemoved) transformations.push("ponctuation");

  if (!tokens.length) {
    return { normalizer: contract, raw, status: "EMPTY", orth: null, acoustic: null, lexical: null, transformations, reason: "empty" };
  }

  const orth = tokens.join(" ").normalize("NFC");
  if (orth.includes("-")) transformations.push("trait_d_union");
  const hyphenSplit = orth.replaceAll("-", " ").split(/\s+/).filter(Boolean);

  const acousticTokens = [];
  let elisionApplied = false;
  for (const word of hyphenSplit) {
    const { parts, changed } = splitCliticsWord(word);
    acousticTokens.push(...parts);
    if (changed) elisionApplied = true;
  }
  if (elisionApplied) transformations.push("élision");

  const acoustic = acousticTokens.join(" ");
  const lexical = acousticToLexical(acoustic);

  return {
    normalizer: contract,
    raw,
    status: "OK",
    orth,
    acoustic,
    lexical,
    transformations,
    reason: null,
  };
}
