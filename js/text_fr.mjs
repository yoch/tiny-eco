// French text normalisation contract (fr-v1) — JavaScript mirror of src/tiny_eco/text_fr.py.
// Keeps exact parity on NFC/NFD, apostrophe/hyphen harmonisation, clitic splitting,
// lexical reattachment, and explicit REVIEW/EMPTY rejection reasons.

export const CONTRACT_VERSION = "fr-v1";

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

export function normaliseFr(raw, { allowExtendedLatin = false } = {}) {
  if (typeof raw !== "string") {
    throw new TypeError(`Expected string, got ${typeof raw}`);
  }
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

  const allowed = allowExtendedLatin
    ? new Set([...FR_CORE_LETTERS, ...FR_EXTENDED_LATIN])
    : FR_CORE_LETTERS;

  const chars = [];
  let punctRemoved = false;
  for (const ch of s) {
    if (NUMBER_RE.test(ch)) {
      return { normalizer: CONTRACT_VERSION, raw, status: "REVIEW", orth: null, acoustic: null, lexical: null, transformations, reason: "digits" };
    }
    if (SPOKEN_SYMBOLS.has(ch) || CURRENCY_OR_MATH_RE.test(ch)) {
      return { normalizer: CONTRACT_VERSION, raw, status: "REVIEW", orth: null, acoustic: null, lexical: null, transformations, reason: "spoken_symbol" };
    }
    if (allowed.has(ch) || ch === "'" || ch === "-") {
      chars.push(ch);
    } else if (WHITESPACE_RE.test(ch)) {
      chars.push(" ");
    } else if (SEPARATING_PUNCT.has(ch)) {
      chars.push(" ");
      punctRemoved = true;
    } else if (LETTER_RE.test(ch)) {
      return { normalizer: CONTRACT_VERSION, raw, status: "REVIEW", orth: null, acoustic: null, lexical: null, transformations, reason: "unknown_letter" };
    } else {
      return { normalizer: CONTRACT_VERSION, raw, status: "REVIEW", orth: null, acoustic: null, lexical: null, transformations, reason: "unknown_symbol" };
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
    return { normalizer: CONTRACT_VERSION, raw, status: "EMPTY", orth: null, acoustic: null, lexical: null, transformations, reason: "empty" };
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
    normalizer: CONTRACT_VERSION,
    raw,
    status: "OK",
    orth,
    acoustic,
    lexical,
    transformations,
    reason: null,
  };
}
