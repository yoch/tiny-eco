// C32 deterministic French word-class mapping (JavaScript mirror of context/c32_classes.py).
// Used when loading a C32 context table (class_table: "c32-fr-v1") without an annex or for live fallback.

export const C32_VERSION = "c32-fr-v2";

const AMBIGUOUS_FORMS = new Set([
  "porte", "portes", "marche", "marches", "ferme", "fermes", "cour", "cours",
  "compte", "comptes", "place", "places", "charge", "charges", "garde", "gardes",
  "passe", "passes", "reste", "restes", "forme", "formes", "montre", "montres",
  "aide", "aides", "change", "changes", "coupe", "coupes", "visite", "visites",
  "travaille", "sonne", "lit", "fait", "faits", "est", "son", "ton", "parle",
]);

const ALPHA_RE = /^\p{L}+$/u;
const endsAny = (w, suffixes) => suffixes.some((s) => w.endsWith(s));

export function isC32PseudoSymbol(token) {
  return typeof token === "string" && token.startsWith("__c32_") && token.endsWith("__");
}

export function assignC32Class(word, properNouns = null) {
  const w = word.normalize("NFC").toLowerCase().trim();
  if (!w) return "__c32_oov_lex__";
  if (properNouns?.has(w)) return "__c32_propn__";
  if (w.endsWith("'")) return "__c32_clitic__";
  if (AMBIGUOUS_FORMS.has(w)) return "__c32_ambig__";
  if (w.length > 5 && w.endsWith("ment")) return "__c32_adv_ment__";
  if (w.length > 5 && endsAny(w, ["tions", "sions"])) return "__c32_noun_f_pl__";
  if (w.length > 4 && endsAny(w, ["aient", "eront", "iront", "ent"])) return "__c32_verb_pl3__";
  if (w.length > 4 && w.endsWith("ons")) return "__c32_verb_pl1__";
  if (w.length > 3 && w.endsWith("ez")) return "__c32_verb_pl2__";
  if (w.length > 4 && endsAny(w, ["ais", "ait"])) return "__c32_verb_impf__";
  if (w.length > 5 && endsAny(w, ["erai", "era", "erait", "irai", "ira"])) return "__c32_verb_fut__";
  if (w.length > 4 && w.endsWith("ant")) return "__c32_verb_ant__";
  if (w.length > 3 && endsAny(w, ["ées", "és"])) return "__c32_verb_pp_pl__";
  if (w.length > 3 && endsAny(w, ["ée", "ie", "ue"])) return "__c32_verb_pp_f__";
  if (w.length > 3 && w.endsWith("é")) return "__c32_verb_pp_m__";
  if (w.length > 3 && w.endsWith("er")) return "__c32_verb_inf_er__";
  if (w.length > 3 && endsAny(w, ["ir", "oir"])) return "__c32_verb_inf_ir__";
  if (w.length > 3 && w.endsWith("re")) return "__c32_verb_inf_re__";
  if (w.length > 5 && endsAny(w, ["tés", "ures", "ences", "ances"])) return "__c32_noun_f_pl__";
  if (w.length > 4 && endsAny(w, ["tion", "sion", "té", "ure", "ence", "ance"])) return "__c32_noun_f_tion__";
  if (w.length > 5 && endsAny(w, ["eurs", "ismes", "istes", "ages", "eaux", "aux"])) return "__c32_noun_m_pl__";
  if (w.length > 4 && endsAny(w, ["eur", "isme", "iste", "age", "eau"])) return "__c32_noun_m_eur__";
  if (w.length > 5 && endsAny(w, ["euses", "ives", "elles", "ennes", "iques"])) return "__c32_adj_f_pl__";
  if (w.length > 4 && endsAny(w, ["euse", "ive", "elle", "enne", "ique"])) return "__c32_adj_f_sg__";
  if (w.length > 4 && endsAny(w, ["ifs", "els", "ens"])) return "__c32_adj_m_pl__";
  if (w.length > 3 && endsAny(w, ["eux", "if", "el", "en", "al"])) return "__c32_adj_m_sg__";
  if (w.length > 2 && endsAny(w, ["s", "x"])) return "__c32_noun_pl_s__";
  if (w.length > 2 && w.endsWith("e")) return "__c32_noun_f_e__";
  if (ALPHA_RE.test(w)) return "__c32_noun_m_sg__";
  return "__c32_oov_lex__";
}

export function resolveClassMapper(classTable) {
  if (!classTable) return null;
  if (classTable === C32_VERSION) return (word) => assignC32Class(word);
  throw new Error(`Unsupported context class_table: ${classTable}`);
}
