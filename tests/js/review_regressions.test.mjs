import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { CliticDisplayStream, acousticToLexical } from "../../js/text_fr.mjs";
import { C32_VERSION, assignC32Class, resolveClassMapper } from "../../js/c32_classes.mjs";
import { WordList } from "../../js/listhead.mjs";
import { WordContext } from "../../js/word_context.mjs";
import { FilePrefixHead } from "../../js/file_prefix.mjs";
import { LivePrefixReader } from "../../js/live_prefix.mjs";
import { makeZeroHead, buildMiniContextBin } from "./helpers.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "../..");

test("CliticDisplayStream reattaches French clitics seamlessly across word and partial-word deltas", () => {
  const s = new CliticDisplayStream();
  const chunks = ["qu'", " est", " ce", " qu'", " il", " a", " dit", " d'", " aujourd'hui", " jusqu'", " à", " l'", " école"];
  let out = "";
  for (const ch of chunks) out += s.pushFinal(ch);
  assert.equal(out, "qu'est ce qu'il a dit d'aujourd'hui jusqu'à l'école");
  assert.equal(out, acousticToLexical(chunks.join("")));

  // Silence chunk between clitic and following word must not break reattachment
  const s2 = new CliticDisplayStream();
  let out2 = "";
  out2 += s2.pushFinal("l'");
  out2 += s2.pushFinal("");
  assert.equal(s2.formatPending(" homme"), "homme");
  out2 += s2.pushFinal(" homme");
  assert.equal(out2, "l'homme");

  // Partial-word PieceText deltas (Core profile): ["j", "usqu'", " à"] -> "jusqu'à"
  const s3 = new CliticDisplayStream();
  assert.equal(s3.pushFinal("j") + s3.pushFinal("usqu'") + s3.pushFinal(" à"), "jusqu'à");

  // Non-clitic word ending in a clitic-like suffix must NOT be falsely joined: ["fo", "l'", " autre"] -> "fol' autre"
  const s4 = new CliticDisplayStream();
  assert.equal(s4.pushFinal("fo") + s4.pushFinal("l'") + s4.pushFinal(" autre"), "fol' autre");
});

test("JS assignC32Class matches c32-fr-v2 reference map (and Python when .venv is present)", () => {
  assert.equal(C32_VERSION, "c32-fr-v2");
  const expected = {
    ornithorynques: "__c32_noun_pl_s__",
    nagent: "__c32_verb_pl3__",
    porte: "__c32_ambig__",
    marche: "__c32_ambig__",
    rapidement: "__c32_adv_ment__",
    parler: "__c32_verb_inf_er__",
    finir: "__c32_verb_inf_ir__",
    prendre: "__c32_verb_inf_re__",
    mangeons: "__c32_verb_pl1__",
    chantez: "__c32_verb_pl2__",
    disait: "__c32_verb_impf__",
    parlera: "__c32_verb_fut__",
    chantant: "__c32_verb_ant__",
    "chanté": "__c32_verb_pp_m__",
    "monté": "__c32_verb_pp_m__",
    "mangés": "__c32_verb_pp_pl__",
    "mangée": "__c32_verb_pp_f__",
    "mangé": "__c32_verb_pp_m__",
    nation: "__c32_noun_f_tion__",
    nations: "__c32_noun_f_pl__",
    "préoccupations": "__c32_noun_f_pl__",
    chanteur: "__c32_noun_m_eur__",
    chanteurs: "__c32_noun_m_pl__",
    heureuse: "__c32_adj_f_sg__",
    heureuses: "__c32_adj_f_pl__",
    "généreux": "__c32_adj_m_sg__",
    actifs: "__c32_adj_m_pl__",
    "écoles": "__c32_noun_pl_s__",
    table: "__c32_noun_f_e__",
    chat: "__c32_noun_m_sg__",
    "l'": "__c32_clitic__",
    "jusqu'": "__c32_clitic__",
    "aujourd'hui": "__c32_oov_lex__",
    "presqu'île": "__c32_noun_f_e__",
    "œuf": "__c32_noun_m_sg__",
  };
  for (const [w, cls] of Object.entries(expected)) {
    assert.equal(assignC32Class(w), cls, `C32 mismatch for word "${w}"`);
  }
  const pyBin = path.join(ROOT, ".venv/bin/python");
  if (fs.existsSync(pyBin)) {
    const pyOut = execFileSync(
      pyBin,
      [
        "-c",
        "import json, sys; sys.path.insert(0, 'context'); from c32_classes import assign_c32_class; " +
          "ws = json.loads(sys.argv[1]); print(json.dumps({w: assign_c32_class(w) for w in ws}, ensure_ascii=False))",
        JSON.stringify(Object.keys(expected)),
      ],
      { cwd: ROOT, encoding: "utf8" },
    );
    const pyMap = JSON.parse(pyOut);
    for (const w of Object.keys(expected)) {
      assert.equal(assignC32Class(w), pyMap[w], `Python/JS C32 mismatch for word "${w}"`);
    }
  }
  assert.equal(typeof resolveClassMapper(C32_VERSION), "function");
  assert.throws(() => resolveClassMapper("unknown-v99"), /Unsupported/);
});

test("Exported C32 card activates class_table fallback automatically in LivePrefixReader", () => {
  const pieces = ["<pad>", "<unk>", "▁l", "e", "s", "▁o", "r", "n", "i", "t", "h", "y", "q", "u", "a", "g"];
  const { meta, buffer } = makeZeroHead(pieces.length);
  const words = new WordList("les\t100\nornithorynques\t2\nnagent\t50\n");
  const { buffer: ctxBin } = buildMiniContextBin({
    words: ["les", "nagent", "__c32_noun_pl_s__"],
    pairs: [["les", "__c32_noun_pl_s__", 10, -2]],
    leaves: [["__c32_noun_pl_s__", "nagent", 12]],
  });
  const ctx = new WordContext(ctxBin);
  const reader = new LivePrefixReader(meta, buffer, pieces, words, {});
  reader.useContext(ctx, { class_table: C32_VERSION });

  // "ornithorynques" is listed in words.tsv.gz, absent from explicit context.bin, so resolves via c32-fr-v1!
  const clsId = ctx.id("__c32_noun_pl_s__");
  assert.ok(clsId >= 0);
  assert.equal(reader.tableId("ornithorynques", true), clsId);
  assert.equal(reader.wordContext.stats.classFallbacks, 1);
  // Truly unlisted OOV word MUST stay -1 (never receives a class ID)
  assert.equal(reader.tableId("zzzzinconnuxxxx", false), -1);
});

test("FilePrefixHead.readWithNBest validates beam/shortlist/nbest and preserves production fileTop1", () => {
  const pieces = ["<pad>", "<unk>", "▁a", "▁b", "c"];
  const { meta, buffer } = makeZeroHead(pieces.length);
  const words = new WordList("a\t10\nb\t10\nac\t10\n");
  const head = new FilePrefixHead(meta, buffer, pieces, words, {});
  const steps = 3;
  const logits = new Float32Array(steps * pieces.length).fill(-2);
  logits[0 * pieces.length + 2] = 2.0; // ▁a
  logits[1 * pieces.length + 0] = 2.0; // blank
  logits[2 * pieces.length + 0] = 2.0; // blank
  const rows = new Float32Array(steps * meta.row_size);

  assert.throws(() => head.readWithNBest(logits, rows, steps, { nbest: 0 }), RangeError);
  assert.throws(() => head.readWithNBest(logits, rows, steps, { beam: 0 }), RangeError);
  assert.throws(() => head.readWithNBest(logits, rows, steps, { beam: -3 }), RangeError);
  assert.throws(() => head.readWithNBest(logits, rows, steps, { shortlist: 0 }), RangeError);
  assert.throws(() => head.readWithNBest(logits, rows, steps, { shortlist: 1.5 }), RangeError);
  assert.throws(() => head.readWithNBest(logits, rows, steps, { shortlist: Number.NaN }), RangeError);

  const res = head.readWithNBest(logits, rows, steps, { nbest: 4, beam: 2, shortlist: 3 });
  assert.equal(res.text, "a");
  assert.equal(res.diagnosticText, "a");
  assert.ok(Array.isArray(res.nbest.candidates));
  assert.ok(res.nbest.candidates.length >= 1);
});
