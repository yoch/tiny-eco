import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { HomophoneBiGRU, frHomophoneKey, extractMorphFlags } from "../../js/homophone_bigru.mjs";

test("frHomophoneKey groups true French homophones and rejects false merges", () => {
  const mustSame = [
    ["a", "à"], ["et", "est"], ["son", "sont"], ["on", "ont"], ["ou", "où"],
    ["ce", "se"], ["ces", "ses"], ["ces", "c'est"], ["la", "là"], ["la", "l'a"],
    ["sa", "ça"], ["leur", "leurs"], ["tout", "tous"], ["peu", "peut"],
    ["parlé", "parlée"], ["parlé", "parlés"], ["parlé", "parler"], ["parlé", "parlez"],
    ["parle", "parles"], ["parle", "parlent"], ["grand", "grands"], ["grande", "grandes"],
    ["bon", "bons"], ["bonne", "bonnes"], ["fait", "faits"], ["faite", "faites"],
  ];
  for (const [a, b] of mustSame) {
    assert.equal(frHomophoneKey(a), frHomophoneKey(b), `Expected ${a} == ${b}`);
  }
  const mustDiff = [
    ["le", "les"], ["de", "des"], ["me", "mes"], ["te", "tes"], ["se", "ses"], ["ce", "ces"],
    ["un", "une"], ["bon", "bonne"], ["grand", "grande"], ["petit", "petite"],
    ["fait", "faite"], ["tout", "toute"], ["donc", "dont"], ["pas", "par"],
  ];
  for (const [a, b] of mustDiff) {
    assert.notEqual(frHomophoneKey(a), frHomophoneKey(b), `Unexpected false merge ${a} == ${b}`);
  }
});

test("JS frHomophoneKey matches Python src/tiny_eco/homophone_fr.py on 35+ probes", () => {
  const py = fs.existsSync(".venv/bin/python") ? ".venv/bin/python" : "python3";
  const probes = [
    "a", "à", "as", "et", "est", "es", "ai", "ait", "aient", "ou", "où", "on", "ont",
    "son", "sont", "se", "ce", "ses", "ces", "c'est", "s'est", "la", "là", "l'a",
    "le", "les", "de", "des", "bon", "bonne", "grand", "grande", "petit", "petite",
    "parlé", "parlée", "parlés", "parler", "parlez", "parle", "parlent", "assaisonnés",
    "assaisonné", "glacées", "glacés", "l'archipel", "d'aujourd'hui", "donc", "dont",
  ];
  const res = spawnSync(py, [
    "-c",
    `import json, sys; sys.path.insert(0, "src"); from tiny_eco.homophone_fr import fr_homophone_key; ws = json.loads(sys.argv[1]); print(json.dumps([fr_homophone_key(w) for w in ws]))`,
    JSON.stringify(probes),
  ], { encoding: "utf8" });
  if (res.status !== 0) return; // skip if python env unavailable
  const pyKeys = JSON.parse(res.stdout);
  for (let i = 0; i < probes.length; i++) {
    assert.equal(frHomophoneKey(probes[i]), pyKeys[i], `Parity mismatch for ${probes[i]}`);
  }
});

test("extractMorphFlags encodes French inflectional features deterministically", () => {
  const out = new Float32Array(16);
  extractMorphFlags("parlées", out, 0);
  assert.equal(out[0], 1); // ends s
  assert.equal(out[6], 1); // ends ées
  assert.equal(out[15], 1); // len >= 7
  extractMorphFlags("c'est", out, 0);
  assert.equal(out[13], 1); // has apostrophe
});

test("HomophoneBiGRU binary parity with Python and custom domain-term protection", () => {
  const py = fs.existsSync(".venv/bin/python") ? ".venv/bin/python" : "python3";
  const tmpBin = path.join("/tmp", `tiny_eco_test_bigru_${process.pid}.bin`);
  const script = `
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, "src")
from tiny_eco.homophone_fr import ClozeHomophoneBiGRU, HomophoneVocab, BOS_ID, EOS_ID, export_int8_binary, load_int8_binary
torch.manual_seed(7)
words = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "il", "a", "à", "et", "est", "son", "sont", "vibravox", "parlé", "parler"]
sufs = ["", "s", "e", "é", "er", "ent", "t"]
lex_counts = {"il": 5000, "a": 4000, "à": 4500, "et": 6000, "est": 5500, "son": 2000, "sont": 2200, "vibravox": 100, "parlé": 800, "parler": 900}
tot = sum(lex_counts.values())
import math
lex_lu = {w: math.log(c / tot) for w, c in lex_counts.items()}
classes = {"H_A": ["à", "a"], "H_E": ["et", "est"], "H_SON": ["sont", "son"], "PARLE": ["parler", "parlé"]}
vocab = HomophoneVocab(words, sufs, lex_lu, lex_counts, classes)
m = ClozeHomophoneBiGRU(num_words=len(words), num_suffixes=len(sufs), word_dim=16, suf_dim=8, morph_dim=8, hidden_dim=16, num_layers=2, proj_dim=12, ctx_mlp_dim=20, dropout=0.0).eval()
info = export_int8_binary(m, vocab, Path(sys.argv[1]))
m2, _, _, _ = load_int8_binary(Path(sys.argv[1]))
sent = ["il", "a", "parlé", "et", "son", "vibravox"]
wids = [BOS_ID] + [vocab.word_to_id.get(w, 1) for w in sent] + [EOS_ID]
sids = [0] + [vocab.encode_word(w)[1] for w in sent] + [0]
morphs = [[0.0]*16] + [vocab.encode_word(w)[2] for w in sent] + [[0.0]*16]
with torch.no_grad():
    q = m2.encode_cloze(torch.tensor([wids]), torch.tensor([sids]), torch.tensor([morphs]), torch.tensor([len(sent)]))[0]
print(json.dumps({"bytes": info["bytes"], "q": q.reshape(-1).tolist(), "lex_counts": lex_counts}))
`;
  try {
    const res = spawnSync(py, ["-c", script, tmpBin], { encoding: "utf8" });
    if (res.status !== 0) {
      throw new Error(`Python helper failed: ${res.stderr}`);
    }
    const ref = JSON.parse(res.stdout);
    const bin = fs.readFileSync(tmpBin);
    const model = new HomophoneBiGRU(bin, ref.lex_counts);
    const sent = ["il", "a", "parlé", "et", "son", "vibravox"];
    const qJs = model.encodeCloze(sent);
    assert.equal(qJs.length, ref.q.length);
    let maxDiff = 0;
    for (let i = 0; i < qJs.length; i++) maxDiff = Math.max(maxDiff, Math.abs(qJs[i] - ref.q[i]));
    assert.ok(maxDiff < 1e-4, `JS vs Python encodeCloze maxDiff=${maxDiff} >= 1e-4`);

    // Zero-leakage check in JS: mutating position 2 must NOT change q[2]
    const sentMut = ["il", "a", "parler", "et", "son", "vibravox"];
    const qMut = model.encodeCloze(sentMut);
    const P = model.cfg.proj_dim;
    let samePosDiff = 0;
    for (let p = 0; p < P; p++) samePosDiff = Math.max(samePosDiff, Math.abs(qJs[2 * P + p] - qMut[2 * P + p]));
    assert.ok(samePosDiff < 1e-6, `Zero-leakage violated in JS: ${samePosDiff}`);

    // Protected custom domain terms must NEVER be rewritten even at tau=0
    const { words: outProt } = model.resolveHomophones(sent, { tau: 0.0, protectedWords: ["a", "et", "son", "parlé", "vibravox"] });
    assert.deepEqual(outProt, sent);
  } finally {
    if (fs.existsSync(tmpBin)) fs.unlinkSync(tmpBin);
  }
});
