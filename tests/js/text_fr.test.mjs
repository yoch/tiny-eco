import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { CONTRACT_VERSION, CONTRACT_VERSION_NUM, normaliseFr, acousticToLexical, intToFr, ordinalToFr } from "../../js/text_fr.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const casesPath = path.resolve(here, "../fixtures/cas-fr.jsonl");
const cases = fs
  .readFileSync(casesPath, "utf8")
  .split("\n")
  .filter((line) => line.trim())
  .map((line) => JSON.parse(line));

test("fr-v1 contract version", () => {
  assert.equal(CONTRACT_VERSION, "fr-v1");
  assert.equal(cases.length, 28);
});

test("all 28 cas-fr.jsonl acceptance cases match in JS", () => {
  for (const c of cases) {
    const res = normaliseFr(c.raw);
    assert.equal(res.normalizer, "fr-v1", `case ${c.id}`);
    assert.equal(res.raw, c.raw, `case ${c.id}`);
    assert.equal(res.status, c.status, `case ${c.id} (${c.raw})`);
    if (c.status === "OK") {
      assert.equal(res.orth, c.orth, `case ${c.id} orth`);
      assert.equal(res.acoustic, c.acoustic, `case ${c.id} acoustic`);
      assert.equal(res.lexical, c.lexical, `case ${c.id} lexical`);
      assert.equal(res.reason, null, `case ${c.id} reason`);
    } else {
      assert.equal(res.orth, null, `case ${c.id} orth`);
      assert.equal(res.acoustic, null, `case ${c.id} acoustic`);
      assert.equal(res.lexical, null, `case ${c.id} lexical`);
      assert.ok(res.reason && res.reason.length > 0, `case ${c.id} must have a reason`);
    }
  }
});

test("idempotence on canonical representations and acoustic->lexical round-trip", () => {
  for (const c of cases) {
    if (c.status !== "OK") continue;
    const first = normaliseFr(c.raw);
    const againOrth = normaliseFr(first.orth);
    assert.equal(againOrth.status, "OK");
    assert.equal(againOrth.orth, first.orth);
    assert.equal(againOrth.acoustic, first.acoustic);
    assert.equal(againOrth.lexical, first.lexical);

    const againLex = normaliseFr(first.lexical);
    assert.equal(againLex.status, "OK");
    assert.equal(againLex.lexical, first.lexical);
    assert.equal(againLex.acoustic, first.acoustic);

    assert.equal(acousticToLexical(first.acoustic), first.lexical);
  }
});

test("edge cases: NFD, consecutive clitics, unknown letters, isolated apostrophes", () => {
  const nfd = normaliseFr("E\u0301te\u0301 a\u0300 Noe\u0308l");
  assert.equal(nfd.status, "OK");
  assert.equal(nfd.orth, "été à noël");

  const consec = normaliseFr("J’m’en vais d’aujourd’hui");
  assert.equal(consec.status, "OK");
  assert.equal(consec.acoustic, "j' m' en vais d' aujourd'hui");
  assert.equal(consec.lexical, "j'm'en vais d'aujourd'hui");

  const iso = normaliseFr(" ' ’ ");
  assert.equal(iso.status, "EMPTY");
  assert.ok(iso.reason);

  const bad = normaliseFr("Привет");
  assert.equal(bad.status, "REVIEW");
  assert.equal(bad.reason, "unknown_letter");

  const ext = normaliseFr("García à München", { allowExtendedLatin: true });
  assert.equal(ext.status, "OK");
  assert.equal(ext.orth, "garcía à münchen");
});

test("French number verbalizer (fr-v1+num) preserves fr-v1 default and verbalises numbers cleanly", () => {
  assert.equal(normaliseFr("En 2026").status, "REVIEW");
  const r1 = normaliseFr("En 2026, hausse de 3,5 % pour 80 000 € au XXIe siècle.", { verbalizeNumbers: true });
  assert.equal(r1.normalizer, CONTRACT_VERSION_NUM);
  assert.equal(r1.status, "OK");
  assert.equal(r1.lexical, "en deux mille vingt six hausse de trois virgule cinq pour cent pour quatre vingt mille euros au vingt et unième siècle");
  assert.equal(intToFr(80), "quatre-vingts");
  assert.equal(intToFr(80000), "quatre-vingt mille");
  assert.equal(ordinalToFr(1, { feminine: true }), "première");
  assert.equal(ordinalToFr(9), "neuvième");
  assert.equal(normaliseFr("2026 + x @ y", { verbalizeNumbers: true }).status, "REVIEW");
});
