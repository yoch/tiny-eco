#!/usr/bin/env node
// LOT D: time and decision parity of the homophone stack on a saved N-best file.
// usage: bench_bigru_stack.mjs NBEST.jsonl SYSTEM BIGRU.bin WORDS.tsv.gz OUT.json [--impl other/homophone_bigru.mjs]
// `--impl` runs another copy of the module (the pre-optimisation one) in its only mode; its texts are the reference.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { gunzipSync } from "node:zlib";
const argv = process.argv.slice(2);
const k = argv.indexOf("--impl");
const impl = k < 0 ? null : argv.splice(k, 2)[1];
const [nbest, system, bin, words, out] = argv;
const { HomophoneBiGRU, parseWordsTsvCounts, applyHomophoneStack } =
  await import(impl ? pathToFileURL(path.resolve(impl)) : new URL("../js/homophone_bigru.mjs", import.meta.url));
const rows = fs.readFileSync(nbest, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).systems[system]);
const counts = parseWordsTsvCounts(gunzipSync(fs.readFileSync(words)).toString("utf8"));
const W = { wHom: 0, wGen: 0.5, wFin: 0.3, tau: 2.5, minWordCount: 25 };
const modes = impl ? { D0_before: {} } : {
  D1_js: { useTrie: false, useWasm: false }, D1_D2_js_trie: { useTrie: true, useWasm: false },
  D1_D2_D3_wasm_trie: { useTrie: true, useWasm: true }, wasm_trie_nbest4: { useTrie: true, useWasm: true, maxCandidates: 4 },
};
const res = {};
for (const [name, opt] of Object.entries(modes)) {
  const g = new HomophoneBiGRU(fs.readFileSync(bin), counts); // fresh caches for every mode
  if (opt.useWasm && !g.attachWasm(fs.readFileSync(new URL("../js/homophone_bigru.wasm", import.meta.url)))) throw new Error("no WASM");
  for (const r of rows.slice(0, 20)) applyHomophoneStack(g, r.candidates, r.final_text, { ...W, ...opt });
  const t = performance.now();
  const texts = rows.map((r) => applyHomophoneStack(g, r.candidates, r.final_text, { ...W, ...opt }).text);
  res[name] = { ms: Number((performance.now() - t).toFixed(1)), texts };
  console.error(name, res[name].ms);
}
fs.writeFileSync(out, JSON.stringify(res));
