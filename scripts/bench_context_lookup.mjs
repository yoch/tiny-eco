#!/usr/bin/env node
// Benchmark comparing UTF-8 binary search + Map cache vs precomputed trie context_ids.u16le annex.
// Measures allocated memory, init time, and per-word lookup latency on a synthetic 20,000-word French lexicon.
import { performance } from "node:perf_hooks";
import { WordContext } from "../js/word_context.mjs";
import { WordList, CONTEXT_ID_ABSENT } from "../js/listhead.mjs";
import { buildMiniContextBin } from "../tests/js/helpers.mjs";

const N_WORDS = 20000;
const N_CTX = 12000;
const prefixes = ["été", "cœur", "déjà", "français", "œuf", "à", "élève", "château", "garçon", "noël"];
const words = [];
for (let i = 0; i < N_WORDS; i++) {
  words.push(`${prefixes[i % prefixes.length]}_${i}`);
}
const tsv = words.map((w, i) => `${w}\t${N_WORDS - i}`).join("\n") + "\n";

const { buffer: ctxBuf } = buildMiniContextBin({ words: words.slice(0, N_CTX) });
const table = new WordContext(ctxBuf);

const annex = new Uint16Array(N_WORDS);
for (let i = 0; i < N_WORDS; i++) {
  const cid = table.id(words[i]);
  annex[i] = cid >= 0 ? cid : CONTEXT_ID_ABSENT;
}

const t0 = performance.now();
const wlDirect = new WordList(tsv);
const initDirectMs = performance.now() - t0;

const t1 = performance.now();
const wlAnnex = new WordList(tsv, annex);
const initAnnexMs = performance.now() - t1;

// Pre-resolve terminal nodes as the prefix search already holds `prefix.node`
const queries = [];
for (let i = 0; i < 100000; i++) {
  const w = words[(i * 7919) % N_WORDS];
  queries.push({ word: w, node: wlAnnex.findNode(w) });
}

// 1. Direct UTF-8 binary search + Map cache (as LivePrefixReader.tableId)
const cache = new Map();
const t2 = performance.now();
let sumDirect = 0;
for (let i = 0; i < queries.length; i++) {
  const w = queries[i].word;
  let id = cache.get(w);
  if (id === undefined) {
    if (cache.size >= 65536) cache.clear();
    id = table.id(w);
    cache.set(w, id);
  }
  sumDirect += id;
}
const directCachedMs = performance.now() - t2;

// 2. Direct UTF-8 binary search uncached (cold)
const t3 = performance.now();
let sumCold = 0;
for (let i = 0; i < queries.length; i++) {
  sumCold += table.id(queries[i].word);
}
const directColdMs = performance.now() - t3;

// 3. Precomputed trie annex lookup (O(1) array read)
const t4 = performance.now();
let sumAnnex = 0;
for (let i = 0; i < queries.length; i++) {
  sumAnnex += wlAnnex.contextIdAt(queries[i].node);
}
const annexMs = performance.now() - t4;

if (sumDirect !== sumCold || sumDirect !== sumAnnex) {
  throw new Error(`Checksum mismatch: direct=${sumDirect}, cold=${sumCold}, annex=${sumAnnex}`);
}

console.log(JSON.stringify({
  synthetic_benchmark: true,
  n_lexicon_words: N_WORDS,
  n_context_words: N_CTX,
  n_queries: queries.length,
  trie_nodes: wlAnnex.size,
  trie_cap: wlAnnex.cap,
  memory_bytes_without_annex: wlDirect.memoryBytes(),
  memory_bytes_with_annex: wlAnnex.memoryBytes(),
  annex_extra_bytes: wlAnnex.memoryBytes() - wlDirect.memoryBytes(),
  annex_file_bytes: annex.byteLength,
  init_direct_ms: Number(initDirectMs.toFixed(2)),
  init_annex_ms: Number(initAnnexMs.toFixed(2)),
  lookup_cold_utf8_ns_per_word: Number(((directColdMs * 1e6) / queries.length).toFixed(1)),
  lookup_cached_utf8_ns_per_word: Number(((directCachedMs * 1e6) / queries.length).toFixed(1)),
  lookup_annex_ns_per_word: Number(((annexMs * 1e6) / queries.length).toFixed(1)),
}, null, 2));
