#!/usr/bin/env node
// S2.2 full decoder ladder & Oracle@8 / Oracle@32 evaluator on identical ONNX (logits, rows).
//
// Reads dev splits directly from prepared `.index.json` + `.mel.u8` / `.mel.f16` (raw log-mel;
// the exported ONNX graph embeds its own mean/std normalization), runs the real ONNX encoder ONCE
// per clip in single-threaded WASM mode, and evaluates on the EXACT SAME (logits, rows):
//   1. greedy_ctc          : raw CTC argmax (no head, no beam, no lexicon, no LM)
//   2. head2_greedy        : 2-piece context HeadReader greedy (Core profile equivalent)
//   3. head2_beam_w3_nolm  : LivePrefixReader beam=3, no word list, no context table
//   4. head2_beam_w16_nolm : LivePrefixReader beam=16, no word list, no context table (same beam as C0/C32!)
//   5. head2_wordlist_w3   : FilePrefixHead + words.tsv.gz, no context table, beam=3
//   6. head2_wordlist_w16  : FilePrefixHead + words.tsv.gz, no context table, beam=16
//   7. head2_c0            : Production FilePrefixHead + words.tsv.gz + C0 context.bin (beam=16)
//   8. head2_c0_reduced    : Optional C0-reduced (<=65,502 explicit words) control table
//   9. head2_c32           : Optional C32 (<=65,502 explicit words + 32 deterministic classes)
//  10. oracle_8            : readWithNBest(nbest=8, beam=16, shortlist=12) -> top1 & oracle@8
//  11. oracle_32           : readWithNBest(nbest=32, beam=128, shortlist=32) -> top1, oracle@8_from_32, oracle@32
//                            (asserts oracle@32 <= oracle@8_from_32 <= top1_from_32 on the same ordered list!)
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import * as ort from "onnxruntime-web";
import { greedyIds, piecesToText } from "../js/eco.js";
import { HeadReader } from "../js/head.mjs";
import { WordList } from "../js/listhead.mjs";
import { FilePrefixHead } from "../js/file_prefix.mjs";
import { LivePrefixReader } from "../js/live_prefix.mjs";
import { WordContext } from "../js/word_context.mjs";
import { exactProjection } from "../js/head_projection.mjs";
import { acousticToLexical } from "../js/text_fr.mjs";

const N_MELS = 80;
const MEL_U8_OFFSET = 23.1;
const MEL_U8_SCALE = 7.0;

const whole = (bytes) => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);

function parseArgs(argv) {
  const out = { splits: [], graph: "fp16", maxClips: 0, oracle32MaxClips: 80, threads: 1, simd: true, skipOracle32: false, classTable: "c32-fr-v2" };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--model") out.model = argv[++i];
    else if (a === "--data") out.data = argv[++i];
    else if (a === "--splits") {
      while (i + 1 < argv.length && !argv[i + 1].startsWith("--")) out.splits.push(argv[++i]);
    } else if (a === "--graph") out.graph = argv[++i];
    else if (a === "--max-clips") out.maxClips = parseInt(argv[++i], 10);
    else if (a === "--oracle32-max-clips") out.oracle32MaxClips = parseInt(argv[++i], 10);
    else if (a === "--words") out.words = argv[++i];
    else if (a === "--c0") out.c0 = argv[++i];
    else if (a === "--c0-ids") out.c0Ids = argv[++i];
    else if (a === "--c0-reduced") out.c0Reduced = argv[++i];
    else if (a === "--c0-reduced-ids") out.c0ReducedIds = argv[++i];
    else if (a === "--c32") out.c32 = argv[++i];
    else if (a === "--c32-ids") out.c32Ids = argv[++i];
    else if (a === "--class-table") out.classTable = argv[++i];
    else if (a === "--skip-oracle32") out.skipOracle32 = true;
    else if (a === "--no-simd") out.simd = false;
    else if (a === "--out") out.out = argv[++i];
    else if (a === "--per-clip-out") out.perClipOut = argv[++i];
    else throw new Error(`Unknown arg: ${a}`);
  }
  if (!out.model || !out.data || out.splits.length === 0) {
    throw new Error("Usage: node scripts/eval_s2_decoder_ablation.mjs --model DIR --data FEATS --splits S1 [S2 ...] [--out JSON] [--per-clip-out JSONL]");
  }
  return out;
}

function f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function loadSplitMel(dataDir, splitName) {
  const idxPath = path.join(dataDir, `${splitName}.index.json`);
  const items = JSON.parse(fs.readFileSync(idxPath, "utf8"));
  const f16Path = path.join(dataDir, `${splitName}.mel.f16`);
  const u8Path = path.join(dataDir, `${splitName}.mel.u8`);
  const isF16 = fs.existsSync(f16Path);
  const raw = fs.readFileSync(isF16 ? f16Path : u8Path);
  const u16 = isF16 ? new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2) : null;
  const u8 = isF16 ? null : new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);

  return {
    items,
    readMel(item) {
      const n = item.n;
      const off = item.off * N_MELS;
      const total = n * N_MELS;
      const out = new Float32Array(total);
      if (isF16) {
        for (let i = 0; i < total; i++) out[i] = f16ToF32(u16[off + i]);
      } else {
        for (let i = 0; i < total; i++) out[i] = u8[off + i] / MEL_U8_SCALE - MEL_U8_OFFSET;
      }
      return out;
    },
  };
}

function wordEditDistance(aWords, bWords) {
  const m = aWords.length, n = bWords.length;
  const prev = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    let diag = prev[0];
    prev[0] = i;
    for (let j = 1; j <= n; j++) {
      const cur = prev[j];
      const cost = aWords[i - 1] === bWords[j - 1] ? 0 : 1;
      prev[j] = Math.min(prev[j] + 1, prev[j - 1] + 1, diag + cost);
      diag = cur;
    }
  }
  return prev[n];
}

function splitWords(s) {
  const t = (s || "").trim();
  return t ? t.split(/\s+/) : [];
}

function loadWasmModule(card, simd) {
  if (!simd || !card.simd?.file) return null;
  const wasmUrl = new URL(`../js/${card.simd.file}`, import.meta.url);
  if (!fs.existsSync(wasmUrl)) return null;
  return new WebAssembly.Module(fs.readFileSync(wasmUrl));
}

function attachWasm(prefixReader, wasmMod) {
  if (wasmMod) exactProjection(prefixReader, wasmMod, { strict: false });
}

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  const modelDir = path.resolve(cfg.model);
  const dataDir = path.resolve(cfg.data);
  const card = JSON.parse(fs.readFileSync(path.join(modelDir, "model.json"), "utf8"));
  const headWeights = whole(fs.readFileSync(path.join(modelDir, card.head.file)));
  const usingBundledWords = !cfg.words;
  const usingBundledC0 = !cfg.c0;
  const wordsPath = cfg.words ? path.resolve(cfg.words) : path.join(modelDir, card.words.file);
  const wordsText = gunzipSync(fs.readFileSync(wordsPath)).toString("utf8");
  const c0BinPath = cfg.c0 ? path.resolve(cfg.c0) : (card.context?.file ? path.join(modelDir, card.context.file) : null);
  // P2 guard: ONLY reuse the model's bundled annex when BOTH bundled words and bundled C0 are used!
  const c0AnnexPath = cfg.c0Ids
    ? path.resolve(cfg.c0Ids)
    : (usingBundledWords && usingBundledC0 && card.context_ids?.file ? path.join(modelDir, card.context_ids.file) : null);
  const c0Annex = c0AnnexPath ? new Uint16Array(whole(fs.readFileSync(c0AnnexPath))) : null;
  const c0Words = new WordList(wordsText, c0Annex);
  const plainWords = new WordList(wordsText, null);
  const c0Table = c0BinPath ? new WordContext(whole(fs.readFileSync(c0BinPath))) : null;
  const wasmMod = loadWasmModule(card, cfg.simd);

  const filePenalty = card.file_reader?.blank_penalty ?? card.head.no_sound_score;

  // Build every rung of the decoder ladder cleanly with isolated state
  const headGreedy = new HeadReader({ ...card.head, no_sound_score: filePenalty }, headWeights);
  const beamNoLm = new LivePrefixReader({ ...card.head, no_sound_score: filePenalty }, headWeights, card.pieces, plainWords, card.words);
  attachWasm(beamNoLm, wasmMod);

  const fileNoLmW3 = new FilePrefixHead(card.head, headWeights, card.pieces, plainWords, card.words, filePenalty);
  attachWasm(fileNoLmW3.prefix, wasmMod);

  const fileNoLmW16 = new FilePrefixHead(card.head, headWeights, card.pieces, plainWords, card.words, filePenalty);
  fileNoLmW16.prefix.searchWidth = 16;
  attachWasm(fileNoLmW16.prefix, wasmMod);

  let fileC0 = null;
  if (c0Table) {
    fileC0 = new FilePrefixHead(card.head, headWeights, card.pieces, c0Words, card.words, filePenalty);
    fileC0.useContext(c0Table, card.context);
    attachWasm(fileC0.prefix, wasmMod);
  }

  let fileC0Red = null;
  if (cfg.c0Reduced) {
    const redAnnex = cfg.c0ReducedIds ? new Uint16Array(whole(fs.readFileSync(path.resolve(cfg.c0ReducedIds)))) : null;
    const redWords = new WordList(wordsText, redAnnex);
    const redTable = new WordContext(whole(fs.readFileSync(path.resolve(cfg.c0Reduced))));
    fileC0Red = new FilePrefixHead(card.head, headWeights, card.pieces, redWords, card.words, filePenalty);
    fileC0Red.useContext(redTable, { ...card.context, use_annex_ids: Boolean(redAnnex), class_table: null });
    attachWasm(fileC0Red.prefix, wasmMod);
  }

  let fileC32 = null;
  if (cfg.c32) {
    const c32Annex = cfg.c32Ids ? new Uint16Array(whole(fs.readFileSync(path.resolve(cfg.c32Ids)))) : null;
    const c32Words = new WordList(wordsText, c32Annex);
    const c32Table = new WordContext(whole(fs.readFileSync(path.resolve(cfg.c32))));
    fileC32 = new FilePrefixHead(card.head, headWeights, card.pieces, c32Words, card.words, filePenalty);
    fileC32.useContext(c32Table, { ...card.context, use_annex_ids: Boolean(c32Annex), class_table: cfg.classTable });
    attachWasm(fileC32.prefix, wasmMod);
  }

  ort.env.wasm.numThreads = cfg.threads;
  const onnxBytes = fs.readFileSync(path.join(modelDir, card.files[cfg.graph]));
  const session = await ort.InferenceSession.create(onnxBytes, { executionProviders: ["wasm"] });

  const systems = [
    "greedy_ctc",
    "head2_greedy",
    "head2_beam_w3_nolm",
    "head2_beam_w16_nolm",
    "head2_wordlist_w3",
    "head2_wordlist_w16",
    ...(fileC0 ? ["head2_c0_beam_only", "head2_c0"] : []),
    ...(fileC0Red ? ["head2_c0_reduced"] : []),
    ...(fileC32 ? ["head2_c32"] : []),
  ];

  const bySplit = {};
  const perClipLines = [];
  const toLex = (t) => (card.lang === "fr" ? acousticToLexical(t) : t.trim());

  for (const splitName of cfg.splits) {
    const split = loadSplitMel(dataDir, splitName);
    // Load optional speaker_id metadata from companion .provenance.jsonl (e.g. cv_fr_dev-dev.provenance.jsonl)
    const speakerById = new Map();
    const provPath = path.join(dataDir, `${splitName}.provenance.jsonl`);
    if (fs.existsSync(provPath)) {
      for (const ln of fs.readFileSync(provPath, "utf8").split("\n")) {
        if (!ln.trim()) continue;
        const rec = JSON.parse(ln);
        if (rec.id && rec.speaker_id) speakerById.set(String(rec.id), String(rec.speaker_id));
      }
    }
    const items = cfg.maxClips > 0 ? split.items.slice(0, cfg.maxClips) : split.items;
    const acc = {};
    for (const s of systems) acc[s] = { err: 0, words: 0, ms: 0 };
    const oracle = {
      o8: { top1Err: 0, oracle8Err: 0, words: 0, ms: 0, effectiveK: 0 },
      o32: { top1Err: 0, oracle8From32Err: 0, oracle32Err: 0, words: 0, ms: 0, effectiveK: 0 },
    };
    let audioS = 0;
    let encMs = 0;

    for (let idx = 0; idx < items.length; idx++) {
      const it = items[idx];
      const melData = split.readMel(it);
      audioS += it.n / 100.0;
      const input = new ort.Tensor("float32", melData, [1, it.n, N_MELS]);
      const tEnc0 = performance.now();
      const res = await session.run({ mel: input });
      encMs += performance.now() - tEnc0;
      const logits = res.logits.data;
      const rows = res.rows.data;
      const [, steps, vocab] = res.logits.dims;

      const refLex = toLex(it.text);
      const refWords = splitWords(refLex);
      const preds = {};

      // 1. greedy_ctc
      let t0 = performance.now();
      preds.greedy_ctc = toLex(piecesToText(greedyIds(logits, steps, vocab, 0), card));
      acc.greedy_ctc.ms += performance.now() - t0;

      // 2. head2_greedy
      t0 = performance.now();
      preds.head2_greedy = toLex(piecesToText(headGreedy.read(logits, rows, steps), card));
      acc.head2_greedy.ms += performance.now() - t0;

      // 3. head2_beam_w3_nolm
      t0 = performance.now();
      preds.head2_beam_w3_nolm = toLex(piecesToText(beamNoLm.readHead(logits, rows, steps, null, null, { beam: 3, shortlist: 12 }), card));
      acc.head2_beam_w3_nolm.ms += performance.now() - t0;

      // 4. head2_beam_w16_nolm
      t0 = performance.now();
      preds.head2_beam_w16_nolm = toLex(piecesToText(beamNoLm.readHead(logits, rows, steps, null, null, { beam: 16, shortlist: 12 }), card));
      acc.head2_beam_w16_nolm.ms += performance.now() - t0;

      // 5. head2_wordlist_w3
      t0 = performance.now();
      preds.head2_wordlist_w3 = toLex(fileNoLmW3.textOf(fileNoLmW3.read(logits, rows, steps)));
      acc.head2_wordlist_w3.ms += performance.now() - t0;

      // 6. head2_wordlist_w16
      t0 = performance.now();
      preds.head2_wordlist_w16 = toLex(fileNoLmW16.textOf(fileNoLmW16.read(logits, rows, steps)));
      acc.head2_wordlist_w16.ms += performance.now() - t0;

      // 7. head2_c0_beam_only (C0 prefix search BEFORE applyWordList) and head2_c0 (with applyWordList)
      if (fileC0) {
        t0 = performance.now();
        const c0BeamIds = fileC0.prefix.readHead(logits, rows, steps, null, null, null);
        preds.head2_c0_beam_only = toLex(piecesToText(c0BeamIds, card));
        acc.head2_c0_beam_only.ms += performance.now() - t0;

        t0 = performance.now();
        preds.head2_c0 = toLex(fileC0.textOf(fileC0.read(logits, rows, steps)));
        acc.head2_c0.ms += performance.now() - t0;
      }

      // 8. head2_c0_reduced
      if (fileC0Red) {
        t0 = performance.now();
        preds.head2_c0_reduced = toLex(fileC0Red.textOf(fileC0Red.read(logits, rows, steps)));
        acc.head2_c0_reduced.ms += performance.now() - t0;
      }

      // 9. head2_c32
      if (fileC32) {
        t0 = performance.now();
        preds.head2_c32 = toLex(fileC32.textOf(fileC32.read(logits, rows, steps)));
        acc.head2_c32.ms += performance.now() - t0;
      }

      for (const s of systems) {
        acc[s].err += wordEditDistance(refWords, splitWords(preds[s]));
        acc[s].words += refWords.length;
      }

      // 10. Oracle@8 (beam=16, shortlist=12) — time single N-best prefix pass directly (no discarded production rerun)
      const oracleReader = fileC0 ?? fileNoLmW16;
      t0 = performance.now();
      oracleReader.prefix.cache = oracleReader.cache;
      const diag8Ids = oracleReader.prefix.readHead(logits, rows, steps, null, null, { nbest: 8, beam: 16, shortlist: 12, metric: "lexical" });
      oracle.o8.ms += performance.now() - t0;
      const cands8 = oracleReader.prefix.lastNBest?.candidates ?? [];
      const top1_8 = cands8.length > 0 ? cands8[0].lexicalText : toLex(piecesToText(diag8Ids, card));
      const top1Err8 = wordEditDistance(refWords, splitWords(top1_8));
      let min8 = top1Err8;
      let best8Text = top1_8;
      for (const c of cands8.slice(0, 8)) {
        const d = wordEditDistance(refWords, splitWords(c.lexicalText));
        if (d < min8) {
          min8 = d;
          best8Text = c.lexicalText;
        }
      }
      oracle.o8.top1Err += top1Err8;
      oracle.o8.oracle8Err += min8;
      oracle.o8.words += refWords.length;
      oracle.o8.effectiveK += cands8.length;

      // 11. Oracle@32 (beam=128, shortlist=32) — verifies oracle@32 <= oracle@8_from_32 <= top1_from_32 on SAME ordered list
      if (!cfg.skipOracle32 && (cfg.oracle32MaxClips <= 0 || idx < cfg.oracle32MaxClips)) {
        t0 = performance.now();
        oracleReader.prefix.cache = oracleReader.cache;
        const diag32Ids = oracleReader.prefix.readHead(logits, rows, steps, null, null, { nbest: 32, beam: 128, shortlist: 32, metric: "lexical" });
        oracle.o32.ms += performance.now() - t0;
        const cands32 = oracleReader.prefix.lastNBest?.candidates ?? [];
        const top1_32 = cands32.length > 0 ? cands32[0].lexicalText : toLex(piecesToText(diag32Ids, card));
        const top1Err32 = wordEditDistance(refWords, splitWords(top1_32));
        let min8From32 = top1Err32;
        for (const c of cands32.slice(0, 8)) {
          const d = wordEditDistance(refWords, splitWords(c.lexicalText));
          if (d < min8From32) min8From32 = d;
        }
        let min32 = min8From32;
        for (const c of cands32.slice(0, 32)) {
          const d = wordEditDistance(refWords, splitWords(c.lexicalText));
          if (d < min32) min32 = d;
        }
        if (!(min32 <= min8From32 && min8From32 <= top1Err32)) {
          throw new Error(`Oracle monotonicity violated on ${it.id}: ${min32} <= ${min8From32} <= ${top1Err32}`);
        }
        oracle.o32.top1Err += top1Err32;
        oracle.o32.oracle8From32Err += min8From32;
        oracle.o32.oracle32Err += min32;
        oracle.o32.words += refWords.length;
        oracle.o32.effectiveK += cands32.length;
        oracle.o32.clips = (oracle.o32.clips ?? 0) + 1;
      }

      if (cfg.perClipOut) {
        perClipLines.push(JSON.stringify({
          split: splitName,
          id: it.id,
          row_offset: it.off,
          speaker_id: it.speaker_id ?? speakerById.get(String(it.id)) ?? null,
          n_frames: it.n,
          ref_acoustic: it.text,
          ref_lexical: refLex,
          oracle8_top1: top1_8,
          oracle8_best: best8Text,
          preds,
        }));
      }
      if ((idx + 1) % 100 === 0) {
        console.error(`[ablation:${splitName}] ${idx + 1}/${items.length} clips`);
      }
    }

    const ladderSummary = {};
    for (const s of systems) {
      const a = acc[s];
      ladderSummary[s] = {
        wer_lexical_pct: Number(((100 * a.err) / Math.max(1, a.words)).toFixed(3)),
        errors: a.err,
        words: a.words,
        decode_ms: Number(a.ms.toFixed(1)),
        total_rtfx: Number((audioS / Math.max(1e-6, (encMs + a.ms) / 1000)).toFixed(2)),
      };
    }

    const o8Top1 = Number(((100 * oracle.o8.top1Err) / Math.max(1, oracle.o8.words)).toFixed(3));
    const o8Val = Number(((100 * oracle.o8.oracle8Err) / Math.max(1, oracle.o8.words)).toFixed(3));
    const oracleSummary = {
      beam16_shortlist12: {
        top1_wer_pct: o8Top1,
        oracle8_wer_pct: o8Val,
        gap_top1_minus_oracle8_pp: Number((o8Top1 - o8Val).toFixed(3)),
        mean_effective_k: Number((oracle.o8.effectiveK / Math.max(1, items.length)).toFixed(2)),
        decode_ms: Number(oracle.o8.ms.toFixed(1)),
      },
    };
    if (!cfg.skipOracle32 && (oracle.o32.clips ?? 0) > 0) {
      const o32Top1 = Number(((100 * oracle.o32.top1Err) / Math.max(1, oracle.o32.words)).toFixed(3));
      const o32At8 = Number(((100 * oracle.o32.oracle8From32Err) / Math.max(1, oracle.o32.words)).toFixed(3));
      const o32Val = Number(((100 * oracle.o32.oracle32Err) / Math.max(1, oracle.o32.words)).toFixed(3));
      if (!(o32Val <= o32At8 && o32At8 <= o32Top1)) {
        throw new Error(`Split-level oracle monotonicity failed on ${splitName}: ${o32Val} <= ${o32At8} <= ${o32Top1}`);
      }
      oracleSummary.beam128_shortlist32 = {
        clips: oracle.o32.clips,
        top1_wer_pct: o32Top1,
        oracle8_same_list_wer_pct: o32At8,
        oracle32_wer_pct: o32Val,
        gap_top1_minus_oracle8_pp: Number((o32Top1 - o32At8).toFixed(3)),
        gap_top1_minus_oracle32_pp: Number((o32Top1 - o32Val).toFixed(3)),
        monotonicity_verified: true,
        mean_effective_k: Number((oracle.o32.effectiveK / Math.max(1, oracle.o32.clips)).toFixed(2)),
        decode_ms: Number(oracle.o32.ms.toFixed(1)),
      };
    }

    bySplit[splitName] = {
      clips: items.length,
      audio_s: Number(audioS.toFixed(2)),
      encoder_ms: Number(encMs.toFixed(1)),
      encoder_rtfx: Number((audioS / Math.max(1e-6, encMs / 1000)).toFixed(2)),
      ladder: ladderSummary,
      oracle: oracleSummary,
    };
  }

  // Macro averages across all evaluated splits
  const macro = {};
  for (const s of systems) {
    const vals = cfg.splits.map((sp) => bySplit[sp].ladder[s].wer_lexical_pct);
    macro[s] = Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(3));
  }

  const report = {
    model: modelDir,
    graph: cfg.graph,
    simd: cfg.simd,
    splits: cfg.splits,
    max_clips_per_split: cfg.maxClips,
    macro_wer_lexical_pct: macro,
    by_split: bySplit,
  };

  if (cfg.perClipOut) {
    fs.mkdirSync(path.dirname(path.resolve(cfg.perClipOut)), { recursive: true });
    fs.writeFileSync(path.resolve(cfg.perClipOut), perClipLines.join("\n") + "\n", "utf8");
  }
  if (cfg.out) {
    fs.mkdirSync(path.dirname(path.resolve(cfg.out)), { recursive: true });
    fs.writeFileSync(path.resolve(cfg.out), JSON.stringify(report, null, 2) + "\n", "utf8");
  }
  console.log(JSON.stringify(report, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
