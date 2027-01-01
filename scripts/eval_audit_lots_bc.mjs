#!/usr/bin/env node
// Controlled LOT B + LOT C + LOT D (972-clip full-chain) evaluator on identical 972 clips & references.
// Runs:
//   1. FP16 pure-CTC ONNX in 1-thread ORT-WASM + C0 10.0 MB + WASM SIMD Bi-GRU (frozen prod coeffs)
//   2. INT8 pure-CTC ONNX in 1-thread ORT-WASM + C0 {10.0, 8.8, 7.0} MB + WASM SIMD Bi-GRU (frozen prod coeffs)
// Emits:
//   - Controlled metrics JSON (WER macro/micro/per-split, Oracle@8, candidate diversity, RTFx with WASM Bi-GRU)
//   - Per-clip predictions JSONL for canonical-cluster paired bootstrap & rare/proper-noun regression analysis
//   - Per-C0 N-best JSONL (INT8 10.0 / 8.8 / 7.0 MB) for per-table OOF recalibration (LOT C)
import fs from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { gunzipSync } from "node:zlib";
import * as ort from "onnxruntime-web";
import { FilePrefixHead } from "../js/file_prefix.mjs";
import { WordList } from "../js/listhead.mjs";
import { WordContext } from "../js/word_context.mjs";
import { attachWasmBeam } from "../js/beam_decoder.mjs";
import { acousticToLexical } from "../js/text_fr.mjs";
import { HomophoneBiGRU, parseWordsTsvCounts, applyHomophoneStack } from "../js/homophone_bigru.mjs";
import { N_MELS, whole, makeDummyHeadMeta, editDist, splitWords, loadClips, summarize } from "./audit_common.mjs";


/**
 * Lexical counts from the acoustic list (`c'` + `est`) plus a small list of elided forms (`c'est`):
 * every elided occurrence was counted under its clitic(s) and stem, so move it instead of counting it twice.
 */
function addElidedForms(acousticCounts, elided) {
  const out = new Map(acousticCounts);
  for (const [w, c] of elided) {
    const parts = w.split("'");
    const pieces = [...parts.slice(0, -1).map((p) => `${p}'`), parts[parts.length - 1]];
    if (acousticCounts.has(w)) continue; // lexicalised form (aujourd'hui) is already its own word
    for (const p of pieces) if (out.has(p)) out.set(p, Math.max(1, out.get(p) - c));
    out.set(w, c);
  }
  return out;
}

// `bigrus[0]` = the lexicon that ships (lexical list ge25): timed, and reported as `full_stack_fixed`.
// Results published before LOT G had the acoustic words.tsv.gz there; it is now the variant `acoustic_words_tsv`.
// The others only swap the lexicon given to the same Bi-GRU, on the same beam output.
function decodeSet({ label, clips, encLogits, encMs, totalSec, c0Path, card, words, dummy, beamMod, bigrus, nbestOutPath = null }) {
  const bigru = bigrus[0].model;
  const ctxRaw = fs.readFileSync(c0Path);
  const ctxBuf = whole(ctxRaw);
  const fh = new FilePrefixHead(dummy.meta, dummy.weights, card.pieces, words, card.words, card.file_reader?.blank_penalty ?? 0.75);
  fh.useContext(new WordContext(ctxBuf), card.context);
  fh.pureCtc = true;
  fh.prefix.pureCtc = true;
  attachWasmBeam(fh.prefix, beamMod, ctxBuf, { useHead: false, acousticToLexical, dictationHead: fh });

  const beamHyps = [], top1Hyps = [], oracleHyps = [], stackHyps = [];
  let beamMs = 0, bigruMs = 0, totalEdits = 0;
  let sumUniqueCands = 0, sumPairwiseDist = 0, nPairsClips = 0;
  let sumTop1DiffersFromFin = 0;
  const nbestRows = nbestOutPath ? [] : null;
  const variantHyps = Object.fromEntries(bigrus.slice(1).map((b) => [b.key, []]));

  bigru.stats = { fwdStepsComputed: 0, fwdStepsShared: 0, bwdStepsComputed: 0, bwdStepsShared: 0, wasmCalls: 0, jsFallbackCalls: 0 };

  for (let i = 0; i < clips.length; i++) {
    const c = clips[i];
    const { data, steps } = encLogits[i];
    const tb0 = performance.now();
    const out = fh.readWithNBest(data, null, steps, { nbest: 8, metric: "lexical" });
    beamMs += performance.now() - tb0;

    const finLex = acousticToLexical(out.text);
    const rawCands = out.nbest?.candidates ?? [];
    const lexCands = rawCands.map((x) => ({
      text: String(x.lexicalText ?? x.text ?? "").trim(),
      score: Number(x.score ?? 0),
    }));
    const top1Lex = lexCands[0]?.text ?? finLex;
    if (top1Lex !== finLex) sumTop1DiffersFromFin++;
    beamHyps.push(finLex);
    top1Hyps.push(top1Lex);

    // Oracle@8 + diversity
    let bestO = top1Lex, bestOE = 1e9;
    const uniqTexts = [];
    const seen = new Set();
    for (const lc of lexCands) {
      const e = editDist(c.ref, lc.text.split(/\s+/).filter(Boolean));
      if (e < bestOE) { bestOE = e; bestO = lc.text; }
      if (!seen.has(lc.text)) { seen.add(lc.text); uniqTexts.push(lc.text); }
    }
    oracleHyps.push(bestO);
    sumUniqueCands += uniqTexts.length;
    if (uniqTexts.length >= 2) {
      const tokLists = uniqTexts.map((t) => t.split(/\s+/).filter(Boolean));
      let pd = 0, np = 0;
      for (let a = 0; a < tokLists.length; a++) {
        for (let b = a + 1; b < tokLists.length; b++) {
          pd += editDist(tokLists[a], tokLists[b]);
          np++;
        }
      }
      sumPairwiseDist += pd / np;
      nPairsClips++;
    }

    const tg0 = performance.now();
    const res = applyHomophoneStack(bigru, rawCands, finLex, {
      wHom: 0.0, wGen: 0.5, wFin: 0.3, tau: 2.5, minWordCount: 25, useTrie: true, useWasm: true,
    });
    bigruMs += performance.now() - tg0;
    totalEdits += res.edits.length;
    stackHyps.push(res.text);
    for (const b of bigrus.slice(1)) {
      variantHyps[b.key].push(applyHomophoneStack(b.model, rawCands, finLex, {
        wHom: 0.0, wGen: 0.5, wFin: 0.3, tau: 2.5, minWordCount: 25, useTrie: true, useWasm: true,
      }).text);
    }

    if (nbestRows) {
      nbestRows.push(JSON.stringify({
        split: c.split,
        id: c.id,
        row_offset: c.row_offset,
        speaker_id: c.speaker_id,
        ref_lexical: c.ref_lexical,
        systems: {
          [label]: {
            final_text: finLex,
            candidates: lexCands,
          },
        },
      }));
    }
  }

  if (nbestOutPath && nbestRows) {
    fs.writeFileSync(nbestOutPath, nbestRows.join("\n") + "\n", "utf8");
  }

  const encRtfx = (totalSec * 1000) / encMs;
  const fTot = bigru.stats.fwdStepsComputed + bigru.stats.fwdStepsShared;
  const bTot = bigru.stats.bwdStepsComputed + bigru.stats.bwdStepsShared;
  return {
    metrics: {
      bytes: ctxRaw.length,
      mb: Number((ctxRaw.length / 1e6).toFixed(2)),
      beam_c0_final: summarize(clips, beamHyps),
      beam_top1: summarize(clips, top1Hyps),
      oracle8: summarize(clips, oracleHyps),
      full_stack_fixed: summarize(clips, stackHyps),
      full_stack_fixed_by_lexicon: Object.fromEntries(Object.entries(variantHyps).map(([k, h]) => [k, summarize(clips, h)])),
      diversity: {
        avg_unique_cands_per_clip: Number((sumUniqueCands / clips.length).toFixed(3)),
        mean_pairwise_word_edit_dist: Number((sumPairwiseDist / Math.max(1, nPairsClips)).toFixed(3)),
        clips_with_ge2_unique_cands: nPairsClips,
        top1_differs_from_final_clips: sumTop1DiffersFromFin,
      },
      timing: {
        enc_ms: Number(encMs.toFixed(1)),
        beam_ms: Number(beamMs.toFixed(1)),
        bigru_wasm_ms: Number(bigruMs.toFixed(1)),
        enc_rtfx: Number(encRtfx.toFixed(1)),
        beam_c0_rtfx: Number(((totalSec * 1000) / (encMs + beamMs)).toFixed(1)),
        full_stack_rtfx: Number(((totalSec * 1000) / (encMs + beamMs + bigruMs)).toFixed(1)),
        bigru_edits: totalEdits,
        bigru_fwd_shared_pct: fTot ? Number((100 * bigru.stats.fwdStepsShared / fTot).toFixed(2)) : 0,
        bigru_bwd_shared_pct: bTot ? Number((100 * bigru.stats.bwdStepsShared / bTot).toFixed(2)) : 0,
        bigru_wasm_calls: bigru.stats.wasmCalls,
        bigru_js_fallback_calls: bigru.stats.jsFallbackCalls,
        wasm_beam_fallback_calls: fh.prefix.wasmBeam.stats.fallbackCalls,
      },
    },
    hyps: { beamHyps, stackHyps, variantHyps },
  };
}

async function main() {
  // --work receives the N-best files and holds lex/*.tsv.gz (build_bigru_lexicons.py); --out receives the two reports
  const { values: opt } = parseArgs({ options: {
    model: { type: "string" }, feats: { type: "string" }, nbest: { type: "string" }, "per-clip": { type: "string" },
    work: { type: "string" }, "c0-10m": { type: "string" }, "c0-8m8": { type: "string" }, "c0-7m0": { type: "string" }, out: { type: "string" },
  } });
  for (const k of ["model", "feats", "nbest", "per-clip", "work", "c0-10m", "c0-8m8", "c0-7m0", "out"]) if (!opt[k]) throw new Error(`--${k} is required`);
  const { work, model: modelDir, "per-clip": perClipPath, feats: featsDir, nbest: nbestPath } = opt;
  const outJson = path.join(opt.out, "lots_bc_reconciliation_and_c0.json");
  const perClipOut = path.join(opt.out, "lots_bc_per_clip.jsonl");

  const card = JSON.parse(fs.readFileSync(path.join(modelDir, "model.json"), "utf8"));
  const wordsTsv = gunzipSync(fs.readFileSync(path.join(modelDir, card.words.file))).toString("utf8");
  const words = new WordList(wordsTsv);
  const beamMod = new WebAssembly.Module(fs.readFileSync(path.resolve("js/beam_decoder.wasm")));
  const bigruBytes = fs.readFileSync(path.join(modelDir, "homophone_bigru.int8.bin"));
  const bigruWasm = fs.readFileSync(path.resolve("js/homophone_bigru.wasm"));
  const makeBigru = (key, counts) => {
    const model = new HomophoneBiGRU(bigruBytes, counts);
    if (!model.attachWasm(bigruWasm)) throw new Error("Failed to attach homophone_bigru.wasm");
    return { key, model };
  };
  const lexTsv = (name) => parseWordsTsvCounts(gunzipSync(fs.readFileSync(path.join(work, "lex", `${name}.tsv.gz`))).toString("utf8"));
  const acoustic = parseWordsTsvCounts(wordsTsv);
  const bigrus = [
    makeBigru("lex_ge25", lexTsv("ge25")),
    makeBigru("acoustic_words_tsv", acoustic),
    makeBigru("lex_full", lexTsv("full")),
    makeBigru("lex_ge5", lexTsv("ge5")),
    makeBigru("words_plus_elided_ge5", addElidedForms(acoustic, lexTsv("elided_ge5"))),
    makeBigru("words_plus_elided_ge25", addElidedForms(acoustic, lexTsv("elided_ge25"))),
  ];
  const dummy = makeDummyHeadMeta(card.pieces.length, card.file_reader?.blank_penalty ?? 0.75);
  const clips = loadClips(nbestPath, featsDir, { perClipPath });
  const totalSec = clips.reduce((a, c) => a + c.seconds, 0);

  ort.env.wasm.numThreads = 1;

  // 1. FP16 pure-CTC ONNX in JS ORT-WASM (Row 3 of LOT B!)
  const fp16Sess = await ort.InferenceSession.create(fs.readFileSync(path.join(modelDir, card.files.fp16)), {
    executionProviders: ["wasm"],
  });
  const fp16Logits = [];
  const tFp0 = performance.now();
  for (const c of clips) {
    const { logits } = await fp16Sess.run({ mel: new ort.Tensor("float32", c.mel, [1, c.n, N_MELS]) });
    fp16Logits.push({ data: Float32Array.from(logits.data), steps: logits.dims[1] });
  }
  const fp16EncMs = performance.now() - tFp0;
  await fp16Sess.release();
  console.error(`[fp16 enc] ${clips.length} clips in ${(fp16EncMs / 1000).toFixed(2)}s -> ${((totalSec * 1000) / fp16EncMs).toFixed(1)}x`);

  const fp16C010 = decodeSet({
    label: "fp16_js_c0_10m",
    clips, encLogits: fp16Logits, encMs: fp16EncMs, totalSec,
    c0Path: opt["c0-10m"],
    card, words, dummy, beamMod, bigrus,
    nbestOutPath: path.join(work, "audit_fp16_js_c0_10m_nbest.jsonl"),
  });
  console.error(`[fp16_js_c0_10m] stack=${fp16C010.metrics.full_stack_fixed.macro_wer_pct}% / ${fp16C010.metrics.full_stack_fixed.micro_wer_pct}%`);

  // Release fp16Logits memory before INT8
  fp16Logits.length = 0;

  // 2. INT8 pure-CTC ONNX in JS ORT-WASM (Rows 4 & 5 of LOT B + LOT C sweep!)
  const int8Sess = await ort.InferenceSession.create(fs.readFileSync(path.join(modelDir, card.files.int8)), {
    executionProviders: ["wasm"],
  });
  const int8Logits = [];
  const tI80 = performance.now();
  for (const c of clips) {
    const { logits } = await int8Sess.run({ mel: new ort.Tensor("float32", c.mel, [1, c.n, N_MELS]) });
    int8Logits.push({ data: Float32Array.from(logits.data), steps: logits.dims[1] });
  }
  const int8EncMs = performance.now() - tI80;
  await int8Sess.release();
  console.error(`[int8 enc] ${clips.length} clips in ${(int8EncMs / 1000).toFixed(2)}s -> ${((totalSec * 1000) / int8EncMs).toFixed(1)}x`);

  const c0Targets = [
    { key: "int8_js_c0_10m", path: opt["c0-10m"], nbest: path.join(work, "audit_int8_c0_10m_nbest.jsonl") },
    { key: "int8_js_c0_8m8", path: opt["c0-8m8"], nbest: path.join(work, "audit_int8_c0_8m8_nbest.jsonl") },
    { key: "int8_js_c0_7m0", path: opt["c0-7m0"], nbest: path.join(work, "audit_int8_c0_7m0_nbest.jsonl") },
  ];
  const int8Res = {};
  for (const t of c0Targets) {
    int8Res[t.key] = decodeSet({
      label: t.key,
      clips, encLogits: int8Logits, encMs: int8EncMs, totalSec,
      c0Path: t.path,
      card, words, dummy, beamMod, bigrus,
      nbestOutPath: t.nbest,
    });
    const m = int8Res[t.key].metrics;
    console.error(`[${t.key}] beam=${m.beam_c0_final.macro_wer_pct}% | stack=${m.full_stack_fixed.macro_wer_pct}% / ${m.full_stack_fixed.micro_wer_pct}% | oracle8=${m.oracle8.macro_wer_pct}% | RTFx=${m.timing.full_stack_rtfx}x (bigru=${m.timing.bigru_wasm_ms}ms)`);
  }

  // Write per-clip JSONL for paired canonical-cluster bootstrap & rare/proper-noun regression audit
  const lines = [];
  for (let i = 0; i < clips.length; i++) {
    const c = clips[i];
    lines.push(JSON.stringify({
      split: c.split,
      id: c.id,
      row_offset: c.row_offset,
      speaker_id: c.speaker_id,
      ref_lexical: c.ref_lexical,
      preds: {
        fp16_js_c0_10m_beam: fp16C010.hyps.beamHyps[i],
        fp16_js_c0_10m_stack: fp16C010.hyps.stackHyps[i],
        int8_js_c0_10m_beam: int8Res.int8_js_c0_10m.hyps.beamHyps[i],
        int8_js_c0_10m_stack: int8Res.int8_js_c0_10m.hyps.stackHyps[i],
        int8_js_c0_8m8_beam: int8Res.int8_js_c0_8m8.hyps.beamHyps[i],
        int8_js_c0_8m8_stack: int8Res.int8_js_c0_8m8.hyps.stackHyps[i],
        int8_js_c0_7m0_beam: int8Res.int8_js_c0_7m0.hyps.beamHyps[i],
        int8_js_c0_7m0_stack: int8Res.int8_js_c0_7m0.hyps.stackHyps[i],
        ...Object.fromEntries([["fp16_js_c0_10m", fp16C010], ...Object.entries(int8Res)].flatMap(([sys, r]) =>
          Object.entries(r.hyps.variantHyps).map(([k, h]) => [`${sys}_stack_${k}`, h[i]]))),
      },
    }));
  }
  fs.writeFileSync(perClipOut, lines.join("\n") + "\n", "utf8");

  const report = {
    schema: "tiny-eco-fr-audit-lots-bc-v3",
    shipped_lexicon: bigrus[0].key,
    clips: clips.length,
    audio_seconds: Number(totalSec.toFixed(1)),
    fixed_prod_coeffs: { wHom: 0.0, wGen: 0.5, wFin: 0.3, tau: 2.5, minWordCount: 25 },
    fp16_js_c0_10m: fp16C010.metrics,
    int8_js_c0_10m: int8Res.int8_js_c0_10m.metrics,
    int8_js_c0_8m8: int8Res.int8_js_c0_8m8.metrics,
    int8_js_c0_7m0: int8Res.int8_js_c0_7m0.metrics,
  };
  fs.writeFileSync(outJson, JSON.stringify(report, null, 2) + "\n", "utf8");
  console.log(JSON.stringify(report, null, 2));
}

main().catch((e) => { console.error(e); process.exit(1); });
