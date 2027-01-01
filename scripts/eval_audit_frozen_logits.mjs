#!/usr/bin/env node
// Frozen-logits audit evaluator (zero GPU):
//   1. Exact full-chain INT8 WER + single-thread WASM RTFx across C0 table sizes (10 / 8.8 / 7 / 5 MB),
//      evaluating BOTH `WASM beam + C0` and `WASM beam + C0 + HomophoneBiGRU` on identical frozen encoder logits!
// The leading-shift (phase) study lives in eval_audit_phase.mjs / eval_audit_phase_report.py.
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
import { N_MELS, whole, makeDummyHeadMeta, loadClips, summarize } from "./audit_common.mjs";


async function main() {
  const { values: opt } = parseArgs({ options: {
    model: { type: "string" }, feats: { type: "string" }, nbest: { type: "string" }, "per-clip": { type: "string" },
    c0: { type: "string", multiple: true }, lexicon: { type: "string" }, out: { type: "string" },
  } });
  for (const k of ["model", "feats", "nbest", "per-clip", "c0", "lexicon", "out"]) if (!opt[k]) throw new Error(`--${k} is required`);
  const { model: modelDir, feats: featsDir, nbest: nbestPath, out: outJson } = opt;

  const card = JSON.parse(fs.readFileSync(path.join(modelDir, "model.json"), "utf8"));
  const wordsTsv = gunzipSync(fs.readFileSync(path.join(modelDir, card.words.file))).toString("utf8");
  const words = new WordList(wordsTsv);
  const beamMod = new WebAssembly.Module(fs.readFileSync(path.resolve("js/beam_decoder.wasm")));
  const bigruBytes = fs.readFileSync(path.join(modelDir, "homophone_bigru.int8.bin"));
  const bigru = new HomophoneBiGRU(bigruBytes, parseWordsTsvCounts(gunzipSync(fs.readFileSync(opt.lexicon)).toString("utf8")));
  if (!bigru.attachWasm(fs.readFileSync(path.resolve("js/homophone_bigru.wasm")))) throw new Error("Failed to attach homophone_bigru.wasm");

  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(fs.readFileSync(path.join(modelDir, card.files.int8)), {
    executionProviders: ["wasm"],
  });

  const clips = loadClips(nbestPath, featsDir, { perClipPath: opt["per-clip"] });
  const totalSec = clips.reduce((a, c) => a + c.seconds, 0);

  // 1. Run frozen INT8 encoder ONCE across all 972 clips!
  const encLogits = [];
  const tEnc0 = performance.now();
  for (const c of clips) {
    const input = new ort.Tensor("float32", c.mel, [1, c.n, N_MELS]);
    const { logits } = await session.run({ mel: input });
    encLogits.push({ data: Float32Array.from(logits.data), steps: logits.dims[1] });
  }
  const encMs = performance.now() - tEnc0;
  const encRtfx = (totalSec * 1000) / encMs;
  console.error(`[enc] ${clips.length} clips (${totalSec.toFixed(1)}s) in ${(encMs / 1000).toFixed(2)}s -> ${encRtfx.toFixed(1)}x 1t WASM`);

  // 2. Sweep C0 sizes on IDENTICAL frozen INT8 encoder logits (beam+C0 AND beam+C0+Bi-GRU)
  const c0Specs = opt.c0.map((s) => ({ label: s.slice(0, s.indexOf("=")), path: s.slice(s.indexOf("=") + 1) })); // --c0 LABEL=PATH
  const dummy = makeDummyHeadMeta(card.pieces.length, card.file_reader?.blank_penalty ?? 0.75);
  const c0Results = {};

  for (const sp of c0Specs) {
    if (!fs.existsSync(sp.path)) {
      c0Results[sp.label] = { missing: sp.path };
      continue;
    }
    const ctxRaw = fs.readFileSync(sp.path);
    const ctxBuf = whole(ctxRaw);
    const wordCtx = new WordContext(ctxBuf);
    const fh = new FilePrefixHead(dummy.meta, dummy.weights, card.pieces, words, card.words, card.file_reader?.blank_penalty ?? 0.75);
    fh.useContext(wordCtx, card.context);
    fh.pureCtc = true;
    fh.prefix.pureCtc = true;
    attachWasmBeam(fh.prefix, beamMod, ctxBuf, { useHead: false, acousticToLexical, dictationHead: fh });

    const beamHyps = [];
    const stackHyps = [];
    let beamMs = 0, bigruMs = 0, totalEdits = 0;
    for (let i = 0; i < clips.length; i++) {
      const { data, steps } = encLogits[i];
      const tb0 = performance.now();
      const out = fh.readWithNBest(data, null, steps, { nbest: 8, metric: "lexical" });
      beamMs += performance.now() - tb0;
      const finLex = acousticToLexical(out.text);
      beamHyps.push(finLex);

      const tg0 = performance.now();
      // Use verified joint OOF typical weights from Phase 3 (wHom=0.0, wGen=0.5, wFin=0.3, tau=2.5) AND production (0.6,0.2,0.6,1.5)
      const res = applyHomophoneStack(bigru, out.nbest?.candidates ?? [], finLex, {
        wHom: 0.0, wGen: 0.5, wFin: 0.3, tau: 2.5, minWordCount: 25,
      });
      bigruMs += performance.now() - tg0;
      totalEdits += res.edits.length;
      stackHyps.push(res.text);
    }
    const totBeamMs = encMs + beamMs;
    const totStackMs = encMs + beamMs + bigruMs;
    c0Results[sp.label] = {
      bytes: ctxRaw.length,
      mb: Number((ctxRaw.length / 1e6).toFixed(2)),
      beam_c0: summarize(clips, beamHyps),
      full_stack_int8_js: summarize(clips, stackHyps),
      timing: {
        enc_ms: Number(encMs.toFixed(1)),
        beam_ms: Number(beamMs.toFixed(1)),
        bigru_ms: Number(bigruMs.toFixed(1)),
        enc_rtfx: Number(encRtfx.toFixed(1)),
        beam_c0_rtfx: Number(((totalSec * 1000) / totBeamMs).toFixed(1)),
        full_stack_rtfx: Number(((totalSec * 1000) / totStackMs).toFixed(1)),
        bigru_edits: totalEdits,
        wasm_fallback_calls: fh.prefix.wasmBeam.stats.fallbackCalls,
      },
    };
    console.error(`[${sp.label}] beam=${c0Results[sp.label].beam_c0.macro_wer_pct}% | stack=${c0Results[sp.label].full_stack_int8_js.macro_wer_pct}% | full_RTFx=${c0Results[sp.label].timing.full_stack_rtfx}x`);
  }

  const report = {
    schema: "tiny-eco-fr-audit-41c1b01-frozen-logits-v2",
    model: card.name, int8_sha256: card.sha256?.int8,
    clips: clips.length,
    audio_seconds: Number(totalSec.toFixed(1)),
    c0_sweep: c0Results,
  };
  fs.writeFileSync(outJson, JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify(report, null, 2));
  await session.release();
}

main().catch((e) => { console.error(e); process.exit(1); });
