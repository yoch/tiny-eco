// tiny-eco in Node: open a model folder, read a recording, or write live captions.
//
//   import * as ort from "onnxruntime-web";
//   import { open } from "./js/tiny-eco.mjs";
//   const eco = await open("tiny-eco", ort);            // the folder with model.json
//   console.log(await eco.transcribe(wave));             // wave: Float32Array, 16 kHz mono
//   const live = eco.captions();                         // live captions: feed audio as it arrives
//   for (...) console.log(await live.push(part));        //   returns the words that became final
//   console.log(await live.end());
//   await eco.close();
//
// Options:
//   { context: false }            reads without the word-context table (keeps head & word list)
//   { profile: "core" }           Core profile: encoder + head only (no word list, no context table)
//   { graph: "fp32" | "int8" }    picks another encoder file (default "fp16")
//   { threads: n }                sets the encoder's threads (default 1)
//   { simd: false }               forces scalar JS head projection with observable telemetry
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { Recognizer, MIN_SAMPLES } from "./eco.js";
import { logMel, N_MELS, SAMPLE_RATE } from "./mel.js";
import { pieces, joinTexts } from "./chunk.js";
import { HeadReader } from "./head.mjs";
import { WordList } from "./listhead.mjs";
import { FilePrefixHead } from "./file_prefix.mjs";
import { LivePrefixReader } from "./live_prefix.mjs";
import { LiveCaptions } from "./live.js";
import { exactProjection, attachScalarFallbackStats, wasmFilenameForVocab } from "./head_projection.mjs";
import { attachWasmBeam } from "./beam_decoder.mjs";
import { WordContext } from "./word_context.mjs";
import { acousticToLexical, CliticDisplayStream } from "./text_fr.mjs";
import { openCardBigru, applyHomophoneStack } from "./homophone_bigru.mjs";

const whole = (bytes) => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
const sha256Hex = (bytes) => crypto.createHash("sha256").update(bytes).digest("hex");

function makeDummyHeadMeta(vocab, blankPenalty = 0.75) {
  // Minimal 4-aligned zero head layout for pure-CTC cards (!card.head): never read when useHead=false.
  const D = 4, J = 4, P = 4, K = 2, G = 2;
  const tensors = [
    { name: "enc.weight", shape: [J, D] },
    { name: "enc.bias", shape: [J] },
    { name: "out.weight", shape: [vocab, J] },
    { name: "out.bias", shape: [vocab] },
    { name: "flag.weight", shape: [2, J] },
    { name: "emb.weight", shape: [vocab, P] },
    { name: "ctx.weight", shape: [P, K * P] },
    { name: "ctx.bias", shape: [P] },
    { name: "dec.weight", shape: [J, P] },
    { name: "dec.bias", shape: [J] },
  ];
  let total = 0;
  for (const t of tensors) total += t.shape.reduce((a, b) => a * b, 1);
  return {
    meta: { k: K, groups: G, no_sound_score: blankPenalty, tensors },
    weights: new ArrayBuffer(total * 4),
  };
}

function loadSimdForReader(reader, card, { simd }) {
  if (!simd) {
    attachScalarFallbackStats(reader, "simd_disabled");
    return;
  }
  const wasmFile = card.simd?.file ?? wasmFilenameForVocab(reader.V);
  if (!wasmFile) {
    attachScalarFallbackStats(reader, "unsupported_vocab");
    return;
  }
  const wasmUrl = new URL(`./${wasmFile}`, import.meta.url);
  if (!fs.existsSync(wasmUrl)) {
    attachScalarFallbackStats(reader, "module_missing");
    return;
  }
  const wasmBytes = fs.readFileSync(wasmUrl);
  if (card.simd?.sha256 && sha256Hex(wasmBytes) !== card.simd.sha256) {
    throw new Error(`WASM module checksum mismatch for ${wasmFile}`);
  }
  try {
    const ok = exactProjection(reader, new WebAssembly.Module(wasmBytes), { strict: false });
    if (!ok && reader.projectionStats?.fallbackReason === "vocab_mismatch") {
      throw new Error(`Incompatible WASM module ${wasmFile} for vocab V=${reader.V}`);
    }
  } catch (e) {
    if (e instanceof WebAssembly.CompileError) {
      attachScalarFallbackStats(reader, "simd_unavailable");
      return;
    }
    throw e;
  }
}

export async function open(
  folder,
  ort,
  { context = true, graph = null, threads = 1, simd = true, wasmBeam = true, bigru = true, allowGreedyFallback = false, profile = "standard" } = {}
) {
  const asset = (name) => fs.readFileSync(path.join(folder, name));
  const card = JSON.parse(asset("model.json"));
  const graphKey = graph ?? (card.files?.fp16 ? "fp16" : card.files?.int8 ? "int8" : "fp32");
  if (!card.files?.[graphKey]) throw new Error(`No "${graphKey}" encoder in this model`);
  if (!Array.isArray(card.pieces) || card.pieces.length === 0) throw new Error("Inconsistent model card: missing pieces");

  const hasHead = Boolean(card.head && card.head.file);
  let headMeta = card.head;
  let weights = null;
  if (hasHead) {
    const bytes = asset(card.head.file);
    if (card.head.bytes && bytes.length !== card.head.bytes) throw new Error("Incomplete model files (head.bin)");
    weights = whole(bytes);
    const headOutTensor = card.head.tensors?.find((t) => t.name === "out.weight");
    if (headOutTensor && headOutTensor.shape[0] !== card.pieces.length) {
      throw new Error(`Inconsistent model card: head vocab (${headOutTensor.shape[0]}) != pieces (${card.pieces.length})`);
    }
  }

  const isCore = profile === "core" || card.profile === "core" || !card.words;
  let fileHead = null;
  let liveHead = null;
  let homophoneBigru = null;
  let bigruCfg = null;
  let bigruEditsTotal = 0;

  if (isCore) {
    if (hasHead) {
      fileHead = new HeadReader({ ...card.head, no_sound_score: card.file_reader?.blank_penalty ?? card.head.no_sound_score }, weights);
      liveHead = new HeadReader({ ...card.head, no_sound_score: card.live_reader?.blank_penalty ?? card.head.no_sound_score }, weights);
    }
  } else {
    if (!hasHead) {
      const dummy = makeDummyHeadMeta(card.pieces.length, card.file_reader?.blank_penalty ?? 0.75);
      headMeta = dummy.meta;
      weights = dummy.weights;
    }
    const wordsGz = asset(card.words.file);
    const wordsTsv = gunzipSync(wordsGz).toString("utf8");
    let annexIds = null;
    if (context && card.context_ids?.file) {
      const annexBytes = asset(card.context_ids.file);
      if (card.context_ids.sha256 && sha256Hex(annexBytes) !== card.context_ids.sha256) {
        throw new Error("Inconsistent model files: context_ids checksum mismatch");
      }
      if (card.context_ids.words_sha256 && sha256Hex(wordsGz) !== card.context_ids.words_sha256) {
        throw new Error("Inconsistent model files: words checksum mismatch for context_ids");
      }
      annexIds = new Uint16Array(whole(annexBytes));
    }
    const words = new WordList(wordsTsv, annexIds);
    if (card.words.words && words.count !== card.words.words) throw new Error("Incomplete model files (words.tsv.gz)");

    const table = context && card.context ? asset(card.context.file) : null;
    if (table && card.context.bytes && table.length !== card.context.bytes) throw new Error("Incomplete model files (context.bin)");
    if (table && card.context_ids?.context_sha256 && sha256Hex(table) !== card.context_ids.context_sha256) {
      throw new Error("Inconsistent model files: context.bin checksum mismatch for context_ids");
    }
    const wordContext = table ? new WordContext(whole(table)) : null;

    const filePenalty = card.file_reader?.blank_penalty ?? 0.75;
    const livePenalty = card.live_reader?.blank_penalty ?? 0.75;
    const filePrefix = () => new FilePrefixHead(headMeta, weights, card.pieces, words, card.words, filePenalty);
    fileHead = filePrefix();
    liveHead = new LivePrefixReader(
      { ...headMeta, no_sound_score: livePenalty },
      weights,
      card.pieces,
      words,
      card.words,
      filePrefix()
    );
    if (wordContext) {
      fileHead.useContext(wordContext, card.context);
      liveHead.useContext(wordContext, card.context);
    }
    if (hasHead) {
      loadSimdForReader(fileHead.prefix, card, { simd });
      loadSimdForReader(liveHead, card, { simd });
    } else {
      fileHead.pureCtc = true;
      fileHead.prefix.pureCtc = true;
      liveHead.pureCtc = true;
    }
    if (simd && wasmBeam && wordContext && table) {
      const beamUrl = new URL("./beam_decoder.wasm", import.meta.url);
      if (fs.existsSync(beamUrl)) {
        try {
          const beamMod = new WebAssembly.Module(fs.readFileSync(beamUrl));
          const ctxBuf = whole(table);
          const sharedBeam = attachWasmBeam(fileHead.prefix, beamMod, ctxBuf, { useHead: hasHead, acousticToLexical, dictationHead: fileHead });
          attachWasmBeam(liveHead, beamMod, ctxBuf, { useHead: hasHead, acousticToLexical, dictationHead: hasHead ? null : liveHead, sharedBeam });
        } catch (e) {
          if (!(e instanceof WebAssembly.CompileError)) throw e;
        }
      }
    }
    if (!hasHead && !fileHead.prefix.wasmBeam) {
      if (!allowGreedyFallback) {
        throw new Error("Pure-CTC standard card requires beam_decoder.wasm and context.bin (refusing silent fallback to greedy; pass { allowGreedyFallback: true } to override)");
      }
      fileHead = null;
      liveHead = null;
    }
    if (bigru && card.homophone_bigru?.file) {
      const bgBytes = asset(card.homophone_bigru.file);
      if (card.homophone_bigru.bytes && bgBytes.length !== card.homophone_bigru.bytes) {
        throw new Error("Incomplete model files (homophone_bigru)");
      }
      if (card.homophone_bigru.sha256 && sha256Hex(bgBytes) !== card.homophone_bigru.sha256) {
        throw new Error("Inconsistent model files: homophone_bigru checksum mismatch");
      }
      const lexicon = card.homophone_bigru.lexicon;
      const lexGz = lexicon?.file ? asset(lexicon.file) : null;
      if (lexGz && lexicon.sha256 && sha256Hex(lexGz) !== lexicon.sha256) {
        throw new Error("Inconsistent model files: homophone_bigru lexicon checksum mismatch");
      }
      homophoneBigru = openCardBigru(card.homophone_bigru, bgBytes, lexGz && gunzipSync(lexGz).toString("utf8"));
      if (simd) {
        const bigruWasmUrl = new URL("./homophone_bigru.wasm", import.meta.url);
        if (fs.existsSync(bigruWasmUrl)) {
          try {
            homophoneBigru.attachWasm(fs.readFileSync(bigruWasmUrl));
          } catch (e) {
            if (!(e instanceof WebAssembly.CompileError)) throw e;
          }
        }
      }
      bigruCfg = card.homophone_bigru;
    }
  }

  ort.env.wasm.numThreads = threads;
  const model = asset(card.files[graphKey]);
  const fileReader = await Recognizer.create(ort, card, model, fileHead);
  const liveReader = new Recognizer(ort, fileReader.session, card, liveHead);

  return {
    card,
    graph: graphKey,
    profile: isCore ? "core" : "standard",
    projectionStats() {
      return {
        file: fileHead?.prefix?.projectionStats ?? null,
        live: liveHead?.projectionStats ?? null,
      };
    },
    decoderStats() {
      return {
        hasHead,
        pureCtc: !hasHead,
        wasmBeamActive: Boolean(fileHead?.prefix?.wasmBeam),
        wasmBeamStats: fileHead?.prefix?.wasmBeam?.stats ?? null,
        bigruActive: Boolean(homophoneBigru),
        bigruWasmActive: Boolean(homophoneBigru?.wasmActive),
        bigruStats: homophoneBigru?.stats ?? null,
        bigruEditsTotal,
      };
    },
    async transcribe(wave, { rawAcoustic = false, protectedWords = null } = {}) {
      if (!(wave instanceof Float32Array)) throw new TypeError("wave must be a Float32Array (16 kHz mono)");
      if (wave.length < MIN_SAMPLES) return "";
      const text = [];
      for (const [a, b] of pieces(wave)) {
        const part = wave.subarray(a, b);
        if (homophoneBigru && !rawAcoustic && typeof fileHead?.readWithNBest === "function") {
          const mel = logMel(part);
          const input = new ort.Tensor("float32", mel.data, [1, mel.frames, N_MELS]);
          const { logits, rows } = await fileReader.session.run({ mel: input });
          const [, steps] = logits.dims;
          const out = fileHead.readWithNBest(logits.data, rows ? rows.data : null, steps, {
            nbest: bigruCfg?.nbest ?? 8,
            metric: "lexical",
          });
          const finLex = card.lang === "fr" ? acousticToLexical(out.text) : out.text;
          const res = applyHomophoneStack(homophoneBigru, out.nbest?.candidates ?? [], finLex, {
            wHom: bigruCfg?.w_hom ?? 0.6,
            wGen: bigruCfg?.w_gen ?? 0.2,
            wFin: bigruCfg?.w_fin ?? 0.6,
            tau: bigruCfg?.tau ?? 1.5,
            minWordCount: bigruCfg?.min_word_count ?? 25,
            protectedWords,
          });
          bigruEditsTotal += res.edits.length;
          text.push(res.text);
        } else {
          const raw = (await fileReader.transcribe(part, null, 0, true)).text;
          text.push(card.lang === "fr" && !rawAcoustic ? acousticToLexical(raw) : raw);
        }
      }
      return joinTexts(text);
    },
    async transcribeNBest(wave, { k = 8, beam = null, shortlist = null, metric = "lexical" } = {}) {
      if (!(wave instanceof Float32Array)) throw new TypeError("wave must be a Float32Array (16 kHz mono)");
      if (isCore || typeof fileHead?.readWithNBest !== "function") {
        throw new Error("N-best diagnostic requires standard prefix reader");
      }
      if (wave.length < MIN_SAMPLES) {
        return { mode: "file-nbest", requestedK: k, metric, segments: [], combinedText: "" };
      }
      const segs = [];
      const texts = [];
      for (const [a, b] of pieces(wave)) {
        const part = wave.subarray(a, b);
        if (part.length < MIN_SAMPLES) continue;
        const mel = logMel(part);
        const input = new ort.Tensor("float32", mel.data, [1, mel.frames, N_MELS]);
        const { logits, rows } = await fileReader.session.run({ mel: input });
        const [, steps] = logits.dims;
        const out = fileHead.readWithNBest(logits.data, rows ? rows.data : null, steps, { nbest: k, beam, shortlist, metric });
        texts.push(out.text);
        segs.push({
          startSample: a,
          endSample: b,
          startSec: a / SAMPLE_RATE,
          endSec: b / SAMPLE_RATE,
          fileTop1: card.lang === "fr" ? acousticToLexical(out.text) : out.text,
          fileTop1Acoustic: out.text,
          diagnosticTop1: card.lang === "fr" ? acousticToLexical(out.diagnosticText) : out.diagnosticText,
          diagnosticTop1Acoustic: out.diagnosticText,
          ...out.nbest,
        });
      }
      const combined = joinTexts(texts);
      return {
        mode: "file-nbest",
        requestedK: k,
        metric,
        segments: segs,
        combinedText: card.lang === "fr" ? acousticToLexical(combined) : combined,
        combinedAcoustic: combined,
      };
    },
    captions({ rawAcoustic = false } = {}) {
      const useReader = Boolean(liveHead);
      const captions = new LiveCaptions(liveReader, { head: useReader, inside: !isCore && useReader, carryHead: !isCore && useReader });
      const cliticStream = card.lang === "fr" && !rawAcoustic ? new CliticDisplayStream() : null;
      let lastPending = "";
      return {
        // part: Float32Array of new audio. Returns the text that became final (often empty).
        async push(part) {
          if (!(part instanceof Float32Array)) throw new TypeError("part must be a Float32Array (16 kHz mono)");
          let text = "";
          for (let i = 0; i < part.length; i += 1600) {
            captions.push(part.subarray(i, i + 1600));
            if (captions.due()) {
              const upd = await captions.step(false);
              if (upd) {
                const add = upd.finalAdd ?? "";
                text += cliticStream ? cliticStream.pushFinal(add) : add;
                lastPending = cliticStream ? cliticStream.formatPending(upd.pending ?? "") : (upd.pending ?? "");
              }
            }
          }
          return text;
        },
        pending() {
          return lastPending;
        },
        async end() {
          const upd = await captions.step(true);
          lastPending = "";
          const add = upd?.finalAdd ?? "";
          return cliticStream ? cliticStream.pushFinal(add) : add;
        },
      };
    },
    close: () => fileReader.session.release(),
  };
}
