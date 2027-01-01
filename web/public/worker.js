// Runs tiny-eco off the main thread.
// in:  { type: "load" }                 out: { type: "status", text, progress }, then { type: "ready" }
// in:  { type: "punct-load" }           fetch tittle, once: out { type: "punct-ready" } or { type: "punct-error", message }
// in:  { type: "run", id, wave, punct } a whole recording (Float32Array, 16 kHz mono)
//                                       out: { type: "part", id, text, written, done, total } as it goes, then
//                                            { type: "result", id, text, written, seconds, ms }
// in:  { type: "live-start", port, punct }
//                                       captions for audio that is still arriving: `port` delivers
//                                       { samples } and at the end { end: true } (live-worklet.js)
//                                       out: { type: "caption", finalAdd, pending, written, seconds, ms } after
//                                            every update, { type: "live-done" } after the end
// punct: also write the text with marks, capitals and digits (tittle). `written` is then the text so far for a
// recording, and { fixedAdd, rest } for captions: fixedAdd never changes, rest replaces what may still change.
// in:  { type: "live-stop" }            drop the captions without a last pass
// Any failure: { type: "error", id, message }
import * as ort from "./vendor/ort/ort.wasm.min.mjs";
import { Recognizer, MIN_SAMPLES } from "./js/eco.js";
import { logMel, N_MELS } from "./js/mel.js";
import { pieces, joinTexts } from "./js/chunk.js";
import { HeadReader } from "./js/head.mjs";
import { WordList } from "./js/listhead.mjs";
import { FilePrefixHead } from "./js/file_prefix.mjs";
import { LivePrefixReader } from "./js/live_prefix.mjs";
import { LiveCaptions } from "./js/live.js";
import { exactProjection, attachScalarFallbackStats, wasmFilenameForVocab } from "./js/head_projection.mjs";
import { attachWasmBeam } from "./js/beam_decoder.mjs";
import { WordContext } from "./js/word_context.mjs";
import { acousticToLexical, CliticDisplayStream } from "./js/text_fr.mjs";
import { openCardBigru, applyHomophoneStack } from "./js/homophone_bigru.mjs";
import { Punctuator, LiveWriter, readPieces } from "./tittle/tittle.js";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = 1;

const ASSETS = new URL("./assets/", import.meta.url);
let fileReader = null, liveReader = null, live = null, punctuator = null, activeCard = null, activeFileHead = null, activeLiveHead = null, activeBigru = null, activeBigruCfg = null;
let bigruEditsTotal = 0;
let queue = Promise.resolve();

function makeDummyHeadMeta(vocab, blankPenalty = 0.75) {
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

async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

const gunzipText = (bytes) => new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).text();

async function load({ graph = null } = {}) {
  const card = await (await fetch(new URL("model.json", ASSETS))).json();
  activeCard = card;
  const graphKey = graph ?? (card.files?.int8 ? "int8" : card.files?.fp16 ? "fp16" : "fp32");
  if (!card.files?.[graphKey]) throw new Error(`No "${graphKey}" encoder declared in model.json`);
  const hasHead = Boolean(card.head && card.head.file);
  const isCore = card.profile === "core" || !card.words;
  const entries = [
    ["model", card.files[graphKey], card.sizes[graphKey]],
  ];
  if (hasHead) entries.push(["head", card.head.file, card.head.bytes]);
  if (!isCore) {
    entries.push(["words", card.words.file, card.words.bytes]);
    if (card.context) entries.push(["context", card.context.file, card.context.bytes]);
    if (card.context_ids) entries.push(["context_ids", card.context_ids.file, card.context_ids.bytes]);
    if (card.homophone_bigru?.file) entries.push(["bigru", card.homophone_bigru.file, card.homophone_bigru.bytes]);
    const lexicon = card.homophone_bigru?.lexicon;
    if (lexicon?.file) entries.push(["bigru_lexicon", lexicon.file, lexicon.bytes]);
  }
  const total = entries.reduce((a, [, , s]) => a + s, 0);
  let got = 0;
  const progress = () => self.postMessage({ type: "status", text: `Downloading the model: ${(got / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB`, progress: Math.min(1, got / total) });
  const get = async (name, size) => {
    const response = await fetch(new URL(name, ASSETS));
    if (!response.ok) throw new Error(`could not download ${name} (${response.status})`);
    const bytes = new Uint8Array(size);
    const reader = response.body.getReader();
    let at = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (at + value.length > size) throw new Error(`${name} is not the file model.json describes`);
      bytes.set(value, at);
      at += value.length;
      got += value.length;
      progress();
    }
    if (at !== size) throw new Error(`${name} is not the file model.json describes`);
    return bytes;
  };
  const fetched = Object.fromEntries(await Promise.all(entries.map(async ([k, name, size]) => [k, await get(name, size)])));
  const model = fetched.model;
  let headMeta = card.head;
  let headBuf = hasHead ? fetched.head.buffer : null;
  self.postMessage({ type: "status", text: "Starting the model…", progress: 1 });

  let fileHead = null, liveHead = null;
  activeBigru = null;
  activeBigruCfg = null;
  bigruEditsTotal = 0;
  if (isCore) {
    if (hasHead) {
      fileHead = new HeadReader({ ...card.head, no_sound_score: card.file_reader?.blank_penalty ?? card.head.no_sound_score }, headBuf);
      liveHead = new HeadReader({ ...card.head, no_sound_score: card.live_reader?.blank_penalty ?? card.head.no_sound_score }, headBuf);
    }
  } else {
    if (!hasHead) {
      const dummy = makeDummyHeadMeta(card.pieces.length, card.file_reader?.blank_penalty ?? 0.75);
      headMeta = dummy.meta;
      headBuf = dummy.weights;
    }
    // The word list and the word-context table are stored data, not learned weights.
    const list = await gunzipText(fetched.words);
    let annexIds = null;
    if (fetched.context_ids && card.context_ids) {
      if (card.context_ids.sha256 && (await sha256Hex(fetched.context_ids)) !== card.context_ids.sha256) {
        throw new Error("Inconsistent model files: context_ids checksum mismatch");
      }
      if (card.context_ids.words_sha256 && (await sha256Hex(fetched.words)) !== card.context_ids.words_sha256) {
        throw new Error("Inconsistent model files: words checksum mismatch for context_ids");
      }
      if (fetched.context && card.context_ids.context_sha256 && (await sha256Hex(fetched.context)) !== card.context_ids.context_sha256) {
        throw new Error("Inconsistent model files: context.bin checksum mismatch for context_ids");
      }
      annexIds = new Uint16Array(fetched.context_ids.buffer, fetched.context_ids.byteOffset, fetched.context_ids.byteLength >> 1);
    }
    const words = new WordList(list, annexIds);
    if (words.count !== card.words.words) throw new Error("the word list is incomplete");
    const context = fetched.context ? new WordContext(fetched.context.buffer) : null;
    const filePenalty = card.file_reader?.blank_penalty ?? 0.75;
    const livePenalty = card.live_reader?.blank_penalty ?? 0.75;
    const filePrefix = () => new FilePrefixHead(headMeta, headBuf, card.pieces, words, card.words, filePenalty);
    fileHead = filePrefix();
    liveHead = new LivePrefixReader({ ...headMeta, no_sound_score: livePenalty },
      headBuf, card.pieces, words, card.words, filePrefix());
    if (context) {
      fileHead.useContext(context, card.context);
      liveHead.useContext(context, card.context);
    }
    if (hasHead) {
      const wasmFile = card.simd?.file ?? wasmFilenameForVocab(fileHead.prefix.V);
      if (wasmFile) {
        const kernel = await fetch(new URL(`./js/${wasmFile}`, import.meta.url));
        if (kernel.ok) {
          const wasmBytes = new Uint8Array(await kernel.arrayBuffer());
          if (card.simd?.sha256 && (await sha256Hex(wasmBytes)) !== card.simd.sha256) {
            throw new Error(`WASM module checksum mismatch for ${wasmFile}`);
          }
          try {
            const compiled = await WebAssembly.compile(wasmBytes);
            exactProjection(fileHead.prefix, compiled);
            exactProjection(liveHead, compiled);
          } catch (err) {
            if (err instanceof WebAssembly.CompileError) {
              attachScalarFallbackStats(fileHead.prefix, "simd_unavailable");
              attachScalarFallbackStats(liveHead, "simd_unavailable");
            } else {
              throw err;
            }
          }
        } else {
          attachScalarFallbackStats(fileHead.prefix, "module_missing");
          attachScalarFallbackStats(liveHead, "module_missing");
        }
      } else {
        attachScalarFallbackStats(fileHead.prefix, "unsupported_vocab");
        attachScalarFallbackStats(liveHead, "unsupported_vocab");
      }
    } else {
      fileHead.pureCtc = true;
      fileHead.prefix.pureCtc = true;
      liveHead.pureCtc = true;
    }
    if (context && fetched.context) {
      const beamResp = await fetch(new URL("./js/beam_decoder.wasm", import.meta.url));
      if (beamResp.ok) {
        try {
          const beamMod = await WebAssembly.compile(await beamResp.arrayBuffer());
          const sharedBeam = attachWasmBeam(fileHead.prefix, beamMod, fetched.context.buffer, {
            useHead: hasHead,
            acousticToLexical,
            dictationHead: fileHead,
          });
          attachWasmBeam(liveHead, beamMod, fetched.context.buffer, {
            useHead: hasHead,
            acousticToLexical,
            dictationHead: hasHead ? null : liveHead,
            sharedBeam,
          });
        } catch (err) {
          if (!hasHead) throw new Error(`Pure-CTC card failed to compile beam_decoder.wasm: ${err.message}`);
          if (!(err instanceof WebAssembly.CompileError)) throw err;
        }
      } else if (!hasHead) {
        throw new Error(`Pure-CTC standard card requires ./js/beam_decoder.wasm (${beamResp.status})`);
      }
    }
    if (!hasHead && !fileHead.prefix.wasmBeam) {
      throw new Error("Pure-CTC standard card requires beam_decoder.wasm and context.bin (refusing silent fallback to greedy)");
    }
    if (fetched.bigru && card.homophone_bigru) {
      if (card.homophone_bigru.sha256 && (await sha256Hex(fetched.bigru)) !== card.homophone_bigru.sha256) {
        throw new Error("Inconsistent model files: homophone_bigru checksum mismatch");
      }
      const lexGz = fetched.bigru_lexicon;
      const lexSha = card.homophone_bigru.lexicon?.sha256;
      if (lexGz && lexSha && (await sha256Hex(lexGz)) !== lexSha) {
        throw new Error("Inconsistent model files: homophone_bigru lexicon checksum mismatch");
      }
      activeBigru = openCardBigru(card.homophone_bigru, fetched.bigru, lexGz && (await gunzipText(lexGz)));
      try {
        const bgWasmResp = await fetch(new URL("./js/homophone_bigru.wasm", import.meta.url));
        if (bgWasmResp.ok) {
          const bgMod = await WebAssembly.compile(await bgWasmResp.arrayBuffer());
          activeBigru.attachWasm(bgMod);
        }
      } catch (err) {
        if (!(err instanceof WebAssembly.CompileError)) throw err;
      }
      activeBigruCfg = card.homophone_bigru;
    }
  }
  activeFileHead = fileHead;
  activeLiveHead = liveHead;
  fileReader = await Recognizer.create(ort, card, model, fileHead);
  liveReader = new Recognizer(ort, fileReader.session, card, liveHead);
  await fileReader.transcribe(new Float32Array(16000), null, 0, true); // one short run so the first real one is not slow
  return {
    type: "ready",
    params: card.params,
    bytes: total,
    graph: graphKey,
    lang: card.lang ?? "en",
    profile: isCore ? "core" : "standard",
    decoderStats: {
      hasHead,
      pureCtc: !hasHead,
      wasmBeamActive: Boolean(fileHead?.prefix?.wasmBeam),
      wasmBeamStats: fileHead?.prefix?.wasmBeam?.stats ?? null,
      bigruActive: Boolean(activeBigru),
      bigruWasmActive: Boolean(activeBigru?.wasmActive),
    },
    projectionStats: {
      file: fileHead?.prefix?.projectionStats ?? null,
      live: liveHead?.projectionStats ?? null,
    },
  };
}

// tittle writes the marks, capitals and digits. It is fetched only when the switch is turned on.
async function loadPunct() {
  if (punctuator) return { type: "punct-ready" };
  const get = async (name) => {
    const response = await fetch(new URL("tittle/" + name, ASSETS));
    if (!response.ok) throw new Error(`could not download the punctuation model (${response.status})`);
    return response;
  };
  const [model, pieces, spellings] = await Promise.all([
    get("model.onnx").then((r) => r.arrayBuffer()), get("pieces.txt").then((r) => r.text()), get("spellings.json").then((r) => r.json())]);
  const made = await Punctuator.create(ort, new Uint8Array(model), readPieces(pieces), spellings);
  await made.text(["hello"]);
  punctuator = made;
  return { type: "punct-ready" };
}

async function run({ id, wave, punct }) {
  const started = performance.now();
  const cuts = pieces(wave);
  const text = [];
  const isFr = activeCard?.lang === "fr";
  const cliticStream = isFr ? new CliticDisplayStream() : null;
  // tittle is an English-only punctuator: disable it when running a French model until a French module exists.
  const writer = punct && punctuator && !isFr ? new LiveWriter(punctuator) : null;
  let joined = "", fixed = "", written = null;
  for (const [a, b] of cuts) {
    const part = wave.subarray(a, b);
    let partText = "";
    if (part.length >= MIN_SAMPLES) {
      if (activeBigru && typeof activeFileHead?.readWithNBest === "function") {
        const mel = logMel(part);
        const input = new ort.Tensor("float32", mel.data, [1, mel.frames, N_MELS]);
        const { logits, rows } = await fileReader.session.run({ mel: input });
        const [, steps] = logits.dims;
        const out = activeFileHead.readWithNBest(logits.data, rows ? rows.data : null, steps, {
          nbest: activeBigruCfg?.nbest ?? 8,
          metric: "lexical",
        });
        const finLex = isFr ? acousticToLexical(out.text) : out.text;
        const res = applyHomophoneStack(activeBigru, out.nbest?.candidates ?? [], finLex, {
          wHom: activeBigruCfg?.w_hom ?? 0.6,
          wGen: activeBigruCfg?.w_gen ?? 0.2,
          wFin: activeBigruCfg?.w_fin ?? 0.6,
          tau: activeBigruCfg?.tau ?? 1.5,
          minWordCount: activeBigruCfg?.min_word_count ?? 25,
        });
        bigruEditsTotal += res.edits.length;
        partText = res.text;
      } else {
        partText = (await fileReader.transcribe(part, null, 0, true)).text;
      }
    }
    text.push(partText);
    let add = "";
    if (cliticStream && !activeBigru) {
      const rawDelta = partText ? (joined ? " " + partText : partText) : "";
      add = cliticStream.pushFinal(rawDelta);
      joined += add;
    } else {
      const now = joinTexts(text);
      add = now.startsWith(joined) ? now.slice(joined.length) : " " + now;
      joined = now;
    }
    if (writer) {
      const last = text.length === cuts.length;
      const answer = await writer.update(add + (last ? "" : " "), "", last);
      fixed += answer.fixedAdd;
      written = (fixed + answer.rest).trim();
    }
    self.postMessage({ type: "part", id, text: joined, written, done: text.length, total: cuts.length });
  }
  return {
    type: "result",
    id,
    text: joined,
    written,
    seconds: wave.length / 16000,
    ms: performance.now() - started,
    decoderStats: {
      wasmBeamActive: Boolean(activeFileHead?.prefix?.wasmBeam),
      wasmBeamStats: activeFileHead?.prefix?.wasmBeam?.stats ?? null,
      bigruActive: Boolean(activeBigru),
      bigruWasmActive: Boolean(activeBigru?.wasmActive),
      bigruStats: activeBigru?.stats ?? null,
      bigruEditsTotal,
    },
    projectionStats: activeFileHead?.prefix?.projectionStats ?? null,
  };
}

// Runs caption passes for as long as one is due. Passes share the queue with file runs.
async function pump(l) {
  if (l.busy) return;
  l.busy = true;
  try {
    while (live === l && (l.ending || l.captions.due())) {
      await new Promise((resolve) => setTimeout(resolve, 0)); // take in the audio that is already waiting
      if (live !== l) break;
      const flush = l.ending;
      const started = performance.now();
      const job = queue.then(async () => {
        let update = await l.captions.step(flush);
        if (!l.writer || (!update && !flush)) return update;
        // At the end the writer closes the text even when no audio was left to read.
        update ??= { end: l.captions.total, ran: false, finalAdd: "", pending: "" };
        update.written = await l.writer.update(update.finalAdd, update.pending, flush);
        return update;
      });
      queue = job.catch(() => {});
      const update = await job;
      if (update) {
        const finalAdd = l.cliticStream ? l.cliticStream.pushFinal(update.finalAdd) : update.finalAdd;
        const pending = l.cliticStream ? l.cliticStream.formatPending(update.pending) : update.pending;
        const written = update.written ? { fixedAdd: update.written.fixedAdd, rest: update.written.rest } : null;
        self.postMessage({ type: "caption", finalAdd, pending, written, seconds: update.end / 16000,
          ms: update.ran ? performance.now() - started : null });
      }
      if (flush) {
        stopLive();
        self.postMessage({ type: "live-done", projectionStats: activeLiveHead?.projectionStats ?? null });
      }
    }
  } catch (error) {
    if (live === l) stopLive();
    self.postMessage({ type: "error", message: String(error?.message ?? error) });
  }
  l.busy = false;
}

function startLive(port, punct) {
  stopLive();
  if (!liveReader) throw new Error("the model is not loaded");
  const isCore = activeCard?.profile === "core" || !activeCard?.words;
  const isFr = activeCard?.lang === "fr";
  const useReader = Boolean(activeLiveHead);
  const l = {
    port,
    captions: new LiveCaptions(liveReader, { head: useReader, inside: !isCore && useReader, carryHead: !isCore && useReader }),
    cliticStream: isFr ? new CliticDisplayStream() : null,
    writer: punct && punctuator && !isFr ? new LiveWriter(punctuator) : null,
    busy: false,
    ending: false,
  };
  live = l;
  port.onmessage = ({ data }) => {
    if (live !== l) return;
    if (data.samples) l.captions.push(data.samples);
    if (data.end) l.ending = true;
    pump(l);
  };
}

function stopLive() {
  live?.port.close();
  live = null;
}

self.onmessage = ({ data }) => {
  if (data.type === "live-start" || data.type === "live-stop") {
    try {
      if (data.type === "live-start") startLive(data.port, data.punct);
      else stopLive();
    } catch (error) {
      self.postMessage({ type: "error", message: String(error?.message ?? error) });
    }
    return;
  }
  queue = queue
    .then(async () => {
      if (data.type === "load") self.postMessage(await load(data));
      else if (data.type === "run") self.postMessage(await run(data));
      else if (data.type === "punct-load") self.postMessage(await loadPunct());
    })
    .catch((error) => self.postMessage({ type: data.type === "punct-load" ? "punct-error" : "error", id: data.id, message: String(error?.message ?? error) }));
};
