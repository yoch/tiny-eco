#!/usr/bin/env node
// Fast WASM Phase 2 evaluator on frozen S2 200h (972 clips across 6 dev domains).
// Runs ONNX encoder ONCE per clip, then evaluates multiple decoder configurations cleanly:
//   - head2_c0_10m         : shipped Stage 2a/3 Head2 + trie 131k + C0 10 MB (+ top-8 N-best)
//   - ctc_nohead_c0_10m    : pure CTC beam (useHead=false) + trie 131k + C0 10 MB (+ top-8 N-best)
//   - head2_c0_5m          : optional C0 5 MB table pruned from exact same KenLM model
//   - ctc_nohead_c0_5m     : optional pure CTC + C0 5 MB
// Saves compact summary JSON, per-clip JSONL (for bootstrap & fr_error_diag), and N-best JSONL (for Bi-GRU reranker).
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import * as ort from "onnxruntime-web";
import { WordList } from "../js/listhead.mjs";
import { FilePrefixHead } from "../js/file_prefix.mjs";
import { WordContext } from "../js/word_context.mjs";
import { attachWasmBeam } from "../js/beam_decoder.mjs";
import { acousticToLexical } from "../js/text_fr.mjs";

const N_MELS = 80;
const MEL_U8_OFFSET = 23.1;
const MEL_U8_SCALE = 7.0;
const whole = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);

function parseArgs(argv) {
  const cfg = {
    model: "runs/s2_200h_final",
    data: "feats/s2_fr",
    splits: [
      "fleursval-dev",
      "mlsdev-dev",
      "voxpopuli_dev_00-dev",
      "cv_fr_dev-dev",
      "vibravox_noisy_dev_00-dev",
      "vibravox_clean_dev_00-dev",
    ],
    graph: "fp16",
    maxClips: 200,
    c05m: null,
    c05mIds: null,
    out: null,
    perClipOut: null,
    nbestOut: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--model") cfg.model = argv[++i];
    else if (a === "--data") cfg.data = argv[++i];
    else if (a === "--graph") cfg.graph = argv[++i];
    else if (a === "--max-clips") cfg.maxClips = parseInt(argv[++i], 10);
    else if (a === "--c0-5m") cfg.c05m = argv[++i];
    else if (a === "--c0-5m-ids") cfg.c05mIds = argv[++i];
    else if (a === "--out") cfg.out = argv[++i];
    else if (a === "--per-clip-out") cfg.perClipOut = argv[++i];
    else if (a === "--nbest-out") cfg.nbestOut = argv[++i];
  }
  return cfg;
}

function f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function readClipMel(dataDir, splitName, item) {
  const f16 = path.join(dataDir, `${splitName}.mel.f16`);
  const u8 = path.join(dataDir, `${splitName}.mel.u8`);
  const isF16 = fs.existsSync(f16);
  const p = isF16 ? f16 : u8;
  const total = item.n * N_MELS;
  const fd = fs.openSync(p, "r");
  const out = new Float32Array(total);
  try {
    if (isF16) {
      const buf = Buffer.allocUnsafe(total * 2);
      fs.readSync(fd, buf, 0, total * 2, item.off * N_MELS * 2);
      const u16 = new Uint16Array(buf.buffer, buf.byteOffset, total);
      for (let i = 0; i < total; i++) out[i] = f16ToF32(u16[i]);
    } else {
      const buf = Buffer.allocUnsafe(total);
      fs.readSync(fd, buf, 0, total, item.off * N_MELS);
      for (let i = 0; i < total; i++) out[i] = buf[i] / MEL_U8_SCALE - MEL_U8_OFFSET;
    }
  } finally {
    fs.closeSync(fd);
  }
  return out;
}

function loadProvenanceSpeakers(dataDir, splitName) {
  const map = new Map();
  const p = path.join(dataDir, `${splitName}.provenance.jsonl`);
  if (!fs.existsSync(p)) return map;
  for (const line of fs.readFileSync(p, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try {
      const o = JSON.parse(line);
      if (o.id != null && o.speaker_id != null) map.set(String(o.id), String(o.speaker_id));
    } catch {}
  }
  return map;
}

function wordEdits(a, b) {
  const m = a.length, n = b.length;
  const prev = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    let diag = prev[0];
    prev[0] = i;
    for (let j = 1; j <= n; j++) {
      const cur = prev[j];
      prev[j] = Math.min(prev[j] + 1, prev[j - 1] + 1, diag + (a[i - 1] === b[j - 1] ? 0 : 1));
      diag = cur;
    }
  }
  return prev[n];
}

const splitWords = (s) => (s ? s.trim().split(/\s+/).filter(Boolean) : []);

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  const modelDir = path.resolve(cfg.model);
  const dataDir = path.resolve(cfg.data);

  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  const card = JSON.parse(fs.readFileSync(path.join(modelDir, "model.json"), "utf8"));
  const session = await ort.InferenceSession.create(fs.readFileSync(path.join(modelDir, card.files[cfg.graph])), {
    executionProviders: ["wasm"],
  });

  const hasHead = Boolean(card.head);
  let headMeta = card.head;
  let headBuf;
  if (hasHead) {
    headBuf = whole(fs.readFileSync(path.join(modelDir, card.head.file)));
  } else {
    // Pure-CTC v2 model (no head.bin): supply minimal 4-aligned dummy head layout (never used when useHead=false).
    const V = card.pieces.length;
    const J = 4, D = 4, P = 4, K = 2, G = 1;
    const specs = [
      ["enc.weight", [J, D]], ["enc.bias", [J]],
      ["out.weight", [V, J]], ["out.bias", [V]],
      ["flag.weight", [2, J]],
      ["emb.weight", [V, P]],
      ["ctx.weight", [P, K * P]], ["ctx.bias", [P]],
      ["dec.weight", [J, P]], ["dec.bias", [J]],
    ];
    let off = 0;
    const tensors = specs.map(([name, shape]) => {
      const len = shape.reduce((a, b) => a * b, 1);
      const t = { name, shape, offset: off };
      off += len;
      return t;
    });
    headMeta = { k: K, groups: G, no_sound_score: card.file_reader.blank_penalty ?? 0.75, row_size: D, tensors };
    headBuf = new Float32Array(off).buffer;
  }
  const wordsTxt = gunzipSync(fs.readFileSync(path.join(modelDir, card.words.file))).toString("utf8");
  const ctx10IdsBuf = whole(fs.readFileSync(path.join(modelDir, card.context_ids.file)));
  const ctx10Buf = whole(fs.readFileSync(path.join(modelDir, card.context.file)));
  const wl10 = new WordList(wordsTxt, ctx10IdsBuf);
  const wc10 = new WordContext(ctx10Buf);
  const beamMod = await WebAssembly.compile(fs.readFileSync(path.resolve("js/beam_decoder.wasm")));

  const makeReader = (wl, wc, ctxBuf, useHead) => {
    const r = new FilePrefixHead(headMeta, headBuf, card.pieces, wl, card.words, card.file_reader.blank_penalty);
    r.useContext(wc, card.context);
    attachWasmBeam(r.prefix, beamMod, ctxBuf, { useHead, acousticToLexical, dictationHead: r });
    return r;
  };

  const readers = hasHead
    ? { head2_c0_10m: makeReader(wl10, wc10, ctx10Buf, true), ctc_nohead_c0_10m: makeReader(wl10, wc10, ctx10Buf, false) }
    : { ctc_nohead_c0_10m: makeReader(wl10, wc10, ctx10Buf, false) };

  if (cfg.c05m) {
    const ctx5Buf = whole(fs.readFileSync(path.resolve(cfg.c05m)));
    const ctx5IdsBuf = cfg.c05mIds ? whole(fs.readFileSync(path.resolve(cfg.c05mIds))) : null;
    const wl5 = new WordList(wordsTxt, ctx5IdsBuf);
    const wc5 = new WordContext(ctx5Buf);
    if (hasHead) readers.head2_c0_5m = makeReader(wl5, wc5, ctx5Buf, true);
    readers.ctc_nohead_c0_5m = makeReader(wl5, wc5, ctx5Buf, false);
  }

  const sysNames = Object.keys(readers);
  const bySplit = {};
  const perClipLines = [];
  const nbestLines = [];

  for (const sp of cfg.splits) {
    const idxAll = JSON.parse(fs.readFileSync(path.join(dataDir, `${sp}.index.json`), "utf8"));
    const items = cfg.maxClips > 0 ? idxAll.slice(0, cfg.maxClips) : idxAll;
    const spkMap = loadProvenanceSpeakers(dataDir, sp);
    const acc = Object.fromEntries(sysNames.map((s) => [s, { err: 0, words: 0, ms: 0, o8Err: 0, o8Top1Err: 0, beamErr: 0 }]));
    let audioS = 0, encMs = 0;

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const mel = readClipMel(dataDir, sp, it);
      const inp = new ort.Tensor("float32", mel, [1, it.n, N_MELS]);
      const te0 = performance.now();
      const out = await session.run({ mel: inp });
      encMs += performance.now() - te0;
      const logits = new Float32Array(out.logits.data);
      const rows = out.rows ? new Float32Array(out.rows.data) : new Float32Array(out.logits.dims[1] * headMeta.row_size);
      const steps = out.logits.dims[1];
      inp.dispose(); out.logits.dispose(); if (out.rows) out.rows.dispose();

      audioS += it.n / 100;
      const refLex = acousticToLexical(it.text);
      const refW = splitWords(refLex);
      const preds = {};
      const nbestBySys = {};
      let o8Top1 = null, o8Best = null;

      for (const s of sysNames) {
        const r = readers[s];
        const t0 = performance.now();
        // Single pass: beam+nbest=8+applyWordList (since beam/shortlist aren't overridden, readWithNBest runs once!)
        const res = r.readWithNBest(logits, rows, steps, { nbest: 8, metric: "lexical" });
        acc[s].ms += performance.now() - t0;
        const hypLex = acousticToLexical(res.text);
        preds[s] = hypLex;
        acc[s].err += wordEdits(refW, splitWords(hypLex));
        acc[s].words += refW.length;

        const cands = res.nbest?.candidates ?? [];
        const bTop1 = cands[0]?.lexicalText ?? hypLex;
        const bTop1E = wordEdits(refW, splitWords(bTop1));
        let minE = bTop1E;
        let bestTxt = bTop1;
        for (const c of cands) {
          const d = wordEdits(refW, splitWords(c.lexicalText));
          if (d < minE) { minE = d; bestTxt = c.lexicalText; }
        }
        acc[s].o8Top1Err += bTop1E;
        acc[s].o8Err += minE;
        if (s === "head2_c0_10m") { o8Top1 = bTop1; o8Best = bestTxt; }

        if (cfg.nbestOut && (s === "head2_c0_10m" || s === "ctc_nohead_c0_10m" || s === "head2_c0_5m" || s === "ctc_nohead_c0_5m")) {
          nbestBySys[s] = {
            final_text: hypLex,
            candidates: cands.map((c) => ({
              rank: c.rank,
              text: c.lexicalText,
              score: c.score,
              log_ac: c.components?.logAcousticMass ?? 0,
              ctx_rank: c.components?.contextRank ?? 0,
              units: c.components?.units ?? 0,
              words: c.components?.wordCount ?? 0,
              unlisted: c.components?.unlistedCount ?? 0,
            })),
          };
        }
      }

      if (cfg.perClipOut) {
        perClipLines.push(JSON.stringify({
          split: sp,
          id: it.id,
          row_offset: it.off,
          speaker_id: it.speaker_id ?? spkMap.get(String(it.id)) ?? null,
          n_frames: it.n,
          ref_acoustic: it.text,
          ref_lexical: refLex,
          oracle8_top1: o8Top1,
          oracle8_best: o8Best,
          preds,
        }));
      }
      if (cfg.nbestOut) {
        nbestLines.push(JSON.stringify({
          split: sp,
          id: it.id,
          row_offset: it.off,
          n_frames: it.n,
          speaker_id: it.speaker_id ?? spkMap.get(String(it.id)) ?? null,
          ref_lexical: refLex,
          systems: nbestBySys,
        }));
      }
      if ((i + 1) % 100 === 0) console.error(`[p2:${sp}] ${i + 1}/${items.length}`);
    }

    const spOut = { clips: items.length, audio_s: Number(audioS.toFixed(2)), encoder_rtfx: Number((audioS / (encMs / 1000)).toFixed(2)), systems: {} };
    for (const s of sysNames) {
      const a = acc[s];
      spOut.systems[s] = {
        wer_pct: Number(((100 * a.err) / Math.max(1, a.words)).toFixed(3)),
        errors: a.err,
        words: a.words,
        beam_top1_wer_pct: Number(((100 * a.o8Top1Err) / Math.max(1, a.words)).toFixed(3)),
        oracle8_wer_pct: Number(((100 * a.o8Err) / Math.max(1, a.words)).toFixed(3)),
        oracle8_gap_pp: Number(((100 * (a.o8Top1Err - a.o8Err)) / Math.max(1, a.words)).toFixed(3)),
        decode_ms: Number(a.ms.toFixed(1)),
        total_rtfx: Number((audioS / ((encMs + a.ms) / 1000)).toFixed(2)),
      };
    }
    bySplit[sp] = spOut;
  }

  const macro = {};
  const micro = {};
  for (const s of sysNames) {
    macro[s] = Number((cfg.splits.reduce((acc, sp) => acc + bySplit[sp].systems[s].wer_pct, 0) / cfg.splits.length).toFixed(3));
    const totErr = cfg.splits.reduce((acc, sp) => acc + bySplit[sp].systems[s].errors, 0);
    const totW = cfg.splits.reduce((acc, sp) => acc + bySplit[sp].systems[s].words, 0);
    micro[s] = Number(((100 * totErr) / Math.max(1, totW)).toFixed(3));
  }

  const report = {
    schema: "tiny-eco-fr-p2-baselines-v1",
    model: cfg.model,
    graph: cfg.graph,
    splits: cfg.splits,
    macro_wer_pct: macro,
    micro_wer_pct: micro,
    by_split: bySplit,
  };
  if (cfg.perClipOut) {
    fs.mkdirSync(path.dirname(path.resolve(cfg.perClipOut)), { recursive: true });
    fs.writeFileSync(path.resolve(cfg.perClipOut), perClipLines.join("\n") + "\n");
  }
  if (cfg.nbestOut) {
    fs.mkdirSync(path.dirname(path.resolve(cfg.nbestOut)), { recursive: true });
    fs.writeFileSync(path.resolve(cfg.nbestOut), nbestLines.join("\n") + "\n");
  }
  if (cfg.out) {
    fs.mkdirSync(path.dirname(path.resolve(cfg.out)), { recursive: true });
    fs.writeFileSync(path.resolve(cfg.out), JSON.stringify(report, null, 2) + "\n");
  }
  console.log(JSON.stringify(report, null, 2));
  await session.release();
}

main().catch((e) => { console.error(e); process.exit(1); });
