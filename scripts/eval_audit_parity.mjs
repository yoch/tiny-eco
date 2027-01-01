#!/usr/bin/env node
// LOT G.5: does Chrome write what Node writes? The same exported bundle reads the same recordings in both, separately in
//   file    the whole recording, full stack (beam + word context + N-best + Bi-GRU)
//   stream  live captions in lock-step 100 ms blocks (beam + word context; the Bi-GRU does not run on captions)
// Publishes counts of differences and the identity (bytes, SHA-256) of every model file, kernel and runtime, and the
// byte budget. No transcript and no recording is written in the report.
//
//   node scripts/eval_audit_parity.mjs --model BUNDLE --qa-dir data/pilot_qa [--wavs DIR] [--shards 3] --out report.json
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import * as ort from "onnxruntime-web";
import { open } from "../js/tiny-eco.mjs";

const SELF = fileURLToPath(import.meta.url);
const ROOT = path.resolve(path.dirname(SELF), "..");
const { values: a } = parseArgs({ options: {
  model: { type: "string" }, "qa-dir": { type: "string" }, wavs: { type: "string" }, shards: { type: "string", default: "3" },
  out: { type: "string" }, chrome: { type: "string" }, replay: { type: "string" }, "limit-mb": { type: "string", default: "25" },
} });

function readWav(file) {
  const b = fs.readFileSync(file);
  let p = 12;
  while (b.toString("latin1", p, p + 4) !== "data") p += 8 + b.readUInt32LE(p + 4) + (b.readUInt32LE(p + 4) & 1);
  const n = Math.min(b.readUInt32LE(p + 4), b.length - p - 8) >> 1;
  return Float32Array.from({ length: n }, (_, i) => b.readInt16LE(p + 8 + 2 * i) / 32768);
}
const wavPath = (file) => [a["qa-dir"], a.wavs].filter(Boolean).map((d) => path.join(d, file)).find((f) => fs.existsSync(f));

/** Child process: reads in Node the clips of one Chrome result. */
async function replay() {
  const eco = await open(path.resolve(a.model), ort, { graph: "int8", threads: 1 });
  const chrome = JSON.parse(fs.readFileSync(a.replay, "utf8"));
  const file = {}, stream = {};
  for (const r of chrome.fileResults) file[r.file] = await eco.transcribe(readWav(wavPath(r.file)));
  for (const r of chrome.streamResults) {
    const live = eco.captions(), wave = readWav(wavPath(r.file));
    let text = "";
    for (let i = 0; i < wave.length; i += 1600) text += await live.push(wave.subarray(i, i + 1600));
    stream[r.file] = (text + (await live.end())).trim();
  }
  fs.writeFileSync(a.out, JSON.stringify({ file, stream, decoder: eco.decoderStats?.() ?? null, projection: eco.projectionStats() }));
  await eco.close();
}

const run = (argv) => new Promise((resolve, reject) => execFile(process.execPath, argv, { cwd: ROOT, maxBuffer: 1 << 28 },
  (err, out, stderr) => (err ? reject(new Error(`${path.basename(argv[0])}: ${stderr || err.message}\n${out.slice(-600)}`)) : resolve(out))));

const identity = (file, name = path.basename(file)) => {
  const b = fs.readFileSync(file);
  return { name, bytes: b.length, sha256: crypto.createHash("sha256").update(b).digest("hex") };
};
const sum = (list) => list.reduce((t, x) => t + x.bytes, 0);

function compare(pairs) {
  const split = (t) => t.split(/\s+/).filter(Boolean);
  const differing = pairs.filter((p) => p.node !== p.chrome);
  return {
    clips: pairs.length, seconds: Number(pairs.reduce((t, p) => t + p.seconds, 0).toFixed(1)),
    words: pairs.reduce((t, p) => t + split(p.node).length, 0),
    identical: pairs.length - differing.length, different: differing.length,
    empty_on_silence: pairs.filter((p) => p.silence).every((p) => !p.node && !p.chrome),
    empty_on_speech: pairs.filter((p) => !p.silence && (!p.node || !p.chrome)).length,
    transcripts_sha256: Object.fromEntries(["node", "chrome"].map((k) => [k, crypto.createHash("sha256").update(JSON.stringify(pairs.map((p) => [p.file, p[k]]))).digest("hex")])),
    different_clips: differing.map((p) => p.file),
  };
}

async function main() {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "tiny-eco-parity-"));
  const shards = Number(a.shards);
  const common = ["--model", path.resolve(a.model), "--qa-dir", path.resolve(a["qa-dir"]), ...(a.wavs ? ["--wavs", path.resolve(a.wavs)] : [])];
  try {
    const parts = await Promise.all(Array.from({ length: shards }, async (_, i) => {
      const chrome = path.join(tmp, `chrome_${i}.json`), node = path.join(tmp, `node_${i}.json`);
      await run(["scripts/verify_browser_chrome.mjs", ...common, "--stream", "--shard", `${i}/${shards}`, "--timeout", "240", "--out", chrome, ...(a.chrome ? ["--chrome", a.chrome] : [])]);
      await run([SELF, ...common, "--replay", chrome, "--out", node]);
      return { chrome: JSON.parse(fs.readFileSync(chrome, "utf8")), node: JSON.parse(fs.readFileSync(node, "utf8")) };
    }));
    const pairs = (mode) => parts.flatMap(({ chrome, node }) => chrome[`${mode}Results`].map((r) => ({
      file: r.file, seconds: r.seconds, silence: Boolean(r.is_silence), chrome: r.text, node: node[mode][r.file] }))).sort((x, y) => (x.file < y.file ? -1 : 1));

    const card = JSON.parse(fs.readFileSync(path.join(a.model, "model.json"), "utf8"));
    const needed = [card.files.int8, card.head?.file, card.words?.file, card.context?.file, card.context_ids?.file, card.homophone_bigru?.file, card.homophone_bigru?.lexicon?.file].filter(Boolean);
    const assets = ["model.json", ...needed].map((f) => identity(path.join(a.model, f)));
    const requested = new Set(parts.flatMap(({ chrome }) => chrome.servedFiles));
    // tittle (English punctuation) is never used with a French model: the QA server answers with a stub.
    const code = [...requested].filter((u) => /\.(m?js|wasm)$/.test(u) && !u.startsWith("/vendor/") && !u.startsWith("/tittle/")).sort().map((u) => identity(u.startsWith("/js/") ? path.join(ROOT, u) : path.join(ROOT, "web/public", u), u));
    const runtime = [...requested].filter((u) => u.startsWith("/vendor/ort/")).sort().map((u) => identity(path.join(ROOT, "node_modules/onnxruntime-web/dist", path.basename(u)), path.basename(u)));
    const undeclared = [...requested].filter((u) => u.startsWith("/assets/") && !assets.some((x) => `/assets/${x.name}` === u));
    const limit = Number(a["limit-mb"]) * 1e6, assetBytes = sum(assets), codeBytes = sum(code);
    const stats = parts.map(({ chrome, node }) => ({ chrome: chrome.ready.decoderStats, chromeGraph: chrome.ready.graph, node: node.decoder }));
    const file = compare(pairs("file")), stream = compare(pairs("stream"));
    const report = {
      schema: "tiny-eco-fr-audit-parity-v1",
      node: process.version, chrome: parts[0].chrome.browser.product ?? parts[0].chrome.browser.Browser, graph: "int8",
      external_requests: parts.reduce((t, p) => t + p.chrome.externalRequests.length, 0),
      console_errors: parts.reduce((t, p) => t + p.chrome.consoleErrors.length, 0),
      file: { chain: "encoder INT8 + WASM beam + word context + N-best 8 + Bi-GRU WASM", ...file },
      stream: { chain: "encoder INT8 + WASM beam + word context, 8 s window, 0.4 s hop, lock-step; no Bi-GRU", ...stream },
      no_silent_fallback: stats.every((s) => s.chromeGraph === "int8" && s.chrome.wasmBeamActive && s.chrome.bigruActive && s.chrome.bigruWasmActive),
      decoder_stats: stats[0],
      budget: {
        limit_bytes: limit, asset_bytes: assetBytes, asset_margin_bytes: limit - assetBytes,
        code_and_kernel_bytes: codeBytes, assets_code_and_kernels_bytes: assetBytes + codeBytes, margin_with_code_bytes: limit - assetBytes - codeBytes,
        onnx_runtime_bytes: sum(runtime), requested_but_not_counted: undeclared,
      },
      assets, code, runtime,
    };
    report.ok = !file.different && !stream.different && file.empty_on_silence && stream.empty_on_silence && !file.empty_on_speech && report.no_silent_fallback && !undeclared.length && !report.external_requests;
    fs.writeFileSync(a.out, JSON.stringify(report, null, 2) + "\n");
    console.log(JSON.stringify({ ...report, assets: undefined, code: undefined, runtime: undefined }, null, 2));
    if (!report.ok) process.exitCode = 1;
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

(a.replay ? replay() : main()).catch((e) => { console.error(e); process.exit(1); });
