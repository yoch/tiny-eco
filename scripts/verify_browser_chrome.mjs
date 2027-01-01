#!/usr/bin/env node
// Real single-thread offline browser QA harness using headless Google Chrome + CDP.
// Serves the French bundle + ORT Web + worker.js strictly from 127.0.0.1, monitors
// every Network.requestWillBeSent event to assert ZERO external network requests,
// and tests file decode, silence, and two independent chunked live caption sessions.
//
// Usage:
//   node scripts/verify_browser_chrome.mjs --model runs/s13_pilot_final --qa-dir data/pilot_qa [--out reports/s13_pilot/browser_qa.json]
//     --wavs DIR   also decode every 16 kHz mono WAV of DIR (file mode), e.g. for the comparison with Node
//     --stream     also caption every clip live, in lock-step: 100 ms blocks, and the next hop is only sent once the pass
//                  of the last one has answered, so that the passes do not depend on the speed of the machine
//     --shard i/n  keep one clip in n (parallel runs); --timeout SECONDS (default 90)
//     --memory     measure the memory of the renderer process, of the JavaScript heaps and of every WebAssembly memory
//                  (ONNX Runtime included) from the empty page to the end of the sessions; not for timing
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn, execFile } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const args = process.argv.slice(2);
const value = (name, fallback = null) => {
  const i = args.indexOf(name);
  return i < 0 ? fallback : args.splice(i, 2)[1];
};
const modelDir = path.resolve(ROOT, value("--model", "runs/s13_pilot_final"));
const qaDir = path.resolve(ROOT, value("--qa-dir", "data/pilot_qa"));
const outJson = value("--out", null);
const wavDir = value("--wavs", null);
const measureMemory = args.includes("--memory");
const streamAll = args.includes("--stream");
const [shard, shards] = value("--shard", "0/1").split("/").map(Number);
const timeoutMs = 1000 * Number(value("--timeout", "90"));
const chromeBin = value("--chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome");

if (!fs.existsSync(chromeBin)) {
  console.error(`Chrome binary not found at ${chromeBin}`);
  process.exit(1);
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".bin": "application/octet-stream",
  ".u16le": "application/octet-stream",
  ".gz": "application/octet-stream",
  ".wav": "audio/wav",
};

// Loaded before the worker: records every WebAssembly memory it creates. They never shrink, so their size is their peak.
const PROBE_JS = `
const found = [];
const add = (m, from) => { if (m instanceof WebAssembly.Memory && !found.some((f) => f.m === m)) found.push({ m, from }); };
const scan = (instance, imports) => {
  const names = Object.keys(instance.exports);
  const from = names.includes("trie_step") ? "homophone_bigru" : names.includes("wasm_heap_bytes") ? "beam_decoder" : names.length > 100 || imports ? "onnxruntime" : names.slice(0, 3).join(",");
  for (const v of Object.values(instance.exports)) add(v, from);
  for (const ns of Object.values(imports ?? {})) for (const v of Object.values(ns ?? {})) add(v, from);
};
const { instantiate, instantiateStreaming, Instance } = WebAssembly;
WebAssembly.instantiate = async (source, imports) => { const r = await instantiate(source, imports); scan(r.instance ?? r, imports); return r; };
WebAssembly.instantiateStreaming = async (source, imports) => { const r = await instantiateStreaming(source, imports); scan(r.instance, imports); return r; };
WebAssembly.Instance = new Proxy(Instance, { construct(T, [mod, imports]) { const i = new T(mod, imports); scan(i, imports && Object.keys(imports).length ? imports : null); return i; } });
globalThis.__wasmMemories = () => found.map(({ m, from }) => ({ from, bytes: m.buffer.byteLength }));
`;

const QA_HTML = `<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>tiny-eco-fr browser QA</title></head>
<body><pre id="log">starting...</pre>
<script type="module">
const MEMORY = new URLSearchParams(location.search).has("memory"), STREAM = new URLSearchParams(location.search).has("stream");
// Each step waits until Node has sampled the memory of the process.
window.__step = (name) => new Promise((done) => { window.__STEP__ = { name, done }; });
function parseWav16kMono(buf) {
  const dv = new DataView(buf);
  let at = 12, fmt = null;
  while (at + 8 <= dv.byteLength) {
    const id = String.fromCharCode(dv.getUint8(at), dv.getUint8(at + 1), dv.getUint8(at + 2), dv.getUint8(at + 3));
    const size = dv.getUint32(at + 4, true);
    const start = at + 8;
    if (id === "fmt ") {
      fmt = { code: dv.getUint16(start, true), ch: dv.getUint16(start + 2, true), rate: dv.getUint32(start + 4, true), bits: dv.getUint16(start + 14, true) };
    } else if (id === "data") {
      if (!fmt || fmt.ch !== 1 || fmt.rate !== 16000) throw new Error("expected 16kHz mono wav");
      const n = Math.min(dv.byteLength - start, size) >> 1;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = dv.getInt16(start + 2 * i, true) / 32768;
      return out;
    }
    at = start + size + (size & 1);
  }
  throw new Error("no data chunk");
}

function runWorkerQA() {
  return new Promise(async (resolve, reject) => {
    if (MEMORY) await window.__step("page");
    const worker = new Worker(MEMORY ? "./probe_worker.js" : "./worker.js", { type: "module" });
    const pendingResolvers = new Map();
    let readyResolve, readyReject;
    const readyPromise = new Promise((res, rej) => { readyResolve = res; readyReject = rej; });
    let liveCollector = null;

    worker.onerror = (e) => reject(new Error("worker error: " + (e.message || String(e))));
    worker.onmessage = ({ data }) => {
      if (data.type === "ready") readyResolve(data);
      else if (data.type === "result") {
        const fn = pendingResolvers.get(data.id);
        if (fn) { pendingResolvers.delete(data.id); fn(data); }
      } else if (data.type === "caption" && liveCollector) {
        liveCollector.chunks.push(data.finalAdd || "");
        if (data.ms != null) liveCollector.passMs.push(data.ms);
        liveCollector.covered?.(Math.round(data.seconds * 16000));
      } else if (data.type === "live-done" && liveCollector) {
        const done = liveCollector;
        liveCollector = null;
        done.resolve({
          text: done.chunks.join("").trim(),
          chunks: done.chunks.filter(Boolean),
          passMs: done.passMs,
          projectionStats: data.projectionStats,
        });
      } else if (data.type === "error") {
        const err = new Error(data.message || "worker error");
        if (readyReject) { readyReject(err); readyReject = null; }
        if (liveCollector) { liveCollector.reject(err); liveCollector = null; }
        reject(err);
      }
    };

    try {
      const tLoad0 = performance.now();
      worker.postMessage({ type: "load" });
      const ready = await readyPromise;
      readyReject = null;
      const loadMs = performance.now() - tLoad0;
      if (MEMORY) await window.__step("loaded");

      const manifest = await (await fetch("./qa_audio/manifest.json")).json();
      const fileResults = [];
      for (let i = 0; i < manifest.clips.length; i++) {
        const clip = manifest.clips[i];
        if (clip.invalid_sr) continue;
        const buf = await (await fetch("./qa_audio/" + clip.file)).arrayBuffer();
        const wave = parseWav16kMono(buf);
        const id = "clip_" + i;
        const res = await new Promise((res) => {
          pendingResolvers.set(id, res);
          worker.postMessage({ type: "run", id, wave, punct: false });
        });
        fileResults.push({
          name: clip.name,
          file: clip.file,
          is_silence: Boolean(clip.is_silence),
          text: res.text,
          seconds: res.seconds,
          ms: res.ms,
          rtfx: res.ms > 0 ? (res.seconds * 1000) / res.ms : null,
          projectionStats: res.projectionStats,
        });
      }

      if (MEMORY) await window.__step("files");
      // Two independent live caption sessions streamed in 160 ms (2560-sample) chunks + final flush
      const speechClips = manifest.clips.filter((c) => !c.is_silence && !c.invalid_sr).slice(0, 2);
      const liveResults = [];
      for (const clip of speechClips) {
        const buf = await (await fetch("./qa_audio/" + clip.file)).arrayBuffer();
        const wave = parseWav16kMono(buf);
        const ch = new MessageChannel();
        const t0 = performance.now();
        const sessionDone = new Promise((res, rej) => {
          liveCollector = { chunks: [], passMs: [], resolve: res, reject: rej };
        });
        worker.postMessage({ type: "live-start", port: ch.port2, punct: false }, [ch.port2]);
        const stepSamples = 2560; // 160 ms chunks
        for (let off = 0; off < wave.length; off += stepSamples) {
          const part = wave.slice(off, Math.min(wave.length, off + stepSamples));
          ch.port1.postMessage({ samples: part }, [part.buffer]);
          await new Promise((r) => setTimeout(r, 8));
        }
        ch.port1.postMessage({ end: true });
        const lr = await sessionDone;
        ch.port1.close();
        liveResults.push({
          name: clip.name,
          file: clip.file,
          seconds: wave.length / 16000,
          totalMs: performance.now() - t0,
          text: lr.text,
          chunksCount: lr.chunks.length,
          passCount: lr.passMs.length,
          p95PassMs: lr.passMs.length ? [...lr.passMs].sort((a, b) => a - b)[Math.min(lr.passMs.length - 1, Math.floor(0.95 * lr.passMs.length))] : null,
          projectionStats: lr.projectionStats,
        });
      }

      const streamResults = [];
      for (const clip of STREAM ? manifest.clips.filter((c) => !c.invalid_sr) : []) {
        const wave = parseWav16kMono(await (await fetch("./qa_audio/" + clip.file)).arrayBuffer());
        const ch = new MessageChannel();
        const sessionDone = new Promise((res, rej) => { liveCollector = { chunks: [], passMs: [], resolve: res, reject: rej }; });
        worker.postMessage({ type: "live-start", port: ch.port2, punct: false }, [ch.port2]);
        for (let off = 0; off < wave.length; off += 1600) {
          const part = wave.slice(off, off + 1600), total = off + part.length;
          const pass = total % 6400 === 0 ? new Promise((res) => { liveCollector.covered = (end) => end >= total && res(); }) : null;
          ch.port1.postMessage({ samples: part }, [part.buffer]);
          await pass;
        }
        ch.port1.postMessage({ end: true });
        const lr = await sessionDone;
        ch.port1.close();
        streamResults.push({ name: clip.name, file: clip.file, is_silence: Boolean(clip.is_silence), seconds: wave.length / 16000, text: lr.text, passes: lr.passMs.length, passMs: lr.passMs });
      }

      if (MEMORY) await window.__step("live");
      worker.terminate();
      const mem = performance.memory ? {
        usedJSHeapSize: performance.memory.usedJSHeapSize,
        totalJSHeapSize: performance.memory.totalJSHeapSize,
      } : null;
      resolve({
        ok: true,
        userAgent: navigator.userAgent,
        hardwareConcurrency: navigator.hardwareConcurrency,
        ready,
        loadMs,
        fileResults,
        liveResults,
        ...(STREAM ? { streamResults } : {}),
        memory: mem,
      });
    } catch (err) {
      worker.terminate();
      reject(err);
    }
  });
}

runWorkerQA().then(
  (result) => { window.__QA_RESULT__ = result; document.getElementById("log").textContent = JSON.stringify(result, null, 2); },
  (err) => { window.__QA_RESULT__ = { ok: false, error: String(err?.stack || err) }; document.getElementById("log").textContent = String(err?.stack || err); }
);
</script></body></html>`;

function resolveLocalFile(urlPath) {
  if (urlPath === "/worker.js") return path.join(ROOT, "web/public/worker.js");
  if (urlPath.startsWith("/js/")) return path.join(ROOT, "js", path.basename(urlPath));
  if (urlPath.startsWith("/vendor/ort/")) return path.join(ROOT, "node_modules/onnxruntime-web/dist", path.basename(urlPath));
  if (urlPath.startsWith("/assets/")) return path.join(modelDir, path.basename(urlPath));
  if (urlPath.startsWith("/qa_audio/")) {
    const name = path.basename(urlPath);
    return wavDir && !fs.existsSync(path.join(qaDir, name)) ? path.join(wavDir, name) : path.join(qaDir, name);
  }
  return null;
}

function manifestJson() {
  const manifest = JSON.parse(fs.readFileSync(path.join(qaDir, "manifest.json"), "utf8"));
  if (wavDir) for (const file of fs.readdirSync(wavDir).filter((f) => f.endsWith(".wav")).sort()) manifest.clips.push({ name: path.parse(file).name, file });
  manifest.clips = manifest.clips.filter((c) => !c.invalid_sr).filter((_, i) => i % shards === shard);
  return JSON.stringify(manifest);
}

const MIB = 1048576;
const mib = (bytes) => Number((bytes / MIB).toFixed(1));
const run = (cmd, argv) => new Promise((resolve) => execFile(cmd, argv, (err, out) => resolve(err ? null : out)));

/**
 * Samples the resident size of every renderer process every 25 ms, and the heaps at each step of the page.
 * Chrome keeps spare renderers, so the one that runs the page is the one that grows; the others stay flat.
 */
class MemoryMeter {
  constructor(cdp, pids, sessions) {
    Object.assign(this, { cdp, pids, sessions, steps: [], stopped: false });
    this.peak = Object.fromEntries(pids.map((p) => [p, 0]));
    this.loop = this.sample();
  }
  async rss() {
    const out = (await run("/bin/ps", ["-o", "pid=,rss=", "-p", this.pids.join(",")])) ?? "";
    return Object.fromEntries(out.trim().split("\n").map((l) => l.trim().split(/\s+/)).map(([p, kb]) => [p, 1024 * Number(kb)]));
  }
  async sample() {
    while (!this.stopped) {
      for (const [p, v] of Object.entries(await this.rss())) this.peak[p] = Math.max(this.peak[p] ?? 0, v);
      await new Promise((r) => setTimeout(r, 25));
    }
  }
  async footprint(pid) {
    const out = await run("/usr/bin/footprint", ["-p", String(pid)]);
    const bytes = (key) => { const m = out?.match(new RegExp(`${key}:\\s*([\\d.]+) (KB|MB|GB)`)); return m ? Number(m[1]) * { KB: 1024, MB: MIB, GB: 1024 * MIB }[m[2]] : null; };
    return { now: bytes("phys_footprint"), peak: bytes("phys_footprint_peak") };
  }
  async step(name) {
    const before = await this.rss(); // what the product holds, before the forced collection below
    const heaps = [];
    for (const [kind, id] of this.sessions()) {
      await this.cdp.send("HeapProfiler.collectGarbage", {}, id).catch(() => null);
      const h = await this.cdp.send("Runtime.getHeapUsage", {}, id);
      const w = kind === "worker" ? (await this.cdp.send("Runtime.evaluate", { expression: "globalThis.__wasmMemories?.() ?? []", returnByValue: true }, id)).result.value : [];
      heaps.push({ kind, js_heap_mib: mib(h.usedSize), array_buffers_mib: h.backingStorageSize === undefined ? null : mib(h.backingStorageSize), wasm: w.map((x) => ({ from: x.from, mib: mib(x.bytes) })) });
    }
    const footprints = Object.fromEntries(await Promise.all(this.pids.map(async (p) => [p, await this.footprint(p)])));
    this.steps.push({ name, rss: before, peak: { ...this.peak }, footprints, heaps });
  }
  async report() {
    this.stopped = true;
    await this.loop;
    const base = this.steps[0], last = this.steps[this.steps.length - 1];
    const pid = [...this.pids].sort((a, b) => (this.peak[b] - base.rss[b]) - (this.peak[a] - base.rss[a]))[0];
    const wasm = last.heaps.flatMap((h) => h.wasm);
    const worker = last.heaps.find((h) => h.kind === "worker");
    const fp = (s) => s.footprints[pid];
    const delta = (x, y) => (x == null || y == null ? null : mib(x - y));
    return {
      method: "renderer process sampled every 25 ms (ps) + macOS physical footprint; baseline = empty page before the worker starts",
      baseline_rss_mib: mib(base.rss[pid]), incremental_peak_rss_mib: delta(this.peak[pid], base.rss[pid]),
      incremental_peak_footprint_mib: delta(fp(last).peak, fp(base).now),
      incremental_footprint_after_load_mib: delta(fp(this.steps[1]).now, fp(base).now),
      wasm_memory_mib: Object.fromEntries(wasm.map((w) => [w.from, w.mib])),
      allocated_by_the_product_mib: Number((worker.js_heap_mib + worker.array_buffers_mib + wasm.reduce((a, w) => a + w.mib, 0)).toFixed(1)),
      steps: this.steps.map((s) => ({ step: s.name, rss_mib: mib(s.rss[pid]), rss_peak_so_far_mib: mib(s.peak[pid]),
        footprint_mib: fp(s).now && mib(fp(s).now), footprint_peak_so_far_mib: fp(s).peak && mib(fp(s).peak), heaps: s.heaps })),
    };
  }
}

function startServer() {
  const serverHits = [];
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const u = new URL(req.url, "http://127.0.0.1");
      serverHits.push(u.pathname);
      if (u.pathname === "/qa.html") {
        res.writeHead(200, { "Content-Type": MIME[".html"], "Cache-Control": "no-store" });
        res.end(QA_HTML);
        return;
      }
      if (u.pathname === "/tittle/tittle.js") {
        // Stub optional English punctuation module so worker.js module import resolves offline with zero network calls
        res.writeHead(200, { "Content-Type": MIME[".js"] });
        res.end("export class Punctuator {} export class LiveWriter {} export function readPieces() { return []; }\n");
        return;
      }
      const inline = {
        "/probe.js": PROBE_JS,
        "/probe_worker.js": 'import "./probe.js";\nimport "./worker.js";\n',
        "/qa_audio/manifest.json": manifestJson(),
      }[u.pathname];
      if (inline) {
        res.writeHead(200, { "Content-Type": MIME[path.extname(u.pathname)] });
        res.end(inline);
        return;
      }
      const file = resolveLocalFile(u.pathname);
      if (!file || !fs.existsSync(file)) {
        res.writeHead(404);
        res.end("not found: " + u.pathname);
        return;
      }
      const ext = path.extname(file);
      const stat = fs.statSync(file);
      res.writeHead(200, {
        "Content-Type": MIME[ext] || "application/octet-stream",
        "Content-Length": stat.size,
        "Cache-Control": "no-store",
      });
      fs.createReadStream(file).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => resolve({ server, port: server.address().port, serverHits }));
  });
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
    this.listeners = new Map();
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener("open", resolve);
      this.ws.addEventListener("error", reject);
    });
    this.ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message));
        else resolve(msg.result);
      } else if (msg.method) {
        const list = this.listeners.get(msg.method) || [];
        for (const fn of list) fn(msg.params, msg.sessionId);
      }
    });
  }
  on(method, fn) {
    if (!this.listeners.has(method)) this.listeners.set(method, []);
    this.listeners.get(method).push(fn);
  }
  send(method, params = {}, sessionId = undefined) {
    const id = ++this.id;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify(payload));
    });
  }
  close() {
    this.ws.close();
  }
}

async function main() {
  const { server, port, serverHits } = await startServer();
  const origin = `http://127.0.0.1:${port}`;
  const tmpProfile = fs.mkdtempSync(path.join(os.tmpdir(), "tiny-eco-chrome-"));
  let chrome = null;
  let cdp = null;

  try {
    chrome = spawn(
      chromeBin,
      [
        "--headless=new",
        "--remote-debugging-port=0",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-sync",
        "--disable-breakpad",
        "--disable-crash-reporter",
        "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
        `--user-data-dir=${tmpProfile}`,
        "about:blank",
      ],
      { stdio: ["ignore", "ignore", "pipe"] },
    );

    let wsEndpoint = null;
    let stderrBuf = "";
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("Timed out waiting for Chrome DevTools WS URL:\n" + stderrBuf)), 15000);
      chrome.stderr.on("data", (chunk) => {
        stderrBuf += chunk.toString("utf8");
        const m = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
        if (m) {
          clearTimeout(timer);
          wsEndpoint = m[1];
          resolve();
        }
      });
      chrome.on("exit", (code) => {
        clearTimeout(timer);
        reject(new Error(`Chrome exited early (${code}):\n${stderrBuf}`));
      });
    });

    cdp = new CDPClient(wsEndpoint);
    await cdp.ready;

    const requestedUrls = [];
    const externalRequests = [];
    const consoleErrors = [];

    const ver = await cdp.send("Browser.getVersion");
    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
    // Pause new worker targets until Network+Runtime monitoring is attached so zero early requests escape observation.
    await cdp.send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, sessionId);
    await cdp.send("Network.enable", {}, sessionId);
    await cdp.send("Runtime.enable", {}, sessionId);
    await cdp.send("Page.enable", {}, sessionId);

    const workers = [];
    cdp.on("Target.attachedToTarget", async ({ sessionId: childSid, targetInfo }) => {
      if (targetInfo?.type === "worker") workers.push(childSid);
      try {
        await cdp.send("Network.enable", {}, childSid);
        await cdp.send("Runtime.enable", {}, childSid);
        await cdp.send("Runtime.runIfWaitingForDebugger", {}, childSid);
      } catch {}
    });
    cdp.on("Network.requestWillBeSent", ({ request }) => {
      const url = request.url;
      requestedUrls.push(url);
      if (!url.startsWith(origin) && !url.startsWith("data:") && !url.startsWith("blob:") && url !== "about:blank") {
        externalRequests.push(url);
      }
    });
    cdp.on("Runtime.exceptionThrown", ({ exceptionDetails }) => {
      consoleErrors.push(exceptionDetails.text || JSON.stringify(exceptionDetails));
    });

    await cdp.send("Page.navigate", { url: `${origin}/qa.html?${[measureMemory && "memory", streamAll && "stream"].filter(Boolean).join("&")}` }, sessionId);

    let result = null, meter = null;
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (measureMemory) {
        const step = await cdp.send("Runtime.evaluate", { expression: "window.__STEP__?.name ?? null", returnByValue: true }, sessionId).catch(() => null);
        if (step?.result?.value) {
          if (!meter) {
            await new Promise((r) => setTimeout(r, 500));
            const { processInfo } = await cdp.send("SystemInfo.getProcessInfo");
            const pids = processInfo.filter((p) => p.type === "renderer").map((p) => p.id);
            meter = new MemoryMeter(cdp, pids, () => [["page", sessionId], ...workers.map((w) => ["worker", w])]);
          }
          await meter.step(step.result.value);
          await cdp.send("Runtime.evaluate", { expression: "{ const s = window.__STEP__; window.__STEP__ = null; s.done(); }" }, sessionId);
        }
      }
      const evalRes = await cdp.send(
        "Runtime.evaluate",
        { expression: "window.__QA_RESULT__ ? JSON.stringify(window.__QA_RESULT__) : null", returnByValue: true },
        sessionId,
      );
      if (evalRes.result?.value) {
        result = JSON.parse(evalRes.result.value);
        break;
      }
      await new Promise((r) => setTimeout(r, measureMemory ? 50 : 250));
    }
    if (!result) throw new Error("Timed out waiting for browser QA result");

    const summary = {
      ...result,
      browser: ver,
      modelDir: path.relative(ROOT, modelDir),
      localRequestsCount: requestedUrls.length,
      serverHitsCount: serverHits.length,
      servedFiles: [...new Set(serverHits)].filter((u) => !u.startsWith("/qa")).sort(),
      hostResolverBlockedExternal: true,
      ...(meter ? { processMemory: await meter.report() } : {}),
      externalRequests,
      consoleErrors,
      ok:
        Boolean(result.ok) &&
        externalRequests.length === 0 &&
        consoleErrors.length === 0 &&
        requestedUrls.length >= serverHits.length,
    };

    // Strict assertions
    const silenceItem = summary.fileResults?.find((r) => r.is_silence);
    if (silenceItem && silenceItem.text.trim() !== "") {
      summary.ok = false;
      summary.assertionError = `Expected empty decode on silence, got ${JSON.stringify(silenceItem.text)}`;
    }
    const speechFiles = summary.fileResults?.filter((r) => !r.is_silence) ?? [];
    if (!speechFiles.length || speechFiles.some((r) => !r.text.trim())) {
      summary.ok = false;
      summary.assertionError = "Expected non-empty French decode on speech clips";
    }
    if (!summary.liveResults || summary.liveResults.length < 2 || summary.liveResults.some((r) => !r.text.trim())) {
      summary.ok = false;
      summary.assertionError = "Expected two non-empty independent live caption sessions";
    }

    if (outJson) {
      const outPath = path.resolve(ROOT, outJson);
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      fs.writeFileSync(outPath, JSON.stringify(summary, null, 2) + "\n", "utf8");
    }
    console.log(JSON.stringify(summary, null, 2));
    if (!summary.ok) process.exitCode = 1;
  } finally {
    cdp?.close();
    if (chrome && chrome.exitCode === null) {
      const exited = new Promise((r) => chrome.once("exit", r));
      chrome.kill("SIGTERM");
      await Promise.race([exited, new Promise((r) => setTimeout(r, 3000))]);
      if (chrome.exitCode === null && chrome.signalCode === null) chrome.kill("SIGKILL");
    }
    // A Chrome helper process may outlive Chrome and hold this pipe, which would keep Node running.
    chrome?.stderr.destroy();
    server.close();
    server.closeAllConnections();
    try { fs.rmSync(tmpProfile, { recursive: true, force: true }); } catch {}
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
