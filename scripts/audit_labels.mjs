#!/usr/bin/env node
// Does the transcript of a training clip match its audio? A trained encoder reads the clip (greedy, no language help) and its
// reading is aligned with the label. A 10-million-weight model does not learn hundreds of hours by heart, so a label it
// cannot find in the audio at all is suspect; words missing in a row at one end point to a clip cut in the wrong place.
//   node scripts/audit_labels.mjs --model BUNDLE --feats DIR [--feats DIR] --sample 20 --out report.json [--suspects list.jsonl]
// Train shards only: dev is skipped and a folder named sealed or test is refused.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { greedyIds, piecesToText } from "../js/eco.js";
import { N_MELS, MEL_U8_OFFSET, MEL_U8_SCALE, f16ToF32, splitWords } from "./audit_common.mjs";

const { values: a } = parseArgs({ options: {
  model: { type: "string" }, feats: { type: "string", multiple: true }, sample: { type: "string", default: "20" }, out: { type: "string" }, suspects: { type: "string" },
  workers: { type: "string", default: String(Math.max(1, Math.min(10, os.cpus().length - 4))) }, shard: { type: "string" },
} });
for (const d of a.feats) if (/sealed|test/.test(path.basename(path.resolve(d)))) throw new Error(`${d}: evaluation data, not opened`);

const files = a.feats.flatMap((d) => fs.readdirSync(d).filter((f) => f.endsWith(".index.json") && !/-(dev|test)\.index\.json$/.test(f)).sort().map((f) => path.join(d, f.slice(0, -".index.json".length))));
const corpus = (f) => path.basename(f).replace(/_s\d+$/, "");

/** Letter error rate, and the words of the label (or of the reading) left alone at each end of the word alignment. */
function align(ref, hyp) {
  const n = ref.length, m = hyp.length, D = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = 0; i <= n; i++) for (let j = 0; j <= m; j++) D[i][j] = !i ? j : !j ? i : Math.min(D[i - 1][j - 1] + (ref[i - 1] !== hyp[j - 1]), D[i - 1][j] + 1, D[i][j - 1] + 1);
  const ops = [];
  for (let i = n, j = m; i || j;) {
    if (i && j && D[i][j] === D[i - 1][j - 1] + (ref[i - 1] !== hyp[j - 1])) { ops.push(ref[i - 1] === hyp[j - 1] ? "=" : "s"); i--; j--; }
    else if (i && D[i][j] === D[i - 1][j] + 1) { ops.push("d"); i--; } else { ops.push("i"); j--; }
  }
  return { errors: D[n][m], ops: ops.reverse().join("") };
}

async function part(k, n) {
  const ort = await import("onnxruntime-web");
  ort.env.wasm.numThreads = 1;
  const card = JSON.parse(fs.readFileSync(path.join(a.model, "model.json"), "utf8"));
  const session = await ort.InferenceSession.create(fs.readFileSync(path.join(a.model, card.files.int8)), { executionProviders: ["wasm"] });
  const rows = [];
  let seen = 0;
  for (const f of files) {
    const index = JSON.parse(fs.readFileSync(`${f}.index.json`, "utf8")), isU8 = fs.existsSync(`${f}.mel.u8`), width = isU8 ? 1 : 2;
    const fd = fs.openSync(isU8 ? `${f}.mel.u8` : `${f}.mel.f16`, "r");
    for (const c of index) {
      const turn = seen++ / Number(a.sample);
      if (!Number.isInteger(turn) || turn % n !== k) continue;
      const b = Buffer.alloc(c.n * N_MELS * width);
      fs.readSync(fd, b, 0, b.length, c.off * N_MELS * width);
      const mel = Float32Array.from({ length: c.n * N_MELS }, (_, i) => (isU8 ? b[i] / MEL_U8_SCALE - MEL_U8_OFFSET : f16ToF32(b.readUInt16LE(2 * i))));
      const { logits } = await session.run({ mel: new ort.Tensor("float32", mel, [1, c.n, N_MELS]) }), [, steps, vocab] = logits.dims;
      const text = piecesToText(greedyIds(logits.data, steps, vocab, card.blank), card), ref = c.text.replace(/' /g, "'"), hyp = text.replace(/' /g, "'");
      const letters = align([...ref.replace(/ /g, "")], [...hyp.replace(/ /g, "")]).errors / Math.max(1, ref.replace(/ /g, "").length), { ops } = align(splitWords(ref), splitWords(hyp));
      const run = (re) => (ops.match(re)?.[0].length ?? 0);
      rows.push({ shard: path.basename(f), corpus: corpus(f), id: String(c.id), s: c.n / 100, words: splitWords(ref).length, cer: letters, label_only: [run(/^d+/), run(/d+$/)], audio_only: [run(/^i+/), run(/i+$/)], label: ref, heard: hyp });
    }
    fs.closeSync(fd);
  }
  fs.writeFileSync(`${a.out}.${k}`, JSON.stringify(rows));
}

async function main() {
  const n = Number(a.workers);
  await Promise.all(Array.from({ length: n }, (_, k) => new Promise((res, rej) => spawn(process.execPath, [fileURLToPath(import.meta.url), ...process.argv.slice(2), "--shard", `${k}/${n}`], { stdio: "inherit" }).once("exit", (c) => (c ? rej(new Error(`part ${k} failed`)) : res())))));
  const rows = Array.from({ length: n }, (_, k) => { const f = `${a.out}.${k}`, r = JSON.parse(fs.readFileSync(f, "utf8")); fs.unlinkSync(f); return r; }).flat();
  const why = (r) => [r.cer > 0.6 && "unrelated", r.label_only[0] + r.label_only[1] >= 3 && "label_longer_than_audio", r.audio_only[0] + r.audio_only[1] >= 3 && "audio_longer_than_label"].filter(Boolean);
  const study = (x) => {
    const cer = x.map((r) => r.cer).sort((p, q) => p - q), at = (p) => Number(cer[Math.min(cer.length - 1, Math.floor(p * cer.length))].toFixed(4)), pct = (f) => Number(((100 * x.filter(f).length) / x.length).toFixed(3));
    return { clips: x.length, hours: Number((x.reduce((t, r) => t + r.s, 0) / 3600).toFixed(2)), cer: { p50: at(0.5), p90: at(0.9), p99: at(0.99) }, unrelated_pct: pct((r) => r.cer > 0.6), over_35_pct: pct((r) => r.cer > 0.35),
      label_longer_than_audio_pct: pct((r) => r.label_only[0] + r.label_only[1] >= 3), audio_longer_than_label_pct: pct((r) => r.audio_only[0] + r.audio_only[1] >= 3), suspect_pct: pct((r) => why(r).length > 0) };
  };
  const report = { schema: "tiny-eco-fr-label-audit-v1", encoder: JSON.parse(fs.readFileSync(path.join(a.model, "model.json"), "utf8")).sha256.int8, one_clip_in: Number(a.sample), all: study(rows),
    corpora: Object.fromEntries([...new Set(rows.map((r) => r.corpus))].sort().map((c) => [c, study(rows.filter((r) => r.corpus === c))])) };
  fs.writeFileSync(a.out, JSON.stringify(report, null, 1) + "\n");
  if (a.suspects) fs.writeFileSync(a.suspects, rows.filter((r) => why(r).length).sort((p, q) => q.cer - p.cer).map((r) => JSON.stringify({ why: why(r), ...r })).join("\n") + "\n");
  console.log(JSON.stringify(report, null, 1));
}
if (a.shard) await part(...a.shard.split("/").map(Number)); else await main();
