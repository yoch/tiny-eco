// WASM SIMD128 full prefix-beam + WordList trie + WordContext (ECOCTX01) + Head decoder wrapper.
// Keeps LivePrefixReader JS readContext intact as exact parity reference and fallback.
import { CONTEXT_ID_ABSENT } from "./listhead.mjs";

const SHORTLIST_DEFAULT = 12;

// Populate integer context IDs for every terminal trie node when context_ids.u16le annex wasn't loaded.
function buildTrieContextIds(wl, wordContext, classMapper = null) {
  const n = wl.size;
  const listed = new Uint8Array(n);
  const ctxIds = new Uint16Array(n);
  ctxIds.fill(CONTEXT_ID_ABSENT);

  if (wl.hasContextIds && wl.contextId) {
    for (let i = 0; i < n; i++) {
      if (!Number.isNaN(wl.word[i])) {
        listed[i] = 1;
        ctxIds[i] = wl.contextId[i];
      }
    }
    return { listed, ctxIds };
  }

  // Fallback DFS over trie once at load time (zero decode-time string lookups).
  const chars = [];
  const stackNode = [0];
  const stackChild = [wl.first[0]];
  while (stackNode.length > 0) {
    const depth = stackNode.length - 1;
    const child = stackChild[depth];
    if (child === -1) {
      stackNode.pop();
      stackChild.pop();
      if (chars.length > 0) chars.pop();
      continue;
    }
    stackChild[depth] = wl.next[child];
    chars.push(wl.code[child]);
    if (!Number.isNaN(wl.word[child])) {
      listed[child] = 1;
      const w = String.fromCharCode(...chars);
      let id = wordContext.id(w);
      if (id < 0 && classMapper) {
        const cls = classMapper(w);
        if (cls) {
          const cid = wordContext.id(cls);
          if (cid >= 0) id = cid;
        }
      }
      ctxIds[child] = id >= 0 ? id : CONTEXT_ID_ABSENT;
    }
    if (wl.first[child] !== -1) {
      stackNode.push(child);
      stackChild.push(wl.first[child]);
    } else {
      chars.pop();
    }
  }
  return { listed, ctxIds };
}

export class WasmBeamDecoder {
  constructor(module, reader, contextBuffer, { useHead = true, k4Head = null } = {}) {
    const inst = new WebAssembly.Instance(module);
    this.k = inst.exports;
    if (this.k.abi_version() !== 1) {
      throw new Error(`Unsupported beam_decoder WASM ABI version: ${this.k.abi_version()}`);
    }
    this.useHead = Boolean(useHead);
    this.k4Head = k4Head;
    this.reader = reader;
    this._alloc = (bytes) => {
      const ptr = this.k.wasm_alloc(bytes);
      if (!ptr) throw new Error(`WASM beam_decoder OOM allocating ${bytes} bytes`);
      return ptr;
    };
    this._mem = () => this.k.memory.buffer;

    // 1. Copy head weights (already calibrated *0.5 by CalibratedListReader, or FactorizedHead k=4)
    const V = k4Head ? k4Head.V : reader.V;
    if (k4Head) {
      const { D, J, V, penalty, we, be, wo, bo, fl, decBias, tables } = k4Head;
      const weTPtr = this._alloc(D * J * 4);
      const bePtr = this._alloc(J * 4);
      const woPtr = this._alloc(V * J * 4);
      const boPtr = this._alloc(V * 4);
      const flPtr = this._alloc(2 * J * 4);
      const dbPtr = this._alloc(J * 4);
      const tPtrs = [0, 1, 2, 3].map(() => this._alloc(V * J * 4));
      const mem = this._mem();
      const weT = new Float32Array(mem, weTPtr, D * J);
      for (let c = 0; c < D; c++) {
        for (let j = 0; j < J; j++) weT[c * J + j] = we[j * D + c];
      }
      new Float32Array(mem, bePtr, J).set(be);
      new Float32Array(mem, woPtr, V * J).set(wo);
      new Float32Array(mem, boPtr, V).set(bo);
      new Float32Array(mem, flPtr, 2 * J).set(fl);
      new Float32Array(mem, dbPtr, J).set(decBias);
      for (let i = 0; i < 4; i++) new Float32Array(mem, tPtrs[i], V * J).set(tables[i]);
      const rcHead = this.k.init_head_k4(
        D, J, V, penalty,
        weTPtr, bePtr, woPtr, boPtr, flPtr, dbPtr, tPtrs[0], tPtrs[1], tPtrs[2], tPtrs[3]
      );
      if (rcHead !== 0) throw new Error(`beam_decoder init_head_k4 failed: ${rcHead}`);
    } else {
      const { D, J, V, P, k: K, groups, penalty } = reader;
      const weTPtr = this._alloc(D * J * 4);
      const bePtr = this._alloc(J * 4);
      const woPtr = this._alloc(V * J * 4);
      const boPtr = this._alloc(V * 4);
      const flPtr = this._alloc(2 * J * 4);
      const embPtr = this._alloc(V * P * 4);
      const wcPtr = this._alloc(reader.wc.length * 4);
      const bcPtr = this._alloc(P * 4);
      const wdPtr = this._alloc(J * P * 4);
      const bdPtr = this._alloc(J * 4);

      {
        const mem = this._mem();
        const weT = new Float32Array(mem, weTPtr, D * J);
        for (let c = 0; c < D; c++) {
          for (let j = 0; j < J; j++) weT[c * J + j] = reader.we[j * D + c];
        }
        new Float32Array(mem, bePtr, J).set(reader.be);
        new Float32Array(mem, woPtr, V * J).set(reader.wo);
        new Float32Array(mem, boPtr, V).set(reader.bo);
        new Float32Array(mem, flPtr, 2 * J).set(reader.fl);
        new Float32Array(mem, embPtr, V * P).set(reader.table);
        new Float32Array(mem, wcPtr, reader.wc.length).set(reader.wc);
        new Float32Array(mem, bcPtr, P).set(reader.bc);
        new Float32Array(mem, wdPtr, J * P).set(reader.wd);
        new Float32Array(mem, bdPtr, J).set(reader.bd);
      }

      const rcHead = this.k.init_head(
        D, J, V, P, K, groups, penalty,
        weTPtr, bePtr, woPtr, boPtr, flPtr, embPtr, wcPtr, bcPtr, wdPtr, bdPtr
      );
      if (rcHead !== 0) throw new Error(`beam_decoder init_head failed: ${rcHead}`);
    }

    // 2. Copy piece metadata
    let totalCodes = 0;
    for (let id = 0; id < V; id++) totalCodes += id > 1 ? reader.codes[id].length : 0;
    const pStartsPtr = this._alloc(V);
    const pLenPtr = this._alloc(V);
    const pOffPtr = this._alloc(V * 2);
    const pCodesPtr = this._alloc(Math.max(2, totalCodes * 2));
    {
      const mem = this._mem();
      const pStarts = new Uint8Array(mem, pStartsPtr, V);
      const pLen = new Uint8Array(mem, pLenPtr, V);
      const pOff = new Uint16Array(mem, pOffPtr, V);
      const pCodes = new Uint16Array(mem, pCodesPtr, Math.max(1, totalCodes));
      let pos = 0;
      for (let id = 0; id < V; id++) {
        pStarts[id] = reader.starts[id] ? 1 : 0;
        const c = id > 1 ? reader.codes[id] : null;
        pOff[id] = pos;
        pLen[id] = c ? c.length : 0;
        if (c) {
          pCodes.set(c, pos);
          pos += c.length;
        }
      }
    }
    this.k.init_pieces(pStartsPtr, pLenPtr, pOffPtr, pCodesPtr);

    // 3. Copy compact WordList trie (13 bytes/node, exact wl.size)
    const wl = reader.wl;
    const N = wl.size;
    const wc = reader.wordContext;
    const { listed, ctxIds } = buildTrieContextIds(wl, wc.table, wc.classMapper);
    const wlCodePtr = this._alloc(N * 2);
    const wlFirstPtr = this._alloc(N * 4);
    const wlNextPtr = this._alloc(N * 4);
    const wlListedPtr = this._alloc(N);
    const wlCtxIdPtr = this._alloc(N * 2);
    {
      const mem = this._mem();
      new Uint16Array(mem, wlCodePtr, N).set(wl.code.subarray(0, N));
      new Int32Array(mem, wlFirstPtr, N).set(wl.first.subarray(0, N));
      new Int32Array(mem, wlNextPtr, N).set(wl.next.subarray(0, N));
      new Uint8Array(mem, wlListedPtr, N).set(listed);
      new Uint16Array(mem, wlCtxIdPtr, N).set(ctxIds);
    }
    this.k.init_wordlist(N, wlCodePtr, wlFirstPtr, wlNextPtr, wlListedPtr, wlCtxIdPtr);

    // 4. Copy raw context.bin bytes zero-transform into WASM memory
    const ctxBytes = new Uint8Array(contextBuffer);
    const ctxPtr = this._alloc(ctxBytes.byteLength);
    new Uint8Array(this._mem(), ctxPtr, ctxBytes.byteLength).set(ctxBytes);
    const ctxWeight = (wc.unit * wc.table.scale) / Math.LN10;
    const ctxUnlisted = wc.unlisted / (ctxWeight * Math.LN10);
    const rcCtx = this.k.init_context(ctxPtr, ctxBytes.byteLength, ctxWeight, wc.wordCost, ctxUnlisted, wc.partial);
    if (rcCtx !== 0) throw new Error(`beam_decoder init_context failed: ${rcCtx}`);

    this.stats = {
      mode: "wasm-beam-f32x4",
      abi: this.k.abi_version(),
      wasmCalls: 0,
      fallbackCalls: 0,
      initHeapBytes: this.k.wasm_heap_bytes(),
    };
  }

  heapBytes() {
    return this.k.wasm_heap_bytes();
  }

  decodeContext(reader, logits, rows, steps, picks = null, history = null, nbestOptions = null) {
    const c = reader.wordContext;
    const width = nbestOptions?.beam ?? c.width;
    const prune = nbestOptions?.prune ?? c.prune;
    const shortlistLimit = nbestOptions?.shortlist ?? reader.shortlistSize ?? SHORTLIST_DEFAULT;
    const wantNBest = nbestOptions?.nbest ?? 0;

    if (this.k.ensure_io_capacity(steps, width, shortlistLimit) !== 0) {
      throw new Error(`WASM beam_decoder OOM sizing I/O for steps=${steps}`);
    }
    const { V, D, J } = reader;
    {
      const mem = this._mem();
      new Float32Array(mem, this.k.logits_ptr(), steps * V).set(logits.subarray(0, steps * V));
      if (this.useHead) {
        new Float32Array(mem, this.k.rows_ptr(), steps * D).set(rows.subarray(0, steps * D));
      }
    }
    this.k.set_penalty(reader.penalty);
    this._loadedLogits = logits;
    this._loadedSteps = steps;

    const last = history?.last ?? [0, 0];
    let initTw = c.table.bos, initTp = -1, initOpenLen = 0, initTrieNode = 0;
    if (history) {
      const committed = reader.committedWords(history.priorTail ?? []);
      initTw = committed.tw;
      initTp = committed.tp;
      initOpenLen = committed.open.length;
      initTrieNode = committed.node;
    }
    const closed = !history || reader.finishOpen ? 1 : 0;
    const wantPicks = picks ? 1 : 0;
    const rc = this.k.decode_context(
      steps, width, prune, shortlistLimit, wantPicks, closed, wantNBest, this.useHead ? 1 : 0,
      last[0], last[1], history?.prev ? 1 : 0,
      initTw, initTp, initOpenLen, initTrieNode
    );
    if (rc !== 0) {
      throw new Error(`WASM beam_decoder decode_context failed with code ${rc}`);
    }
    this.stats.wasmCalls += 1;
    if (reader.projectionStats) {
      reader.projectionStats.mode = "wasm-beam-f32x4";
      reader.projectionStats.projectSimdCalls += steps;
      reader.projectionStats.probSimdCalls += steps;
      reader.projectionStats.wasmBeamCalls = this.stats.wasmCalls;
      reader.projectionStats.wasmBeamHeapBytes = this.k.wasm_heap_bytes();
    }

    const mem = this._mem();
    // Populate reader.e so FilePrefixHead.applyWordList has exact projected frames without recomputing.
    if (this.useHead) {
      if (reader.e.length < steps * J) reader.e = new Float64Array(steps * J);
      const eF32 = new Float32Array(mem, this.k.e_ptr(), steps * J);
      reader.e.set(eF32);
      reader.filled = steps;
    } else {
      reader.filled = 0;
    }
    reader.logits = logits;
    reader.rows = rows;

    if (picks) {
      const pView = new Int32Array(mem, this.k.picks_ptr(), steps);
      picks.set(pView);
    }

    const outLen = this.k.out_toks_len();
    const tokBuf = new Int32Array(mem, this.k.out_toks_ptr(), outLen);
    const result = Array.from(tokBuf);

    if (wantNBest > 0) {
      const cnt = this.k.nbest_count();
      const offs = new Int32Array(mem, this.k.nbest_tok_off_ptr(), cnt);
      const lens = new Int32Array(mem, this.k.nbest_tok_len_ptr(), cnt);
      const scores = new Float64Array(mem, this.k.nbest_score_ptr(), cnt);
      const logAcs = new Float64Array(mem, this.k.nbest_log_ac_ptr(), cnt);
      const ctxRanks = new Float64Array(mem, this.k.nbest_ctx_rank_ptr(), cnt);
      const unitsArr = new Int32Array(mem, this.k.nbest_units_ptr(), cnt);
      const wordsArr = new Int32Array(mem, this.k.nbest_words_ptr(), cnt);
      const offArr = new Int32Array(mem, this.k.nbest_off_ptr(), cnt);
      const allToks = new Int32Array(mem, this.k.out_toks_ptr());
      const metric = nbestOptions.metric ?? "lexical";

      const seen = new Set();
      const candidates = [];
      for (let i = 0; i < cnt; i++) {
        const pieceIds = Array.from(allToks.subarray(offs[i], offs[i] + lens[i]));
        const rawText = reader.piecesToText(pieceIds);
        const lexText = reader._acousticToLexical ? reader._acousticToLexical(rawText) : rawText;
        const dedupKey = metric === "lexical" ? lexText : rawText;
        if (seen.has(dedupKey)) continue;
        seen.add(dedupKey);
        candidates.push({
          rank: candidates.length + 1,
          text: rawText,
          lexicalText: lexText,
          dedupKey,
          pieceIds,
          score: scores[i],
          components: {
            logAcousticMass: logAcs[i],
            contextRank: ctxRanks[i],
            units: unitsArr[i],
            wordCount: wordsArr[i],
            unlistedCount: offArr[i],
          },
          beamSize: width,
          pruning: { beamWidthPruned: 0, thresholdPruned: 0, maxCandidatesPerFrame: 0 },
        });
        if (candidates.length >= wantNBest) break;
      }
      reader.lastNBest = {
        requestedK: wantNBest,
        effectiveK: candidates.length,
        metric,
        beamSize: width,
        shortlistSize: shortlistLimit,
        pruning: { beamWidthPruned: 0, thresholdPruned: 0, maxCandidatesPerFrame: 0 },
        candidates,
      };
    } else {
      reader.lastNBest = null;
    }

    return result;
  }

  scoresAllVocab(frame, d, flag, zOut, penalty) {
    const mem = this._mem();
    const J = this.reader.J, V = this.reader.V;
    new Float32Array(mem, this.k.d_in_ptr(), J).set(d);
    this.k.set_penalty(penalty);
    this.k.score_all_vocab(frame, flag ? 1 : 0);
    zOut.set(new Float64Array(mem, this.k.all_z_ptr(), V));
  }
}

export function attachWasmBeam(reader, module, contextBuffer, { useHead = true, k4Head = null, acousticToLexical = null, dictationHead = null, sharedBeam = null } = {}) {
  if (!reader.wordContext) {
    throw new Error("attachWasmBeam requires reader.useContext(...) to be called first");
  }
  if (acousticToLexical) reader._acousticToLexical = acousticToLexical;
  const wasmBeam = sharedBeam ?? new WasmBeamDecoder(module, reader, contextBuffer, { useHead, k4Head });
  const jsReadContext = reader.readContext.bind(reader);
  reader.wasmBeam = wasmBeam;
  reader.readContext = function (logits, rows, steps, picks = null, history = null, nbestOptions = null) {
    if (this.piecePrior || this.fullScorer || this.spellingSearch || this.massCalibration || this.residualGate || this.searchLimit) {
      wasmBeam.stats.fallbackCalls += 1;
      return jsReadContext(logits, rows, steps, picks, history, nbestOptions);
    }
    return wasmBeam.decodeContext(this, logits, rows, steps, picks, history, nbestOptions);
  };
  if (dictationHead) {
    if (useHead) {
      const scalarScores = dictationHead.scores.bind(dictationHead);
      dictationHead.scores = function (t, d, flag) {
        if (wasmBeam._loadedLogits === this.logits && t < wasmBeam._loadedSteps) {
          wasmBeam.scoresAllVocab(t, d, flag, this.z, this.penalty);
          return;
        }
        return scalarScores(t, d, flag);
      };
    } else {
      dictationHead.scores = function (t, _d, _flag) {
        const base = t * this.V;
        for (let v = 0; v < this.V; v++) {
          this.z[v] = this.logits[base + v] - (v === 0 ? this.penalty : 0);
        }
      };
    }
  }
  return wasmBeam;
}
