// The SIMD lanes accumulate different outputs. Each lane keeps the JavaScript
// reader's input order and binary64 sums (no FMA contraction). The hidden activations are binary32.
// Supports V=256 and V=384 via dedicated compiled modules whose dimensions are verified
// BEFORE the first weight copy.

export function wasmFilenameForVocab(vocab) {
  if (vocab === 256) return "head_projection_256.wasm";
  if (vocab === 384) return "head_projection_384.wasm";
  return null;
}

function makeStats(mode, { abi = null, D = null, J = null, V = null, K = null, reason = null } = {}) {
  return {
    mode,
    abi,
    D,
    J,
    V,
    K,
    fallbackReason: reason,
    projectSimdCalls: 0,
    projectScalarCalls: 0,
    probSimdCalls: 0,
    probFallbackCalls: 0,
    fallbackReasons: {
      shortlist_overflow: 0,
      blank_not_first: 0,
      residual_gate: 0,
      invalid_id: 0,
      empty_list: 0,
      simd_disabled: 0,
    },
  };
}

// Wrap a reader with observable scalar-JS telemetry when WASM SIMD is absent or disabled.
export function attachScalarFallbackStats(reader, reason = "simd_unavailable") {
  if (reader.projectionStats?.mode === "scalar-js") {
    reader.projectionStats.fallbackReason = reason;
    return reader.projectionStats;
  }
  const stats = makeStats("scalar-js", { D: reader.D, J: reader.J, V: reader.V, K: null, reason });
  const scalarProject = reader.project;
  const scalarProbabilities = reader.probabilities;
  if (typeof scalarProject === "function") {
    reader.project = function (frame) {
      if (frame >= this.filled) stats.projectScalarCalls += 1;
      return scalarProject.call(this, frame);
    };
  }
  if (typeof scalarProbabilities === "function") {
    reader.probabilities = function (frame, ids, context, flag) {
      stats.probFallbackCalls += 1;
      stats.fallbackReasons.simd_disabled += 1;
      return scalarProbabilities.call(this, frame, ids, context, flag);
    };
  }
  reader.projectionStats = stats;
  return stats;
}

export function inspectModuleDimensions(kernel) {
  const abi = typeof kernel.abi_version === "function" ? kernel.abi_version() : 1;
  const D = typeof kernel.row_size === "function" ? kernel.row_size() : 160;
  const J = typeof kernel.hidden_size === "function" ? kernel.hidden_size() : 192;
  const V = typeof kernel.vocab_size === "function" ? kernel.vocab_size() : 256;
  const K = typeof kernel.shortlist_cap === "function" ? kernel.shortlist_cap() : 16;
  return { abi, D, J, V, K };
}

export function exactProjection(reader, module, { strict = false } = {}) {
  const { J, D, V } = reader;
  if (typeof reader.probabilities !== "function") {
    if (strict) throw new Error("Reader does not expose probabilities()");
    attachScalarFallbackStats(reader, "unsupported_reader");
    return false;
  }

  const kernel = new WebAssembly.Instance(module).exports;
  // Verify exported ABI and dimensions BEFORE the first weight copy into WASM memory.
  const dims = inspectModuleDimensions(kernel);
  if (dims.D !== D || dims.J !== J || dims.V !== V) {
    const reason = dims.V !== V ? "vocab_mismatch" : "dim_mismatch";
    attachScalarFallbackStats(reader, reason);
    reader.projectionStats.moduleDims = dims;
    if (strict) {
      throw new Error(
        `WASM head_projection dimension mismatch (${reason}): reader=(D=${D},J=${J},V=${V}) vs module=(D=${dims.D},J=${dims.J},V=${dims.V})`
      );
    }
    return false;
  }

  const K = dims.K;
  const memory = kernel.memory.buffer;
  const encoder = new Float64Array(memory, kernel.enc_ptr(), D * J);
  for (let c = 0; c < D; c++) {
    for (let j = 0; j < J; j++) encoder[c * J + j] = reader.we[j * D + c];
  }
  new Float64Array(memory, kernel.bias_ptr(), J).set(reader.be);
  new Float64Array(memory, kernel.out_ptr(), V * J).set(reader.wo);

  const row = new Float32Array(memory, kernel.acoustic_ptr(), D);
  const projected = new Float64Array(memory, kernel.projected_ptr(), J);
  const shortlisted = new Uint32Array(memory, kernel.ids_ptr(), K);
  const hidden = new Float32Array(memory, kernel.hidden_ptr(), J);
  const scores = new Float64Array(memory, kernel.logits_ptr(), K);
  const scalarProbabilities = reader.probabilities;
  let previousIds = null;

  const stats = makeStats("wasm-simd", { abi: dims.abi, D, J, V, K, reason: null });
  reader.projectionStats = stats;

  reader.project = function (frame) {
    if (frame < this.filled) return;
    stats.projectSimdCalls += 1;
    row.set(this.rows.subarray(frame * D, (frame + 1) * D));
    kernel.acoustic_projection();
    this.e.set(projected, frame * J);
    this.filled = frame + 1;
  };

  reader.probabilities = function (frame, ids, context, flag) {
    // Validate shortlist bounds and guards; NEVER truncate to fake SIMD coverage.
    if (!ids || ids.length === 0) {
      stats.probFallbackCalls += 1;
      stats.fallbackReasons.empty_list += 1;
      return scalarProbabilities.call(this, frame, ids, context, flag);
    }
    if (ids.length > shortlisted.length) {
      stats.probFallbackCalls += 1;
      stats.fallbackReasons.shortlist_overflow += 1;
      return scalarProbabilities.call(this, frame, ids, context, flag);
    }
    if (ids[0] !== 0) {
      stats.probFallbackCalls += 1;
      stats.fallbackReasons.blank_not_first += 1;
      return scalarProbabilities.call(this, frame, ids, context, flag);
    }
    if (this.residualGate) {
      stats.probFallbackCalls += 1;
      stats.fallbackReasons.residual_gate += 1;
      return scalarProbabilities.call(this, frame, ids, context, flag);
    }
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      if (!Number.isInteger(id) || id < 0 || id >= V) {
        stats.probFallbackCalls += 1;
        stats.fallbackReasons.invalid_id += 1;
        throw new RangeError(`Shortlist token id ${id} out of range [0, ${V})`);
      }
    }

    // LivePrefixReader constructs one immutable shortlist per frame. All its
    // surviving hypotheses can reuse the same transposed output weights.
    if (ids !== previousIds) {
      shortlisted.set(ids);
      kernel.gather(ids.length);
      previousIds = ids;
    }
    const at = frame * J;
    for (let j = 0; j < J; j++) {
      hidden[j] = Math.tanh(this.e[at + j] + context[j] + this.fl[flag * J + j]);
    }
    for (let i = 0; i < ids.length; i++) scores[i] = this.logits[frame * V + ids[i]] + this.bo[ids[i]];
    kernel.piece_projection(ids.length);
    stats.probSimdCalls += 1;
    scores[0] -= this.penalty;
    let peak = -Infinity;
    for (let i = 0; i < ids.length; i++) peak = Math.max(peak, scores[i]);
    let sum = 0;
    for (let i = 0; i < ids.length; i++) {
      scores[i] = Math.exp(scores[i] - peak);
      sum += scores[i];
    }
    for (let i = 0; i < ids.length; i++) scores[i] /= sum;
    return scores;
  };
  return true;
}

export async function enableFileProjection(reader, { moduleFile = null, simd = true } = {}) {
  if (!simd) {
    attachScalarFallbackStats(reader, "simd_disabled");
    return false;
  }
  const file = moduleFile ?? wasmFilenameForVocab(reader.V);
  if (!file) {
    attachScalarFallbackStats(reader, "unsupported_vocab");
    return false;
  }
  try {
    const response = await fetch(new URL(`./${file}`, import.meta.url));
    if (!response.ok) {
      attachScalarFallbackStats(reader, "module_missing");
      return false;
    }
    return exactProjection(reader, await WebAssembly.compile(await response.arrayBuffer()));
  } catch (err) {
    const reason = err instanceof WebAssembly.CompileError ? "simd_unavailable" : "load_error";
    attachScalarFallbackStats(reader, reason);
    return false;
  }
}
