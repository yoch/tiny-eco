import { CalibratedListReader } from "./dictation.mjs";
import { acousticToLexical } from "./text_fr.mjs";
import { resolveClassMapper } from "./c32_classes.mjs";

function validatePositiveIntOpt(val, name) {
  if (val !== null && val !== undefined && (!Number.isInteger(val) || val < 1)) {
    throw new RangeError(`${name} must be a positive integer, got ${val}`);
  }
}

const WIDTH = 3;
const SHORTLIST = 12;
const LONG = 6;  // letters; past this an unfinished word that begins no listed word costs more
const TAIL_PIECES = 24;  // how many committed pieces live captions keep for the words before a pass (HeadWords)
const MARK = String.fromCharCode(0x2581);

// Keep CTC alignments ending in blank and in a piece separate. The head uses
// different logits in those states, even when both have written the same text.
function state(prefix) {
  return { prefix, mass: [0, 0], best: [0, 0], trace: [null, null], total: 0, key: 0 };
}

function extend(prefix, id) {
  if (!prefix.children) prefix.children = new Map();
  let node = prefix.children.get(id);
  if (!node) {
    node = { id, parent: prefix, children: null, last: [prefix.last[1], id] };
    prefix.children.set(id, node);
  }
  return node;
}

function propagate(states, prefix, flag, probability, source, previousFlag) {
  let dest = states.get(prefix);
  if (!dest) {
    dest = state(prefix);
    states.set(prefix, dest);
  }
  dest.mass[flag] += source.mass[previousFlag] * probability;
  const best = source.best[previousFlag] * probability;
  if (best > dest.best[flag]) {
    dest.best[flag] = best;
    // Store the predecessor. Only hypotheses that survive pruning need a frame node.
    dest.trace[flag] = source.trace[previousFlag];
  }
}

export class LivePrefixReader extends CalibratedListReader {
  wordWeight(prefix) {
    return 1;
  }

  shortlist(logits, at, beam) {
    const limit = this.shortlistSize ?? SHORTLIST;
    const top = [];
    for (let id = 1; id < this.V; id++) {
      const score = logits[at + id] + this.bo[id];
      if (top.length === limit && score <= top[top.length - 1].score) continue;
      let i = top.length;
      while (i > 0 && top[i - 1].score < score) i--;
      top.splice(i, 0, { id, score });
      if (top.length > limit) top.pop();
    }
    const ids = new Set([0, ...top.map(item => item.id)]);
    for (const s of beam) ids.add(s.prefix.id);
    return Array.from(ids);
  }

  piecesToText(ids) {
    let joined = "";
    for (const id of ids) if (id > 1) joined += this.pieces[id];
    return joined.replaceAll(MARK, " ").split(" ").filter(Boolean).join(" ").normalize("NFC");
  }

  _collectNBest(scoredEntries, root, { k, metric = "lexical", beamSize, shortlistSize, pruning }) {
    const seen = new Set();
    const candidates = [];
    for (const entry of scoredEntries) {
      const pieceIds = [];
      for (let node = entry.state.prefix; node !== root; node = node.parent) pieceIds.push(node.id);
      pieceIds.reverse();
      const rawText = this.piecesToText(pieceIds);
      const dedupText = metric === "lexical" ? acousticToLexical(rawText) : rawText;
      if (seen.has(dedupText)) continue;
      seen.add(dedupText);
      candidates.push({
        rank: candidates.length + 1,
        text: rawText,
        lexicalText: acousticToLexical(rawText),
        dedupKey: dedupText,
        pieceIds,
        score: entry.score,
        components: entry.components,
        beamSize,
        pruning,
      });
      if (candidates.length >= k) break;
    }
    return {
      requestedK: k,
      effectiveK: candidates.length,
      metric,
      beamSize,
      shortlistSize,
      pruning,
      candidates,
    };
  }

  probabilities(frame, ids, context, flag) {
    const { J, h } = this;
    const at = frame * J;
    for (let j = 0; j < J; j++)
      h[j] = Math.tanh(this.e[at + j] + context[j] + this.fl[flag * J + j]);
    if (!this.prefixProbabilities || this.prefixProbabilities.length < ids.length) this.prefixProbabilities = new Float64Array(ids.length);
    const probs = this.prefixProbabilities;
    let peak = -Infinity;
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      let score = this.logits[frame * this.V + id] + this.bo[id];
      for (let j = 0; j < J; j++) score += this.wo[id * J + j] * h[j];
      if (this.residualGate) {
        const base = this.logits[frame * this.V + id];
        score = base + this.residualGate.gain(id, flag) * (score - base);
      }
      if (id === 0) score -= this.penalty;
      probs[i] = score;
      peak = Math.max(peak, score);
    }
    let sum = 0;
    for (let i = 0; i < ids.length; i++) {
      probs[i] = Math.exp(probs[i] - peak);
      sum += probs[i];
    }
    for (let i = 0; i < ids.length; i++) probs[i] /= sum;
    return probs;
  }

  // Reads with the model's word-context table (a WordContext from word_context.mjs), or without it (null).
  // settings: the "context" card of model.json.
  //   weight     how much of the table's score a finished word adds to its candidate, in nats per ln 10 of score
  //   word_cost  added for every finished word (nats)
  //   unlisted   added, times weight * ln 10, for a finished word the model's word list lacks
  //   partial    added while the word being written begins no listed word (nats; more past LONG letters)
  //   width      candidates kept after a frame; prune: a candidate this many nats under the best is dropped
  // The table is fixed data like the word list. Each candidate is scored with its own words as the words before.
  useContext(table, settings = {}) {
    if (!table) {
      this.wordContext = null;
      return;
    }
    const s = { weight: 0.2, word_cost: -0.5, unlisted: -5, partial: -5, width: 16, prune: 12, ...settings };
    this.letters ??= this.pieces.map((piece, id) => id > 1 ? (piece.startsWith(MARK) ? piece.slice(1) : piece).normalize("NFC") : "");
    const useAnnexIds = s.use_annex_ids !== undefined ? Boolean(s.use_annex_ids) : Boolean(this.wl?.hasContextIds);
    const classMapper = typeof s.classMapper === "function" ? s.classMapper : resolveClassMapper(s.class_table);
    this.wordContext = {
      table,
      unit: s.weight * Math.LN10 / table.scale,
      wordCost: s.word_cost,
      unlisted: s.weight * Math.LN10 * s.unlisted,
      partial: s.partial,
      width: s.width,
      prune: s.prune,
      ids: new Map(),
      useAnnexIds,
      classMapper,
      classTable: s.class_table ?? null,
      stats: { annexLookups: 0, directLookups: 0, classFallbacks: 0 },
    };
  }

  // The table's id of a finished word (or mapped C32 class id if configured and word is listed).
  tableId(word, listed = false) {
    const c = this.wordContext;
    const { ids, table } = c;
    const norm = word.normalize("NFC");
    let id = ids.get(norm);
    if (id === undefined) {
      if (ids.size >= 65536) ids.clear();
      c.stats.directLookups += 1;
      id = table.id(norm);
      if (id < 0 && listed && c.classMapper) {
        const clsSym = c.classMapper(norm);
        if (clsSym) {
          const cid = table.id(clsSym);
          if (cid >= 0) {
            id = cid;
            c.stats.classFallbacks += 1;
          }
        }
      }
      ids.set(norm, id);
    }
    return id;
  }

  // Where the committed words leave the table, and the letters of the committed word that may still go on.
  // tail: the last committed pieces, at most TAIL_PIECES of them.
  committedWords(tail) {
    const { table } = this.wordContext;
    let ids = tail.filter((id) => id > 1);
    let tw = table.bos, tp = -1;
    if (tail.length >= TAIL_PIECES) {  // older pieces were dropped: no sentence start, and the first word may be cut
      tw = -1;
      const first = ids.findIndex((id) => this.starts[id]);
      ids = first < 0 ? [] : ids.slice(first);
    }
    let open = "", node = 0;
    for (const id of ids) {
      if (this.starts[id] && open) {
        const listed = node >= 0 && !Number.isNaN(this.wl.word[node]);
        let cid;
        if (this.wordContext.useAnnexIds && listed) {
          this.wordContext.stats.annexLookups += 1;
          cid = this.wl.contextIdAt(node);
        } else {
          cid = this.tableId(open, listed);
        }
        table.score(tw, tp, cid);
        tw = table.w;
        tp = table.p;
        open = "";
        node = 0;
      }
      open += this.letters[id];
      node = this.wl.walk(node, this.codes[id]);
    }
    return { tw, tp, open, node };
  }

  // A candidate once the word it is writing is finished: the table's units, finished words, unlisted ones, table state.
  finishWord(prefix) {
    if (prefix.done) return prefix.done;
    if (!prefix.open) return prefix.done = prefix;
    const c = this.wordContext;
    const { table } = c;
    const listed = prefix.node >= 0 && !Number.isNaN(this.wl.word[prefix.node]);
    let cid;
    if (c.useAnnexIds && listed) {
      c.stats.annexLookups += 1;
      cid = this.wl.contextIdAt(prefix.node);
    } else {
      cid = this.tableId(prefix.open, listed);
    }
    const units = prefix.units + table.score(prefix.tw, prefix.tp, cid);
    return prefix.done = { units, count: prefix.count + 1, off: prefix.off + (listed ? 0 : 1), tw: table.w, tp: table.p };
  }

  // What the table adds to a candidate's rank: its finished words, and the cost of a word that cannot be listed.
  contextRank(prefix) {
    if (prefix.rank !== undefined) return prefix.rank;
    const c = this.wordContext, parent = prefix.parent;
    const begins = prefix.id > 1 && this.starts[prefix.id];
    const from = begins ? this.finishWord(parent) : parent;
    prefix.units = from.units;
    prefix.count = from.count;
    prefix.off = from.off;
    prefix.tw = from.tw;
    prefix.tp = from.tp;
    prefix.open = (begins ? "" : parent.open) + this.letters[prefix.id];
    prefix.node = begins ? 0 : parent.node;
    if (prefix.id > 1) prefix.node = this.wl.walk(prefix.node, this.codes[prefix.id]);
    let rank = c.unit * prefix.units + c.wordCost * prefix.count + c.unlisted * prefix.off;
    if (prefix.open && prefix.node < 0) rank += c.partial * Math.max(1, prefix.open.length / LONG);
    return prefix.rank = rank;
  }

  // The search of readHead with the word-context table: `width` candidates, ranked by the log of their share plus
  // contextRank. A file piece starts a sentence and ends with every candidate's last word finished. A live pass
  // (history given) starts from the committed words and leaves its last word open unless this.finishOpen is set.
  readContext(logits, rows, steps, picks, history, nbestOptions = null) {
    if (this.piecePrior || this.fullScorer || this.spellingSearch || this.massCalibration || this.residualGate || this.searchLimit)
      throw new Error("The word-context table reads with the plain search");
    if (nbestOptions) {
      validatePositiveIntOpt(nbestOptions.nbest, "nbest");
      validatePositiveIntOpt(nbestOptions.beam, "beam");
      validatePositiveIntOpt(nbestOptions.shortlist, "shortlist");
    }
    const c = this.wordContext;
    const width = nbestOptions?.beam ?? c.width;
    const prune = nbestOptions?.prune ?? c.prune;
    const prevShortlist = this.shortlistSize;
    if (nbestOptions?.shortlist != null) this.shortlistSize = nbestOptions.shortlist;
    const shortlistUsed = this.shortlistSize ?? SHORTLIST;
    const pruning = { beamWidthPruned: 0, thresholdPruned: 0, maxCandidatesPerFrame: 0 };
    this.logits = logits;
    this.rows = rows;
    this.filled = 0;
    if (this.e.length < steps * this.J) this.e = new Float64Array(steps * this.J);
    const last = history?.last ?? [0, 0];
    const root = { id: last[1], last, children: new Map(), units: 0, count: 0, off: 0, tw: c.table.bos, tp: -1, open: "", node: 0, rank: 0 };
    if (history) Object.assign(root, this.committedWords(history.priorTail ?? []));
    const initial = state(root);
    const firstFlag = history?.prev ? 1 : 0;
    initial.mass[firstFlag] = initial.best[firstFlag] = 1;
    let beam = [initial];
    try {
      for (let t = 0; t < steps; t++) {
        this.project(t);
        const shortIds = this.shortlist(logits, t * this.V, beam);
        const next = new Map();
        for (const s of beam) {
          const prefix = s.prefix;
          const context = this.context(prefix.last);
          for (let flag = 0; flag < 2; flag++) {
            if (s.mass[flag] === 0) continue;
            const prob = this.probabilities(t, shortIds, context, flag);
            propagate(next, prefix, 0, prob[0], s, flag);
            for (let i = 1; i < shortIds.length; i++) {
              const id = shortIds[i];
              const target = flag && prefix.id === id ? prefix : extend(prefix, id);
              propagate(next, target, 1, prob[i], s, flag);
            }
          }
        }
        const candidates = [...next.values()];
        if (candidates.length > pruning.maxCandidatesPerFrame) pruning.maxCandidatesPerFrame = candidates.length;
        for (const s of candidates) {
          s.total = s.mass[0] + s.mass[1];
          const rank = this.contextRank(s.prefix);  // always, so that a candidate's words are in place for what follows it
          s.key = s.total > 0 ? Math.log(s.total) + rank : -Infinity;
        }
        const ranked = candidates.sort((a, b) => (b.key > a.key) - (b.key < a.key));
        let keep = Math.min(width, ranked.length);
        if (ranked.length > width) pruning.beamWidthPruned += ranked.length - width;
        if (prune) {
          const beforeThresh = keep;
          const floor = ranked[0].key - prune;
          while (keep > 1 && ranked[keep - 1].key < floor) keep--;
          pruning.thresholdPruned += beforeThresh - keep;
        }
        beam = ranked.slice(0, keep);
        const scale = beam[0].mass[0] + beam[0].mass[1];
        for (const s of beam) {
          for (let flag = 0; flag < 2; flag++) {
            if (picks && s.best[flag] > 0)
              s.trace[flag] = { id: flag ? s.prefix.id : 0, previous: s.trace[flag] };
            s.mass[flag] /= scale;
            s.best[flag] /= scale;
          }
        }
      }
      let winner = beam[0];
      const closed = !history || this.finishOpen;
      let finalEntries = null;
      if (closed) {  // the audio ends here, so every candidate's last word is finished
        let top = -Infinity;
        finalEntries = [];
        for (const s of beam) {
          const total = s.mass[0] + s.mass[1];
          const done = this.finishWord(s.prefix);
          const logAcoustic = total > 0 ? Math.log(total) : -Infinity;
          const ctxScore = c.unit * done.units + c.wordCost * done.count + c.unlisted * done.off;
          const key = total > 0 ? logAcoustic + ctxScore : -Infinity;
          finalEntries.push({
            state: s,
            score: key,
            components: {
              logAcousticMass: logAcoustic,
              contextRank: ctxScore,
              units: done.units,
              wordCount: done.count,
              unlistedCount: done.off,
            },
          });
          if (total > 0 && key > top) {
            top = key;
            winner = s;
          }
        }
      } else if (nbestOptions?.nbest > 0) {
        finalEntries = beam.map((s) => {
          const total = s.mass[0] + s.mass[1];
          const logAcoustic = total > 0 ? Math.log(total) : -Infinity;
          const rank = s.prefix.rank ?? 0;
          return {
            state: s,
            score: total > 0 ? logAcoustic + rank : -Infinity,
            components: {
              logAcousticMass: logAcoustic,
              contextRank: rank,
              units: s.prefix.units ?? 0,
              wordCount: s.prefix.count ?? 0,
              unlistedCount: s.prefix.off ?? 0,
            },
          };
        });
      }
      if (nbestOptions?.nbest > 0 && finalEntries) {
        const sortedEntries = [...finalEntries].sort((a, b) => (b.score > a.score) - (b.score < a.score));
        this.lastNBest = this._collectNBest(sortedEntries, root, {
          k: nbestOptions.nbest,
          metric: nbestOptions.metric ?? "lexical",
          beamSize: width,
          shortlistSize: shortlistUsed,
          pruning,
        });
      } else {
        this.lastNBest = null;
      }
      if (picks) {
        let trace = winner.trace[winner.best[1] > winner.best[0] ? 1 : 0];
        for (let t = steps - 1; t >= 0; t--) {
          picks[t] = trace.id;
          trace = trace.previous;
        }
      }
      const result = [];
      for (let node = winner.prefix; node !== root; node = node.parent) result.push(node.id);
      return result.reverse();
    } finally {
      this.shortlistSize = prevShortlist;
    }
  }

  readHead(logits, rows, steps, picks = null, history = null, nbestOptions = null) {
    if (nbestOptions) {
      validatePositiveIntOpt(nbestOptions.nbest, "nbest");
      validatePositiveIntOpt(nbestOptions.beam, "beam");
      validatePositiveIntOpt(nbestOptions.shortlist, "shortlist");
    }
    if (this.wordContext) return this.readContext(logits, rows, steps, picks, history, nbestOptions);
    const width = nbestOptions?.beam ?? this.searchWidth ?? WIDTH;
    const prevShortlist = this.shortlistSize;
    if (nbestOptions?.shortlist != null) this.shortlistSize = nbestOptions.shortlist;
    const shortlistUsed = this.shortlistSize ?? SHORTLIST;
    const pruning = { beamWidthPruned: 0, thresholdPruned: 0, maxCandidatesPerFrame: 0 };
    this.logits = logits;
    this.rows = rows;
    this.filled = 0;
    if (this.e.length < steps * this.J) this.e = new Float64Array(steps * this.J);
    const last = history?.last ?? [0, 0];
    const root = { id: last[1], last, children: new Map() };
    const prior = this.piecePrior;
    if (prior) root.priorTail = history?.priorTail ?? last;
    const initial = state(root);
    const firstFlag = history?.prev ? 1 : 0;
    initial.mass[firstFlag] = initial.best[firstFlag] = 1;
    let beam = [initial];
    try {
      for (let t = 0; t < steps; t++) {
        this.project(t);
        if (this.residualGate) this.residualGate.frame(logits, rows, t, this.penalty);
        const shortIds = this.fullScorer ? null : this.shortlist(logits, t * this.V, beam);
        if (this.massCalibration) this.massCalibration.frame(logits, t * this.V, shortIds, this.penalty);
        const next = new Map();
        for (const s of beam) {
          const prefix = s.prefix;
          const context = this.context(prefix.last);
          const factors = prior ? prior.forPrefix(prefix) : null;
          for (let flag = 0; flag < 2; flag++) {
            if (s.mass[flag] === 0) continue;
            const full = this.fullScorer?.distribution(this, t, context, flag, beam);
            const ids = full?.ids ?? shortIds;
            const prob = full?.prob ?? this.probabilities(t, ids, context, flag);
            if (this.massCalibration) this.massCalibration.apply(ids, prob, prefix.id, flag);
            const emission = prior?.emissionScale ? prior.emissionScale(ids, prob, factors, prefix.id, flag) : null;
            propagate(next, prefix, 0, prob[0], s, flag);
            for (let i = 1; i < ids.length; i++) {
              const id = ids[i];
              const target = flag && prefix.id === id ? prefix : extend(prefix, id);
              let likelihood = prob[i];
              if (factors && target !== prefix) {
                likelihood *= factors[id];
                if (emission) likelihood *= emission[prior.begins[id] ? 1 : 0];
              }
              propagate(next, target, 1, likelihood, s, flag);
            }
          }
        }
        for (const s of next.values()) s.total = (s.mass[0] + s.mass[1]) * this.wordWeight(s.prefix);
        const candidates = [...next.values()];
        if (candidates.length > pruning.maxCandidatesPerFrame) pruning.maxCandidatesPerFrame = candidates.length;
        const ranked = this.spellingSearch ? this.spellingSearch.rank(candidates, t === steps - 1) :
          candidates.sort((a,b) => b.total - a.total);
        let keep = width;
        if (this.searchLimit > width) {
          const minimum = ranked[0].total * this.searchMass;
          while (keep < this.searchLimit && keep < ranked.length && ranked[keep].total >= minimum) keep++;
        }
        if (ranked.length > keep) pruning.beamWidthPruned += ranked.length - keep;
        beam = ranked.slice(0, keep);
        const scale = beam[0].mass[0] + beam[0].mass[1];
        for (const s of beam) {
          for (let flag = 0; flag < 2; flag++) {
            if (picks && s.best[flag] > 0)
              s.trace[flag] = { id: flag ? s.prefix.id : 0, previous: s.trace[flag] };
            s.mass[flag] /= scale;
            s.best[flag] /= scale;
          }
        }
      }
      const winner = beam[0];
      if (nbestOptions?.nbest > 0) {
        const entries = beam.map((s) => {
          const total = s.mass[0] + s.mass[1];
          return {
            state: s,
            score: total > 0 ? Math.log(total) : -Infinity,
            components: { logAcousticMass: total > 0 ? Math.log(total) : -Infinity, totalShare: total },
          };
        });
        this.lastNBest = this._collectNBest(entries, root, {
          k: nbestOptions.nbest,
          metric: nbestOptions.metric ?? "lexical",
          beamSize: width,
          shortlistSize: shortlistUsed,
          pruning,
        });
      } else {
        this.lastNBest = null;
      }
      if (picks) {
        let trace = winner.trace[winner.best[1] > winner.best[0] ? 1 : 0];
        for (let t = steps - 1; t >= 0; t--) {
          picks[t] = trace.id;
          trace = trace.previous;
        }
      }
      const result = [];
      for (let node = winner.prefix; node !== root; node = node.parent) result.push(node.id);
      return result.reverse();
    } finally {
      this.shortlistSize = prevShortlist;
    }
  }
}
