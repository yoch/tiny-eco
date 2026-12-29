import { DictationHead } from './dictation.mjs';
import { LivePrefixReader } from './live_prefix.mjs';

function applyWordList(reader, picks, changes) {
  const out = [];
  let open = null;
  let prev = 0;
  function finish(frame) {
    if (!open) return;
    const correction = reader.check(open, frame, out, picks, changes);
    if (correction) out.splice(open.place, out.length - open.place, ...correction.toks);
  }
  for (let t = 0; t < picks.length; t++) {
    const id = picks[t];
    if (id && id !== prev) {
      if (id > 1 && reader.starts[id]) {
        finish(t);
        const ctx = new Array(reader.k).fill(0).concat(out.slice(-reader.k)).slice(-reader.k);
        open = { frame: t, place: out.length, ctx };
      }
      out.push(id);
    }
    prev = id;
  }
  finish(picks.length);
  return out;
}

// Decode one file chunk. The calibrated dictionary check uses the winning
// hypothesis's frame alignment and the same projected rows as the prefix search.
export class FilePrefixHead extends DictationHead {
  constructor(meta, weights, pieces, words, settings, blankPenalty = 0.75) {
    super(meta, weights, pieces, words, settings, blankPenalty);
    this.prefix = new LivePrefixReader({...meta, no_sound_score:this.penalty}, weights, pieces, words, settings, this);
  }

  // Reads with the model's word-context table (a WordContext), or without it (null). settings: the "context" card.
  useContext(table, settings) {
    this.prefix.useContext(table, settings);
  }

  read(logits, rows, steps, picks = null, changes = null) {
    const frames = picks ?? new Int32Array(steps);
    this.prefix.cache = this.cache;
    this.prefix.readHead(logits, rows, steps, frames);
    this.logits = logits;
    this.rows = rows;
    this.e = this.prefix.e;
    this.filled = this.prefix.filled;
    return applyWordList(this, frames, changes);
  }

  // Diagnostic file read returning both the exact normal production top-1 result and the prefix beam's N-best list.
  readWithNBest(logits, rows, steps, options = {}) {
    const { nbest = 8, beam = null, shortlist = null, metric = "lexical", picks = null, changes = null } = options;
    if (!Number.isInteger(nbest) || nbest < 1) throw new RangeError(`nbest must be a positive integer, got ${nbest}`);
    if (beam !== null && (!Number.isInteger(beam) || beam < 1)) throw new RangeError(`beam must be a positive integer, got ${beam}`);
    if (shortlist !== null && (!Number.isInteger(shortlist) || shortlist < 1)) throw new RangeError(`shortlist must be a positive integer, got ${shortlist}`);

    const frames = picks ?? new Int32Array(steps);
    this.prefix.cache = this.cache;
    this.prefix.readHead(logits, rows, steps, frames, null, { nbest, beam, shortlist, metric });
    this.logits = logits;
    this.rows = rows;
    this.e = this.prefix.e;
    this.filled = this.prefix.filled;
    const diagnosticIds = applyWordList(this, frames, changes);
    const diagnosticText = this.textOf(diagnosticIds);
    const nbestResult = this.prefix.lastNBest;

    // Keep production fileTop1 strictly separate whenever diagnostic beam or shortlist differs from production settings.
    const overridesSearch = beam !== null || shortlist !== null;
    const prodIds = overridesSearch ? this.read(logits, rows, steps) : diagnosticIds;
    const prodText = overridesSearch ? this.textOf(prodIds) : diagnosticText;

    return {
      ids: prodIds,
      text: prodText,
      diagnosticIds,
      diagnosticText,
      nbest: nbestResult,
    };
  }
}
