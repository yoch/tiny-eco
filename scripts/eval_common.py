"""Shared evaluation rules: clip identity, clustering and the stratified paired bootstrap.

Clip identity is (split, row_offset). An id alone is not enough: FLEURS ids are SENTENCE ids, read by several
speakers. Nothing here guesses: an ambiguous, missing, duplicated or contradictory identity raises ClipIdentityError.
The JavaScript evaluators apply the same rules (scripts/audit_common.mjs).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


class ClipIdentityError(ValueError):
    pass


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def _offset(value, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ClipIdentityError(f"{where}: invalid row_offset {value!r}")
    return value


def check_index(index: list[dict], *, split: str, mel_rows: int | None = None) -> dict[int, dict]:
    """Offsets of an index must be unique, in bounds and must not overlap."""
    by_off: dict[int, dict] = {}
    for it in index:
        off, n = _offset(it.get("off"), f"{split} index"), it.get("n")
        if off is None or not isinstance(n, int) or n <= 0:
            raise ClipIdentityError(f"{split} index: clip {it.get('id')} has no valid offset and length")
        if off in by_off:
            raise ClipIdentityError(f"{split} index: duplicated offset {off}")
        by_off[off] = it
    end = 0
    for off in sorted(by_off):
        if off < end:
            raise ClipIdentityError(f"{split} index: clip at offset {off} overlaps the previous one")
        end = off + by_off[off]["n"]
    if mel_rows is not None and end > mel_rows:
        raise ClipIdentityError(f"{split} index: clips end at row {end}, features have {mel_rows} rows")
    return by_off


def resolve_clips(rows: list[dict], index: list[dict], *, split: str, companion: list[dict] | None = None,
                  mel_rows: int | None = None, to_lexical=None) -> list[dict]:
    """The exact index entry of every row. `companion` holds one record per row, in the same order.

    Same order is not proof enough when several speakers read one sentence: for those ids the companion must also
    carry the same prediction as the row (`preds[s]` against `systems[s].final_text`)."""
    by_off = check_index(index, split=split, mel_rows=mel_rows)
    by_id: dict[str, list[dict]] = defaultdict(list)
    for it in index:
        by_id[str(it["id"])].append(it)
    if companion is not None and len(companion) != len(rows):
        raise ClipIdentityError(f"{split}: companion file has {len(companion)} rows, expected {len(rows)}")
    used: set[int] = set()
    out = []
    for i, r in enumerate(rows):
        cid = str(r["id"])
        where = f"{split} row {i} (id {cid})"
        own, other = _offset(r.get("row_offset"), where), None
        sources = [r]
        if companion is not None:
            c = companion[i]
            if str(c.get("id")) != cid or c.get("split", split) != split:
                raise ClipIdentityError(f"{where}: companion row is another clip ({c.get('split')}, {c.get('id')})")
            if None not in (c.get("ref_lexical"), r.get("ref_lexical")) and c["ref_lexical"] != r["ref_lexical"]:
                raise ClipIdentityError(f"{where}: companion reference differs")
            other = _offset(c.get("row_offset"), f"{where}, companion")
            sources.append(c)
            shared = [s for s in r.get("systems") or {} if s in (c.get("preds") or {})]
            if any(r["systems"][s]["final_text"] != c["preds"][s] for s in shared):
                raise ClipIdentityError(f"{where}: companion prediction differs, the two files are not aligned")
            if own is None and not shared and len(by_id[cid]) > 1:
                raise ClipIdentityError(f"{where}: {len(by_id[cid])} recordings share this id and the companion has no common prediction to prove the match")
        if own is not None and other is not None and own != other:
            raise ClipIdentityError(f"{where}: row_offset {own} contradicts companion offset {other}")
        off = own if own is not None else other
        if off is None:
            found = by_id[cid]
            if len(found) > 1:
                raise ClipIdentityError(f"{where}: {len(found)} recordings share this id, row_offset is required")
            if not found:
                raise ClipIdentityError(f"{where}: not in the index")
            it = found[0]
        else:
            it = by_off.get(off)
            if it is None:
                raise ClipIdentityError(f"{where}: no clip starts at offset {off}")
            if str(it["id"]) != cid:
                raise ClipIdentityError(f"{where}: offset {off} belongs to id {it['id']}")
        if it["off"] in used:
            raise ClipIdentityError(f"{where}: offset {it['off']} is used twice")
        used.add(it["off"])
        for src in sources:
            n = src.get("n_frames")
            if n is not None and n != it["n"]:
                raise ClipIdentityError(f"{where}: length {n} differs from the index ({it['n']})")
            if src.get("ref_acoustic") is not None and src["ref_acoustic"] != it.get("text"):
                raise ClipIdentityError(f"{where}: reference differs from the index")
            if to_lexical is not None and src.get("ref_lexical") is not None and it.get("text") is not None \
                    and to_lexical(it["text"]) != src["ref_lexical"]:
                raise ClipIdentityError(f"{where}: reference differs from the index")
        out.append(it)
    return out


def attach_row_offsets(rows: list[dict], index_dir: Path, *, companion: list[dict] | None = None, to_lexical=None) -> list[dict]:
    """Rows with a verified `row_offset` and `n_frames`, for every split of a JSONL."""
    if companion is not None and len(companion) != len(rows):
        raise ClipIdentityError(f"companion file has {len(companion)} rows, expected {len(rows)}")
    by_split: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_split[r["split"]].append(i)
    out: list[dict] = [{} for _ in rows]
    for split, pos in by_split.items():
        index = json.loads((Path(index_dir) / f"{split}.index.json").read_text(encoding="utf-8"))
        mel = Path(index_dir) / f"{split}.mel.u8"
        found = resolve_clips([rows[i] for i in pos], index, split=split, to_lexical=to_lexical,
                              companion=[companion[i] for i in pos] if companion is not None else None,
                              mel_rows=mel.stat().st_size // 80 if mel.is_file() else None)
        for i, it in zip(pos, found):
            out[i] = {**rows[i], "row_offset": it["off"], "n_frames": it["n"]}
    return out


def pair_by_clip(a: list[dict], b: list[dict]) -> list[tuple[dict, dict]]:
    """Pair two result files clip by clip, whatever their order; both must cover the same recordings."""
    def keyed(rows: list[dict], name: str) -> dict:
        out = {}
        for r in rows:
            if r.get("row_offset") is None:
                raise ClipIdentityError(f"{name}: row without row_offset ({r.get('split')}, {r.get('id')})")
            k = (r["split"], r["row_offset"])
            if k in out:
                raise ClipIdentityError(f"{name}: {k} appears twice")
            out[k] = r
        return out
    ka, kb = keyed(a, "first file"), keyed(b, "second file")
    if set(ka) != set(kb):
        raise ClipIdentityError(f"files cover different clips ({len(set(ka) ^ set(kb))} unmatched)")
    for k, r in ka.items():
        if str(r["id"]) != str(kb[k]["id"]) or r.get("ref_lexical") != kb[k].get("ref_lexical"):
            raise ClipIdentityError(f"{k}: id or reference differs between the two files")
    return [(r, kb[k]) for k, r in ka.items()]


def canonical_cluster_key(split: str, speaker_id: str | None, clip_id: str, row_offset: int | None = None) -> str:
    """Independent unit for folds and resampling.

    FLEURS: the sentence, always (its speakers read the same text). VibraVox: the speaker, shared by the clean and
    noisy sets. VibraVox and MLS ids start with the speaker, which is preferred to an explicit speaker_id: the key
    then stays the same when only one of the two files carries that field.
    """
    cid = str(clip_id)
    head = cid.split("_", 1)[0] if "_" in cid else None
    if split.startswith("fleurs"):
        return f"fleurs_sent:{cid}"
    if split.startswith("vibravox"):
        return f"vibravox_shared_spk:{cid.rsplit('_', 1)[0] if head else (speaker_id or cid)}"
    if split.startswith("mls"):
        return f"mls_spk:{head or speaker_id or cid}"
    if speaker_id:
        return f"{split}:spk:{speaker_id}"
    if split.startswith("voxpopuli"):
        return f"vox_sess:{head or cid}"
    return f"{split}:off_{row_offset}" if row_offset is not None else f"{split}:clip:{cid}"


def row_cluster(rec: dict) -> str:
    return canonical_cluster_key(str(rec.get("split", "")), rec.get("speaker_id"), str(rec.get("id", "")), rec.get("row_offset"))


FEW_CLUSTERS = 10


class StratifiedBootstrap:
    """Shared resamples for paired comparisons over several domains.

    Domains that share clusters (VibraVox clean and noisy) form one stratum, so a speaker is drawn for both at once.
    Every stratum keeps its own number of clusters, and a draw that leaves a domain empty is drawn again: each
    replicate therefore averages all domains.
    """

    def __init__(self, records: list[dict], words: list[int], *, n_resamples: int = 2000, seed: int = 42):
        self.splits = sorted({r["split"] for r in records})
        keys = [row_cluster(r) for r in records]
        names = sorted(set(keys))
        pos = {k: i for i, k in enumerate(names)}
        self.cl = np.array([pos[k] for k in keys])
        self.sp = np.array([self.splits.index(r["split"]) for r in records])
        self.W = self.table(np.asarray(words, float))
        present = self.W > 0
        label = list(range(len(self.splits)))
        for row in present:  # domains linked by a common cluster get the same label
            linked = {label[j] for j in np.flatnonzero(row)}
            if len(linked) > 1:
                label = [min(linked) if x in linked else x for x in label]
        self.strata = []
        rng = np.random.default_rng(seed)
        self.draws = np.zeros((n_resamples, len(names)))
        for lab in sorted(set(label)):
            dom = [j for j in range(len(self.splits)) if label[j] == lab]
            members = np.flatnonzero(present[:, dom].any(1))
            if not len(members):
                raise ValueError("a domain has no reference words")
            todo = np.arange(n_resamples)
            while len(todo):
                d = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), size=len(todo))
                self.draws[np.ix_(todo, members)] = d
                todo = todo[((d @ self.W[np.ix_(members, dom)]) == 0).any(1)]
            self.strata.append({"domains": [self.splits[j] for j in dom], "clusters": int(len(members)),
                                "few_clusters": bool(len(members) < FEW_CLUSTERS)})
        self.Wb = self.draws @ self.W
        self.n_resamples, self.seed, self.clusters = n_resamples, seed, len(names)

    def table(self, v: np.ndarray) -> np.ndarray:
        t = np.zeros((int(self.cl.max()) + 1, len(self.splits)))
        np.add.at(t, (self.cl, self.sp), v)
        return t

    def compare(self, err_a, err_b) -> dict:
        """Unrounded WER of both systems, B - A deltas and 95% intervals, in percentage points."""
        ta, tb = self.table(np.asarray(err_a, float)), self.table(np.asarray(err_b, float))
        diff, tot = tb - ta, self.W.sum(0)
        boot = self.draws @ diff
        by_dom = 100 * boot / self.Wb

        def entry(a: float, b: float, d: np.ndarray) -> dict:
            lo, hi = np.percentile(d, [2.5, 97.5])
            return {"wer_a_pct": a, "wer_b_pct": b, "delta_pp": b - a, "ci95_pp": [float(lo), float(hi)],
                    "two_sided_p": float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))}
        wa, wb = 100 * ta.sum(0) / tot, 100 * tb.sum(0) / tot
        return {
            "errors_a": int(ta.sum()), "errors_b": int(tb.sum()), "words": int(tot.sum()),
            "macro": entry(float(wa.mean()), float(wb.mean()), by_dom.mean(1)),
            "micro": entry(float(100 * ta.sum() / tot.sum()), float(100 * tb.sum() / tot.sum()), 100 * boot.sum(1) / self.Wb.sum(1)),
            "by_split": {s: entry(float(wa[j]), float(wb[j]), by_dom[:, j]) for j, s in enumerate(self.splits)},
        }

    def describe(self) -> dict:
        return {"method": "paired cluster bootstrap, stratified by domain, VibraVox speakers drawn jointly",
                "clusters": self.clusters, "resamples": self.n_resamples, "seed": self.seed, "strata": self.strata}


def rounded(obj, digits: int = 3):
    """Round for display only, after every gate has been decided on exact values."""
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, digits) for v in obj]
    return obj
