"""Build the optional annex file `context_ids.u16le` linking words.tsv.gz to context.bin.

Each valid line of words.tsv.gz (strictly two columns: WORD<tab>COUNT, no duplicates)
receives one little-endian uint16: its ID in context.bin, or 65535 if absent.
Writes a companion JSON metadata file recording SHA-256 digests of words.tsv.gz,
context.bin, and context_ids.u16le.

Usage:
  python context/build_context_ids.py WORDS.tsv.gz CONTEXT.bin OUT.u16le
"""
from __future__ import annotations

import gzip
import hashlib
import json
import struct
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c32_classes import C32_VERSION, assign_c32_class
from table import WordContext

ABSENT_ID = 65535


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_context_ids(words_tsv_gz: Path, context_bin: Path, out_path: Path, *, class_table: str | None = None) -> dict:
    if class_table is not None and class_table != C32_VERSION:
        raise ValueError(f"Unsupported class_table {class_table!r}; expected {C32_VERSION!r}")
    table = WordContext(context_bin)
    if table.words > ABSENT_ID:
        raise ValueError(f"context.bin has {table.words} entries, exceeding u16 max sentinel {ABSENT_ID}")

    ids: list[int] = []
    seen: set[str] = set()
    matched = 0
    class_mapped = 0
    absent = 0

    with gzip.open(words_tsv_gz, "rt", encoding="utf-8") as f:
        for lineno, raw_line in enumerate(f, 1):
            line = raw_line.rstrip("\r\n")
            tab = line.find("\t")
            if tab <= 0:
                continue
            rest = line[tab + 1 :].strip()
            if not rest:
                continue
            if "\t" in rest:
                raise ValueError(f"words.tsv.gz line {lineno} has more than two columns; keep WORD<tab>COUNT")
            word = unicodedata.normalize("NFC", line[:tab])
            if word in seen:
                raise ValueError(f"Duplicate word in words.tsv.gz at line {lineno}: {word!r}")
            seen.add(word)
            cid = table.id(word)
            if cid < 0 or cid == table.bos:
                if class_table == C32_VERSION:
                    cls_id = table.id(assign_c32_class(word))
                    if 0 <= cls_id < ABSENT_ID and cls_id != table.bos:
                        ids.append(cls_id)
                        class_mapped += 1
                        continue
                ids.append(ABSENT_ID)
                absent += 1
            else:
                if cid >= ABSENT_ID:
                    raise ValueError(f"Context ID {cid} collides with ABSENT_ID sentinel {ABSENT_ID}")
                ids.append(cid)
                matched += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = struct.pack(f"<{len(ids)}H", *ids)
    out_path.write_bytes(blob)

    meta = {
        "format": "context_ids.u16le.v1",
        "class_table": class_table,
        "absent_sentinel": ABSENT_ID,
        "words_count": len(ids),
        "matched": matched,
        "class_mapped": class_mapped,
        "absent": absent,
        "bos_id": int(table.bos),
        "bytes": len(blob),
        "sha256": {
            "words_tsv_gz": sha256_file(words_tsv_gz),
            "context_bin": sha256_file(context_bin),
            "context_ids_u16le": hashlib.sha256(blob).hexdigest(),
        },
    }
    Path(str(out_path) + ".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build optional context_ids.u16le annex linking words.tsv.gz to context.bin.")
    ap.add_argument("words", type=Path)
    ap.add_argument("context", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--c32", action="store_true", help=f"Map listed non-explicit words to {C32_VERSION} class IDs in context.bin")
    args = ap.parse_args()
    report = build_context_ids(args.words, args.context, args.out, class_table=C32_VERSION if args.c32 else None)
    print(json.dumps(report, ensure_ascii=False))
