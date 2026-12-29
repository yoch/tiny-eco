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
from table import WordContext

ABSENT_ID = 65535


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_context_ids(words_tsv_gz: Path, context_bin: Path, out_path: Path) -> dict:
    table = WordContext(context_bin)
    if table.words > ABSENT_ID:
        raise ValueError(f"context.bin has {table.words} entries, exceeding u16 max sentinel {ABSENT_ID}")

    ids: list[int] = []
    seen: set[str] = set()
    matched = 0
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
        "absent_sentinel": ABSENT_ID,
        "words_count": len(ids),
        "matched": matched,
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
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    report = build_context_ids(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    print(json.dumps(report, ensure_ascii=False))
