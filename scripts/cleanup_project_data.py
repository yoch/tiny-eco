#!/usr/bin/env python3
"""Auditable disk inventory & end-of-project cleanup tool for tiny-eco-fr.

Reads `docs/DISK_INVENTORY.json`, measures live disk sizes for every tracked heavy/gitignored
artifact, and refuses to delete any file tracked by Git (`git ls-files`).

Usage:
  # Audit current footprint (read-only dry-run, default):
  .venv/bin/python scripts/cleanup_project_data.py

  # Delete a specific lifecycle tier with explicit confirmation and audit logging:
  .venv/bin/python scripts/cleanup_project_data.py --tier DELETE_IMMEDIATELY_AFTER_INGEST --confirm --reason "400h CV 28.0 verified"

  # End-of-project full data cleanup (keeps git-tracked code/docs/reports & final release bundle):
  .venv/bin/python scripts/cleanup_project_data.py --tier S3_RESERVE_DELETE_AT_PROJECT_END S2_DATA_DELETE_AT_PROJECT_END --confirm --reason "Project finalized"
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INVENTORY_PATH = ROOT / "docs/DISK_INVENTORY.json"
LOG_PATH = ROOT / "docs/DISK_CLEANUP_LOG.jsonl"


def path_size_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file() or p.is_symlink():
        return p.stat().st_size if not p.is_symlink() else 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def resolve_entry_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def git_tracked_under(target: Path) -> list[str]:
    """Return any Git-tracked files inside `target` (and refuse any ancestor containing ROOT)."""
    t_res = target.resolve()
    r_res = ROOT.resolve()
    # P1 guard: if target is ROOT itself or ANY ancestor directory containing ROOT, hard refuse!
    if t_res == r_res or r_res.is_relative_to(t_res):
        return [f"<REPOSITORY_ROOT:{r_res}>"]
    try:
        rel = t_res.relative_to(r_res)
    except ValueError:
        return []  # External path (e.g. ~/Downloads/archive.tar.gz) that does NOT contain ROOT.
    res = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--", str(rel)],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"git ls-files check failed: {res.stderr.strip()}")
    return [ln for ln in res.stdout.splitlines() if ln.strip()]


def main():
    ap = argparse.ArgumentParser(description="Auditable disk inventory and tiered cleanup tool.")
    ap.add_argument("--inventory", type=Path, default=INVENTORY_PATH)
    ap.add_argument("--tier", nargs="*", default=[], help="Lifecycle tier(s) to target")
    ap.add_argument("--ids", nargs="*", default=[], help="Specific inventory entry ID(s) to target")
    ap.add_argument("--confirm", action="store_true", help="Actually delete targeted entries (default is read-only audit)")
    ap.add_argument("--reason", default="", help="Audit log reason recorded in docs/DISK_CLEANUP_LOG.jsonl")
    args = ap.parse_args()

    inv = json.loads(args.inventory.read_text(encoding="utf-8"))
    entries = inv.get("entries", [])
    free_before_gib = shutil.disk_usage(ROOT).free / (1024**3)

    rows = []
    tier_totals: dict[str, int] = {}
    selected = []
    for e in entries:
        p = resolve_entry_path(e["path"])
        exists = p.exists()
        sz = path_size_bytes(p)
        tier = e["tier"]
        tier_totals[tier] = tier_totals.get(tier, 0) + sz
        matched = (not args.tier and not args.ids) or (tier in args.tier) or (e["id"] in args.ids)
        rec = {
            "id": e["id"],
            "tier": tier,
            "path": str(p),
            "exists": exists,
            "size_gib": round(sz / (1024**3), 3),
            "size_bytes": sz,
            "selected": matched,
        }
        rows.append(rec)
        if matched and (args.tier or args.ids):
            selected.append((e, p, sz))

    if not args.confirm:
        out = {
            "mode": "dry_run_audit",
            "free_disk_gib": round(free_before_gib, 2),
            "totals_by_tier_gib": {k: round(v / (1024**3), 3) for k, v in tier_totals.items()},
            "total_tracked_reclaimable_gib": round(sum(tier_totals.values()) / (1024**3), 3),
            "entries": rows,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    if not selected:
        raise SystemExit("Pass --tier and/or --ids with --confirm to specify what to delete.")

    # P2 guard: preflight ALL selected targets BEFORE deleting a single file.
    for e, p, _sz in selected:
        if p.exists():
            tracked = git_tracked_under(p)
            if tracked:
                raise SystemExit(
                    f"HARD REFUSAL: {p} contains protected/Git-tracked content (e.g. {tracked[0]}); aborting before any deletion."
                )

    deleted = []
    freed_bytes = 0
    err = None
    try:
        for e, p, sz in selected:
            if not p.exists():
                deleted.append({"id": e["id"], "path": str(p), "status": "already_absent", "freed_bytes": 0})
                continue
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            else:
                p.unlink()
            freed_bytes += sz
            deleted.append({"id": e["id"], "tier": e["tier"], "path": str(p), "status": "deleted", "freed_bytes": sz})
    except Exception as exc:
        err = exc
        raise
    finally:
        if deleted:
            free_after_gib = shutil.disk_usage(ROOT).free / (1024**3)
            event = {
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "reason": args.reason or "manual_cleanup",
                "tiers": args.tier,
                "ids": args.ids,
                "partial_error": str(err) if err is not None else None,
                "freed_gib": round(freed_bytes / (1024**3), 3),
                "free_disk_before_gib": round(free_before_gib, 2),
                "free_disk_after_gib": round(free_after_gib, 2),
                "deleted": deleted,
            }
            with LOG_PATH.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(event, ensure_ascii=False) + "\n")
            if err is None:
                print(json.dumps(event, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
