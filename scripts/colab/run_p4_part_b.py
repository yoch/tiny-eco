"""Phase 4 launcher: two 60k runs in a row, backed up to Drive and resumable on a fresh Colab session.

The Phase 4 runs themselves used the version of commit 5045dba. This one also saves the last ckpt.pt explicitly,
checks that the files of a finished run belong together, and writes results.json last: on Drive it means "complete".
"""
import hashlib, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path("/content/tiny-eco")
DATA = Path("/content/feats/v2_600h")
LOCAL_RUNS = Path("/content/runs_p4")
DRIVE_RUNS = Path("/content/drive/MyDrive/tiny-eco-fr/runs_p4")
IPA_V54_CACHE = str(DATA / "ipa_v54_cache.pt")
PIECES = "bpe256-8e290e8c.model"

TRAIN_SETS = (
    [f"cv_fr_s{i:02d}" for i in range(20)]
    + [f"mls_fr_s{i:02d}:2" for i in range(2)]
    + [f"voxpopuli_fr_s{i:02d}:2" for i in range(4)]
    + [f"yodas_fr_s{i:02d}:2" for i in range(4)]
    + [f"vibravox_clean_s{i:02d}:10" for i in range(20)]
    + [f"vibravox_noisy_s{i:02d}:15" for i in range(12)]
)
DEVS = [
    "fleursval-dev", "mlsdev-dev", "voxpopuli_dev_00-dev",
    "cv_fr_dev-dev", "vibravox_noisy_dev_00-dev", "vibravox_clean_dev_00-dev",
]
ARCH_FLAGS = {
    "d160": ["--arch", "classic", "--d", "160", "--layers", "16", "--factor", "4", "--squeeze", "4", "12", "--kernel", "15", "--inter", "12"],
    "d192_ff35": ["--arch", "classic", "--d", "192", "--layers", "16", "--factor", "4", "--squeeze", "4", "12", "--kernel", "15", "--inter", "12", "--ff-mult", "3.5"],
}

def atomic_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.part"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def finish_run(local_dir: Path, drv_dir: Path):
    """Back up a finished run. Nothing marks it complete on Drive until every file is there and matches."""
    import torch
    results = json.loads((local_dir / "results.json").read_text())
    steps = {"results.json": results["final"]["steps"]}
    for fn in ("ckpt.pt", "last.pt"):
        steps[fn] = torch.load(local_dir / fn, map_location="cpu", weights_only=False)["step"]
    if len(set(steps.values())) != 1:
        raise RuntimeError(f"{local_dir.name}: final files come from different steps: {steps}")
    for fn in ("ckpt.pt", "last.pt", "stats.json", PIECES, "train.log", "results.json"):
        atomic_copy(local_dir / fn, drv_dir / fn)
        if sha256(local_dir / fn) != sha256(drv_dir / fn):
            raise RuntimeError(f"{local_dir.name}: {fn} differs on Drive after the copy")
    print(f"[sync] final files of {local_dir.name} verified on Drive (step {steps['ckpt.pt']})", flush=True)

def sync_watcher(local_dir: Path, drv_dir: Path, log_file: Path, stop_ev: threading.Event):
    last_mtime = 0.0
    while not stop_ev.wait(20.0):
        ckpt = local_dir / "ckpt.pt"
        if ckpt.is_file():
            mt = ckpt.stat().st_mtime
            if mt > last_mtime + 1.0:
                last_mtime = mt
                try:
                    for fn in ("last.pt", "ckpt.pt", "stats.json", PIECES):
                        p = local_dir / fn
                        if p.is_file():
                            atomic_copy(p, drv_dir / fn)
                    if log_file.is_file():
                        atomic_copy(log_file, drv_dir / "train.log")
                    print(f"[sync] backed up checkpoint for {local_dir.name} to Drive", flush=True)
                except Exception as e:
                    print(f"[sync-warn] {e}", flush=True)

def train_command(local_dir: Path, arch: str, seed: int, steps: int, eval_every: int, ipa_weight: float, ipa_cache, resume_arg: list) -> list:
    ipa_args = ["--ipa-weight", str(ipa_weight)]
    if ipa_cache and ipa_weight > 0:
        ipa_args += ["--ipa-cache", str(ipa_cache)]
    return [
        sys.executable, "-u", str(ROOT / "train/train_encoder.py"),
        "--data", str(DATA),
        "--out", str(local_dir),
        "--train", *TRAIN_SETS,
        "--dev", *DEVS,
        "--tokenizer", str(DATA / PIECES),
        "--vocab", "256",
        "--batch-frames", "80000", "--loader-threads", "6", "--ordered-batches",
        "--muon", "--lr", "0.0025", "--warmup", "1500", "--weight-decay", "0.01",
        "--dropout", "0.08", "--ema", "0.999", "--branch-scale", "0.1",
        "--kd", "1.0", "--kd-format", "mvq", "--kd-layers", "8", "16", "--kd-taps", "7", "11",
        "--mask-teacher-padding",
        "--augment", "--augment-strength", "0.45", "--tempo-prob", "0.4",
        "--band-limit", "0.15", "--edges", "0.3", "--time-masks", "6", "--freq-masks", "2",
        "--steps", str(steps), "--minutes", "600", "--eval-every", str(eval_every),
        "--seed", str(seed), "--device", "cuda",
        *ipa_args,
        *ARCH_FLAGS[arch],
        *resume_arg,
    ]

def run_job(run_name: str, arch: str, seed: int, steps: int, eval_every: int, ipa_weight: float = 0.0, ipa_cache: str = None):
    drv_dir = DRIVE_RUNS / run_name
    local_dir = LOCAL_RUNS / run_name
    if (drv_dir / "results.json").is_file():
        print(f"[skip] {run_name} already completed on Drive!", flush=True)
        res = json.loads((drv_dir / "results.json").read_text())
        f = res["final"]
        return sum(f[d] for d in DEVS) / len(DEVS), f
    local_dir.mkdir(parents=True, exist_ok=True)
    drv_dir.mkdir(parents=True, exist_ok=True)

    resume_arg = []
    if not (local_dir / "ckpt.pt").is_file() and (drv_dir / "ckpt.pt").is_file():
        print(f"[resume] restoring ckpt.pt from Drive for {run_name}", flush=True)
        atomic_copy(drv_dir / "ckpt.pt", local_dir / "ckpt.pt")
    if not (local_dir / "train.log").is_file() and (drv_dir / "train.log").is_file():
        shutil.copy2(drv_dir / "train.log", local_dir / "train.log")
    if (local_dir / "ckpt.pt").is_file():
        resume_arg = ["--resume", str(local_dir / "ckpt.pt")]

    cmd = train_command(local_dir, arch, seed, steps, eval_every, ipa_weight, ipa_cache, resume_arg)
    log_file = local_dir / "train.log"
    print(f"\n=== STARTING {run_name} (arch={arch}, seed={seed}, steps={steps}, ipa={ipa_weight}, cache={bool(ipa_cache)}) ===", flush=True)
    stop_ev = threading.Event()
    t = threading.Thread(target=sync_watcher, args=(local_dir, drv_dir, log_file, stop_ev), daemon=True)
    t.start()
    t0 = time.time()
    with open(log_file, "ab") as lf:
        rc = subprocess.call(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
    stop_ev.set()
    t.join(timeout=60)
    print(f"=== FINISHED {run_name} rc={rc} in {(time.time()-t0)/60:.1f} min ===", flush=True)
    if rc != 0:
        if log_file.is_file():
            atomic_copy(log_file, drv_dir / "train.log")
        raise SystemExit(rc)

    finish_run(local_dir, drv_dir)
    res = json.loads((drv_dir / "results.json").read_text())
    f = res["final"]
    macro = sum(f[d] for d in DEVS) / len(DEVS)
    print(f"[DONE {run_name}] macro_greedy={macro:.2f}% | train_min={f['train_minutes']} | {json.dumps(f)}", flush=True)
    return macro, f

if __name__ == "__main__":
    assert Path(IPA_V54_CACHE).is_file(), f"Missing {IPA_V54_CACHE}"
    LOCAL_RUNS.mkdir(parents=True, exist_ok=True)
    DRIVE_RUNS.mkdir(parents=True, exist_ok=True)
    run_job("p4_d192_ff35_60k_s42", "d192_ff35", 42, 60000, eval_every=4000, ipa_weight=0.15, ipa_cache=IPA_V54_CACHE)
    run_job("p4_d160_60k_s42", "d160", 42, 60000, eval_every=4000, ipa_weight=0.0)
    print("\n=== ALL PHASE 4 60k DUEL RUNS COMPLETE! ===", flush=True)
