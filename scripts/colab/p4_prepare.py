import hashlib, json, os, shutil, subprocess, sys, tarfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DRV = Path(os.environ.get("P4_DRV", "/content/drive/MyDrive/tiny-eco-fr"))
FEATS = Path(os.environ.get("P4_FEATS", "/content/feats"))
ROOT = Path(os.environ.get("P4_ROOT", "/content/tiny-eco"))
RUN = "p4_d192_ff35_60k_s42"
COMMIT = "b035f7423e856d10207ff191140b00a7a43bf883"
PINNED = {
    "train/train_encoder.py": "4b397e41932dd534ed5d7c8b382d6026649d6519199d95db747dbed1213a5cad",
    "src/tiny_eco/model.py": "48ebbb6508772fdbfbce89cd2173943438d3db0be64d6fe61567b8cf77138808",
    "src/tiny_eco/ipa_fr.py": "253501dc061a0f3eee616e59e8fdc21336146ecf30060a217134c8d951fffde9",
}
IPA_SHA = "53d376a38f022f415d3cef2d2d31a15b89a2a751bf707de5400aab21c4ff0eee"
CHUNK, WORKERS = 16 << 20, 32
T0 = time.time()
done_bytes, lock = 0, threading.Lock()

def say(*a): print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(8 << 20): h.update(b)
    return h.hexdigest()

def copy_range(sfd, soff, dst, doff, n):
    """Copy n bytes; retries transient Drive errors and never accepts a short read."""
    global done_bytes
    dfd = os.open(dst, os.O_WRONLY)
    try:
        left = n
        while left:
            for attempt in range(5):
                try:
                    b = os.pread(sfd, left, soff); break
                except OSError:
                    if attempt == 4: raise
                    time.sleep(1 + attempt)
            if not b: raise IOError(f"unexpected end of data for {dst}")
            view = memoryview(b)
            while view:
                w = os.pwrite(dfd, view, doff); view = view[w:]; doff += w
            soff += len(b); left -= len(b)
    finally:
        os.close(dfd)
    with lock: done_bytes += n

def submit_file(pool, futs, sfd, soff, size, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists(): dst.unlink()
    with open(dst, "wb") as f: f.truncate(size)
    for o in range(0, size, CHUNK):
        futs.append(pool.submit(copy_range, sfd, soff + o, dst, o, min(CHUNK, size - o)))

def load_tar(pool, src):
    """Headers are walked once; member bytes are fetched in parallel as soon as they are known."""
    futs, sizes, others, sfd = [], {}, [], os.open(src, os.O_RDONLY)
    with tarfile.open(src, "r:") as tf:
        for m in tf:
            name = Path(m.name)
            assert not name.is_absolute() and ".." not in name.parts, m.name
            if name.name.startswith("._") or name.name.endswith(".provenance.jsonl"): continue
            if m.isreg() and not m.issparse():
                submit_file(pool, futs, sfd, m.offset_data, m.size, FEATS / name); sizes[FEATS / name] = m.size
            elif not m.isdir(): others.append(m)
        for f in futs: f.result()
        for m in others: tf.extract(m, FEATS)
    os.close(sfd)
    for p, n in sizes.items(): assert p.stat().st_size == n, p
    say(f"loaded {src.name}: {len(sizes)} files, {sum(sizes.values())/1e9:.2f} GB")

def load_files(pool, pairs, label):
    futs, fds = [], []
    for src, dst in pairs:
        fd = os.open(src, os.O_RDONLY); fds.append(fd)
        submit_file(pool, futs, fd, 0, os.fstat(fd).st_size, dst)
    for f in futs: f.result()
    for fd in fds: os.close(fd)
    say(f"loaded {label}: {len(pairs)} files")

def setup_code():
    ROOT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(DRV / "colab_code_bundle.tar.gz", "r:gz") as tf: tf.extractall(ROOT)
    for rel, want in PINNED.items():
        url = f"https://raw.githubusercontent.com/yoch/tiny-eco/{COMMIT}/{rel}"
        data = urllib.request.urlopen(url, timeout=60).read()
        assert hashlib.sha256(data).hexdigest() == want, f"wrong content for {rel}"
        (ROOT / rel).write_bytes(data)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sentencepiece"])
    say("code ready at", COMMIT[:7])

def assemble():
    """Same layout, order and bounds checks as the original notebook cell."""
    out = FEATS / "v2_600h"
    out.mkdir(parents=True, exist_ok=True)
    def link(src, dst):
        if dst.exists() or dst.is_symlink(): dst.unlink()
        dst.symlink_to(src.resolve())
    for pat in ("stats.json", "teacher_pca.npz", "mvq_codebooks.npz", "*.model", "*-dev.*", "noise.*"):
        for p in sorted((FEATS / "s2_fr").glob(pat)): link(p, out / p.name)
    hours, clips, shards = 0.0, 0, 0
    for d in (FEATS / "s2_fr", FEATS / "s3_cv_fr", FEATS / "v2_yodas_fr"):
        for idx in sorted(d.glob("*.index.json")):
            if idx.name.endswith(("-dev.index.json", "-test.index.json")): continue
            name = idx.name[:-len(".index.json")]
            mel = d / f"{name}.mel.u8"
            if not mel.is_file(): mel = d / f"{name}.mel.f16"
            t8, t16 = d / f"{name}.t8.mvq", d / f"{name}.t16.mvq"
            rows = json.loads(idx.read_text(encoding="utf-8"))
            mel_rows = mel.stat().st_size // (80 if mel.suffix == ".u8" else 160)
            mvq_rows = t8.stat().st_size // 16
            assert t8.stat().st_size == t16.stat().st_size, name
            for r in rows:
                assert 0 <= r["off"] and r["off"] + r["n"] <= mel_rows, name
                assert 0 <= r["toff"] and r["toff"] + r["tn"] <= mvq_rows, name
            for p in (idx, mel, t8, t16): link(p, out / p.name)
            hours += sum(r["n"] for r in rows) / 360000.0; clips += len(rows); shards += 1
    say(f"assembled: {shards} shards | {clips:,} clips | {hours:.2f} h")
    return shards, clips, round(hours, 2)

def check_checkpoint():
    import torch
    d = DRV / "runs_p4" / RUN
    loc = Path("/content/runs_p4") / RUN
    loc.mkdir(parents=True, exist_ok=True)
    keep = d / "ckpt_step24000_backup.pt"
    if not (loc / "ckpt.pt").is_file(): shutil.copy2(d / "ckpt.pt", loc / "ckpt.pt")
    if not (loc / "train.log").is_file() and (d / "train.log").is_file(): shutil.copy2(d / "train.log", loc / "train.log")
    ck = torch.load(loc / "ckpt.pt", map_location="cpu", weights_only=False)
    say("checkpoint step", ck["step"], "of", ck["total_steps"])
    assert ck["step"] >= 24000 and ck["total_steps"] == 60000
    if ck["step"] == 24000 and not keep.is_file():
        tmp = d / ".ckpt_step24000_backup.part"
        shutil.copy2(loc / "ckpt.pt", tmp); os.replace(tmp, keep)
        say("untouched copy kept on Drive:", keep.name)

def main():
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip()
    say("GPU:", gpu); assert "L4" in gpu, "not an L4: stopping here"
    FEATS.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(FEATS).free > 45e9, "not enough local disk"
    yodas = [(DRV / "v2_yodas_fr" / f"yodas_fr_s{i:02d}{e}", FEATS / "v2_yodas_fr" / f"yodas_fr_s{i:02d}{e}")
             for i in range(4) for e in (".mel.u8", ".t8.mvq", ".t16.mvq", ".index.json")]
    ipa = FEATS / "ipa_v54_cache_600h.pt"
    stop = threading.Event()
    def progress():
        last = 0
        while not stop.wait(15):
            say(f"{done_bytes/1e9:5.2f} GB, {(done_bytes-last)/15e6:.0f} MB/s"); last = done_bytes
    threading.Thread(target=progress, daemon=True).start()
    with ThreadPoolExecutor(WORKERS) as pool, ThreadPoolExecutor(6) as jobs:
        fs = [jobs.submit(setup_code), jobs.submit(check_checkpoint),
              jobs.submit(load_tar, pool, DRV / "s2_fr_clean_mvq.tar"), jobs.submit(load_tar, pool, DRV / "s3_cv_fr_clean_mvq.tar"),
              jobs.submit(load_files, pool, yodas, "YODAS s00-s03"),
              jobs.submit(load_files, pool, [(DRV / "ipa_v54_cache_600h.pt", ipa)], "IPA cache")]
        for f in fs: f.result()
    stop.set()
    assert assemble() == (62, 354772, 599.26), "corpus differs from the original run"
    assert sha(ipa) == IPA_SHA, "IPA cache differs from the original run"
    dst = FEATS / "v2_600h" / "ipa_v54_cache.pt"
    if dst.exists() or dst.is_symlink(): dst.unlink()
    dst.symlink_to(ipa)
    say("PREPARE OK")

if __name__ == "__main__": main()
