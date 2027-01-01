"""Stage 1: train the CTC encoder on prepared log-mel features and report word error rates.

  python train/train_encoder.py --data feats --train NAME [NAME:K ...] --dev DEV --test TEST --out runs/encoder ...

--data holds the sets made by prepare.py, stats.json and (made on the first run if missing) the word pieces
bpe256.model. --init-from continues from a model folder (the released tiny-eco, or the output of a later stage)
or from another run's last.pt; with a model folder its word pieces and feature statistics are used.
Writes last.pt (the averaged weights), ckpt.pt (to resume), results.json, and copies of stats.json and
bpe256.model, so the folder is all the next stage needs. train/README.md has the settings of the released model.
"""
import argparse
import copy
import hashlib
import json
import math
import queue
import random
import shutil
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_eco.augment import augment, edges
from tiny_eco.features import mel_from_u8
from tiny_eco.model import N_MELS, TinyEco, pair_mean
from common import load_start
from tiny_eco.muon import Muon, Pair, is_matrix
from tiny_eco.transfer import (
    apply_base_lr,
    build_optimizer_param_groups,
    extract_encoder_state,
    load_optimizer_state_compat,
    transfer_acoustic_weights,
)


TEACHER_DIMS = 256


class Split:
    def __init__(self, data_dir, name, teacher_layers=(), *, mask_teacher_padding=False, kd_format="u8", mvq_stages=16):
        self.index = json.loads((data_dir / f"{name}.index.json").read_text())
        self.mask_teacher_padding = mask_teacher_padding
        self.kd_format = kd_format
        # Features are stored as float16, or for the very large sets as one byte per value.
        self.compact = not (data_dir / f"{name}.mel.f16").exists()
        if self.compact:
            self.mel = np.memmap(data_dir / f"{name}.mel.u8", dtype=np.uint8, mode="r").reshape(-1, N_MELS)
        else:
            self.mel = np.memmap(data_dir / f"{name}.mel.f16", dtype=np.float16, mode="r").reshape(-1, N_MELS)
        # Teacher targets are optional: a set built without them simply takes no part in distillation.
        self.teach = None
        if teacher_layers:
            ext = "mvq" if kd_format == "mvq" else "u8"
            width = mvq_stages if kd_format == "mvq" else TEACHER_DIMS
            paths = [data_dir / f"{name}.t{layer}.{ext}" for layer in teacher_layers]
            if all(p.exists() for p in paths):
                self.teach = [np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, width) for p in paths]

    def rows(self, it):
        part = self.mel[it["off"] : it["off"] + it["n"]]
        return mel_from_u8(part) if self.compact else part

    def batch(self, items):
        n = max(it["n"] for it in items)
        x = np.zeros((len(items), n, N_MELS), np.float16)
        for i, it in enumerate(items):
            x[i, : it["n"]] = self.rows(it)
        return torch.from_numpy(x), torch.tensor([it["n"] for it in items])

    def teacher_rows(self, it):
        if self.teach is None or "tn" not in it:
            return None
        length = it["tn"]
        if self.mask_teacher_padding:
            # Our mel has 1 + samples // 160 frames. The Granite teacher stacks
            # pairs, then drops odd frames at two strides. This also fixes old indexes.
            length = min(length, it["n"] // 8)
        if length == 0:
            return None
        return [t[it["toff"] : it["toff"] + length] for t in self.teach]


class Mix:
    """Several prepared sets used as one. A spec is NAME or NAME:W. W is how often each clip of that set is
    used per pass: 3 repeats it three times, 0.3 uses a fresh random 30% of it on every pass."""

    def __init__(self, data_dir, specs, teacher_layers=(), *, mask_teacher_padding=False, kd_format="u8", mvq_stages=16):
        self.parts, self.index, self.weights, self.tagged = [], [], [], []
        self.layers = len(teacher_layers)
        self.kd_format = kd_format
        self.teach_width = mvq_stages if kd_format == "mvq" else TEACHER_DIMS
        self.teach_pad = 0 if kd_format == "mvq" else 128
        for spec in specs:
            name, _, weight = spec.partition(":")
            part = Split(data_dir, name, teacher_layers, mask_teacher_padding=mask_teacher_padding, kd_format=kd_format, mvq_stages=mvq_stages)
            items = [dict(it, src=len(self.parts)) for it in part.index]
            self.tagged.append(items)
            self.weights.append(float(weight or 1))
            self.parts.append(part)
        self.index = self.one_pass()

    def one_pass(self, rng=random):
        """The clips of one pass over the data, with each set's weight applied."""
        chosen = []
        for items, weight in zip(self.tagged, self.weights):
            whole, part = int(weight), weight - int(weight)
            chosen += items * whole
            if part > 0:
                chosen += rng.sample(items, int(round(part * len(items))))
        return chosen

    def batch(self, items):
        n = max(it["n"] for it in items)
        x = np.zeros((len(items), n, N_MELS), np.float16)
        for i, it in enumerate(items):
            x[i, : it["n"]] = self.parts[it["src"]].rows(it)
        return torch.from_numpy(x), torch.tensor([it["n"] for it in items])

    def teacher_batch(self, items):
        """Teacher targets for a batch: (B, frames, layers * teach_width) uint8 and the frame counts (0 = none)."""
        rows = [self.parts[it["src"]].teacher_rows(it) for it in items]
        longest = max((len(r[0]) for r in rows if r is not None), default=1)
        t = np.full((len(items), longest, self.layers * self.teach_width), self.teach_pad, np.uint8)
        tn = np.zeros(len(items), np.int64)
        for i, r in enumerate(rows):
            if r is not None:
                tn[i] = len(r[0])
                t[i, : tn[i]] = np.concatenate(r, axis=1)
        return torch.from_numpy(t), torch.from_numpy(tn)


def length_batches(index, max_frames, shuffle, rng=random):
    order = sorted(index, key=lambda it: it["n"] * (rng.uniform(0.95, 1.05) if shuffle else 1.0))
    batches, cur, longest = [], [], 0
    for it in order:
        longest = max(longest, it["n"])
        if cur and longest * (len(cur) + 1) > max_frames:
            batches.append(cur)
            cur, longest = [], it["n"]
        cur.append(it)
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def train_stream(split, sp, max_frames, prefetch=12, threads=4, teacher=False, order_seed=None, skip_batches=0):
    def batches(rng):
        while True:
            yield from length_batches(split.one_pass(rng), max_frames, shuffle=True, rng=rng)

    def read(items):
        x, n = split.batch(items)
        has_label = [not bool(it.get("unlabeled", False)) and (it.get("text") is not None) for it in items]
        tokens = [sp.encode(it["text"]) if hl and it["text"] else [] for it, hl in zip(items, has_label)]
        return (x, n, tokens, has_label) + (split.teacher_batch(items) if teacher else ())

    if order_seed is not None:
        # Paired runs consume identical batches even when worker completion order differs.
        # On exact resume, skip already-consumed batch plans BEFORE reading any audio or filling prefetch.
        order = batches(random.Random(order_seed))
        for _ in range(max(0, int(skip_batches))):
            next(order)
        with ThreadPoolExecutor(max_workers=threads) as executor:
            pending = deque(executor.submit(read, next(order)) for _ in range(prefetch))
            while True:
                batch = pending.popleft().result()
                pending.append(executor.submit(read, next(order)))
                yield batch

    q, plan = queue.Queue(prefetch), queue.Queue(4 * threads)

    def planner():
        for items in batches(random):
            plan.put(items)

    def fill():
        while True:
            q.put(read(plan.get()))

    threading.Thread(target=planner, daemon=True).start()
    for _ in range(threads):
        threading.Thread(target=fill, daemon=True).start()
    while True:
        yield q.get()


def spec_augment(x, lengths, freq_masks=2, freq_width=27, time_masks=10, time_ratio=0.05):
    b, t, m = x.shape
    dev = x.device
    keep = torch.ones(b, t, m, dtype=torch.bool, device=dev)
    bins = torch.arange(m, device=dev)[None, :]
    for _ in range(freq_masks):
        width = torch.randint(0, freq_width + 1, (b, 1), device=dev)
        start = (torch.rand(b, 1, device=dev) * (m - width)).long()
        keep &= ~((bins >= start) & (bins < start + width))[:, None, :]
    frames = torch.arange(t, device=dev)[None, :]
    for _ in range(time_masks):
        width = (torch.rand(b, 1, device=dev) * time_ratio * lengths[:, None]).long()
        start = (torch.rand(b, 1, device=dev) * (lengths[:, None] - width)).long()
        keep &= ~((frames >= start) & (frames < start + width))[:, :, None]
    return x * keep


def normalise(x, lengths, mean, std):
    x = (x.float() - mean) / std
    valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
    return x * valid[:, :, None]


def short_turn_loss(model, split, sp, mean, std, seed):
    # Draw real, unpadded recordings from the supplemental training set. The draw
    # depends on the global step so a resumed job uses the same clips at that step.
    items = random.Random(seed).sample(split.index, min(64, len(split.index)))
    x, lengths = split.batch(items)
    device = mean.device
    x, lengths = x.to(device), lengths.to(device)
    tokens = [sp.encode(it["text"]) for it in items]
    target_lengths = torch.tensor([len(ids) for ids in tokens])
    targets = torch.tensor([t for ids in tokens for t in ids], device=device, dtype=torch.long)
    # Keep gradients, but use the decode path. A batch of only very short clips
    # should not update the running BatchNorm mean and variance of the main mix.
    training = model.training
    model.eval()
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(normalise(x, lengths, mean, std), lengths)
    finally:
        model.train(training)
    logp = logits.float().log_softmax(-1).transpose(0, 1)
    out_len = model.output_lengths(lengths).cpu()
    if logp.device.type == "mps":
        return F.ctc_loss(logp.cpu(), targets.cpu(), out_len, target_lengths, blank=0).to(logp.device)
    return F.ctc_loss(logp, targets, out_len, target_lengths, blank=0)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(model, split, sp, mean, std, device, max_frames=120000, examples=0, chunk=None):
    model.eval()
    errors = words = 0
    shown = []
    for items in length_batches(split.index, max_frames, shuffle=False):
        x, n = split.batch(items)
        x, n = x.to(device), n.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(normalise(x, n, mean, std), n, chunk=chunk)
        best = logits.argmax(-1).cpu()
        out_len = model.output_lengths(n).cpu()
        for i, it in enumerate(items):
            ids = torch.unique_consecutive(best[i, : out_len[i]])
            hyp = sp.decode([t for t in ids.tolist() if t != 0])
            ref = it["text"].split()
            errors += edit_distance(ref, hyp.split())
            words += len(ref)
            if len(shown) < examples:
                shown.append((it["text"], hyp))
    return 100.0 * errors / words, shown


# Options that do not change what is learned at a given step. Everything else must match on --resume.
RUN_ONLY = {
    "data", "out", "dev", "test", "show_dev_examples", "minutes", "steps", "stop_at", "eval_every", "eval_chunk", "device",
    "loader_threads", "resume", "init_from", "transfer_from", "allow_schedule_change", "max_unsupervised_batches",
    # compared by content (file hashes) or under another name
    "train", "tokenizer", "tokenizer_file", "ipa_cache", "ipa_vocab", "mvq_codebooks",
}
# Options without effect while their switch is off.
NEEDS = {
    "kd": ("kd_format", "kd_layers", "kd_taps", "mask_teacher_padding"),
    "augment": ("augment_strength", "tempo_prob", "tempo_mode", "band_limit", "gain_range", "noise"),
    "streaming": ("chunks",),
}
SCHEDULE = ("lr", "warmup")
MAX_EMPTY_BATCHES = 50


def resume_options(args) -> dict:
    """Every option that changes the updates: the model, optimizer, data order, augmentation and losses."""
    off = {k for switch, names in NEEDS.items() if not getattr(args, switch) for k in names}
    return {k: v for k, v in sorted(vars(args).items()) if k not in RUN_ONLY and k not in off}


def check_resume(state: dict, current: dict, defaults, *, allow_schedule_change: bool = False) -> list[str]:
    """Refuse an incompatible checkpoint. Returns why the continuation would not be exact (empty: it is).

    Older checkpoints lack some fingerprints: their recorded `args` are then compared, seed included. An option that
    was never recorded must have its default value. A file hash that was never recorded is reported.
    """
    saved = state.get("resume_fingerprints") or {}
    saved_args = dict(state.get("args") or {})
    saved_args.update({k: state[k] for k in ("seed", "batch_frames", "ordered_batches") if k in state})
    train = state.get("train_specs") or saved_args.get("train")
    inexact = []

    def refuse(key, cur, old):
        raise ValueError(f"Cannot --resume: mismatch on '{key}' (current={cur!r} vs saved={old!r}). "
                         "Use --init-from to warm-start on a new corpus, tokenizer, stats, or schedule.")

    if not saved:
        inexact.append("legacy checkpoint without resume_fingerprints")
    for key, cur in current.items():
        if key == "options":
            continue
        if key in saved:
            if saved[key] != cur:
                refuse(key, cur, saved[key])
        elif key == "train_specs" and train is not None:
            if list(train) != list(cur):
                refuse(key, cur, train)
        elif cur is not None and key not in current["options"]:
            inexact.append(f"{key} was not recorded")
    known = {**saved_args, **{k: saved[k] for k in ("seed", "batch_frames", "ordered_batches") if k in saved}, **saved.get("options", {})}
    for key, cur in current["options"].items():
        old = known.get(key, defaults(key))
        if old == cur:
            continue
        if key in SCHEDULE and allow_schedule_change:
            inexact.append(f"--{key.replace('_', '-')} changed from {old} to {cur}")
            continue
        refuse(key, cur, old if key in known else f"{old} (default, not recorded)")
    return inexact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", nargs="+", default=["train-clean-100"], help="set names; NAME:K repeats a set")
    ap.add_argument("--short-turns", help="extra CTC loss on 64 real short turns every 32 steps, from this prepared set")
    ap.add_argument("--dev", nargs="+", default=["dev-clean", "dev-other"])
    ap.add_argument("--test", nargs="*", default=[], help="FORBIDDEN in routine training; use train/eval_sealed.py")
    ap.add_argument("--show-dev-examples", type=int, default=0, help="debug only: number of dev examples to log (default 0: no reference text in logs)")
    ap.add_argument("--tokenizer", help="explicit SentencePiece .model path (BPE or Unigram)")
    ap.add_argument("--minutes", type=float, required=True, help="training time budget")
    ap.add_argument("--arch", choices=["classic", "u5", "cisaille"], default="classic", help="encoder architecture")
    ap.add_argument("--ipa-weight", type=float, default=0.0, help="training-only auxiliary French IPA CTC weight (0 = off, 0 bytes at export)")
    ap.add_argument("--ipa-cache", type=str, default=None, help="optional precomputed IPA cache .pt ({vocab_size, symbols, map: text->bytes})")
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--factor", type=int, default=8)
    ap.add_argument("--squeeze", type=int, nargs=2)
    ap.add_argument("--full-rate-middle", action="store_true", help="keep the middle skip and process its blocks at full frame rate")
    ap.add_argument("--kernel", type=int, default=9, help="depthwise conv kernel size")
    ap.add_argument("--inter", type=int, nargs="+", help="layers whose input also feeds the CTC head")
    ap.add_argument("--selfcond", action="store_true", help="feed each intermediate guess back into the model")
    ap.add_argument("--inter-weight", type=float, default=0.3)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--batch-frames", type=int, default=80000)
    ap.add_argument("--loader-threads", type=int, default=4, help="threads reading training batches; raise it when the data is larger than memory")
    ap.add_argument("--ordered-batches", action="store_true", help="load in parallel and deliver batches in seeded order")
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--warmup", type=int, default=3000)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--kd", type=float, default=0.0, help="weight of the teacher feature loss (0 = off)")
    ap.add_argument("--kd-format", choices=["u8", "mvq"], default="u8", help="KD storage format: PCA-u8 or 16x-compressed RVQ-16 mvq")
    ap.add_argument("--mvq-codebooks", type=str, default=None, help="Path to mvq_codebooks.npz (default: <data>/mvq_codebooks.npz)")
    ap.add_argument("--kd-layers", type=int, nargs="+", default=[8, 16], help="teacher layers stored with the data")
    ap.add_argument("--kd-taps", type=int, nargs="+", default=[7, 11], help="our layers whose outputs copy them")
    ap.add_argument("--mask-teacher-padding", action="store_true",
                    help="ignore trailing padded frames in existing Granite 80 ms teacher features")
    ap.add_argument("--muon", action="store_true", help="train the weight matrices with Muon instead of AdamW")
    ap.add_argument("--clip", type=float, default=2.0, help="gradient norm limit")
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--time-masks", type=int, default=10)
    ap.add_argument("--freq-masks", type=int, default=2)
    ap.add_argument("--branch-scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, help="fixed number of steps instead of a time budget")
    ap.add_argument("--stop-at", type=int, help="end early at this step, keeping the schedule of the full run")
    ap.add_argument("--resume", help="exact checkpoint (ckpt.pt) continuation (same corpus & schedule)")
    ap.add_argument("--allow-schedule-change", action="store_true",
                    help="explicitly allow changing --steps on --resume (normally forbidden to prevent cosine LR jumps)")
    ap.add_argument("--cr", type=float, default=0.0, help="weight of the CR-CTC consistency loss (0 = off)")
    ap.add_argument("--time-ratio", type=float, default=0.05, help="largest time mask as a share of the clip")
    ap.add_argument("--augment", action="store_true", help="tempo, reverb, noise and microphone changes on the fly")
    ap.add_argument("--augment-strength", type=float, default=1.0, help="scales how often echo and noise are added")
    ap.add_argument("--tempo-prob", type=float, default=0.6)
    ap.add_argument("--tempo-mode", default="linear", choices=["linear", "bicubic"])
    ap.add_argument("--band-limit", type=float, default=0.0, help="how often a clip is made telephone-like")
    ap.add_argument("--gain-range", type=float, nargs=2, default=[-1.5, 1.5], help="loudness range, natural-log units")
    ap.add_argument("--edges", type=float, default=0.0,
                    help="how often clip edges are cut tight or padded with silence (1.0 = about 60%% of clips per side)")
    ap.add_argument("--share", help="weight sharing pattern, for example 0000111122223333")
    ap.add_argument("--ff-mult", type=float, default=4.0)
    ap.add_argument("--noise", default="noise", help="name of a noise bank in the data folder, used if it exists")
    ap.add_argument("--init-from", help="start from a model folder or a last.pt file (same vocab fine-tuning)")
    ap.add_argument("--transfer-from", help="transfer compatible acoustic weights only (resets CTC head, keeps FR stats/tokenizer)")
    ap.add_argument("--lr-mode", choices=["uniform", "differentiated"], default="uniform", help="uniform or layerwise LR multipliers")
    ap.add_argument("--streaming", action="store_true", help="causal convolutions and random chunked attention")
    ap.add_argument("--chunks", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12], help="chunk sizes in 80 ms frames")
    ap.add_argument("--eval-chunk", type=int, default=4, help="chunk size for the streaming score")
    ap.add_argument("--hard-cuts", action="store_true", help="on every second update, clips start or end in the middle of running speech (needs rapidfuzz)")
    ap.add_argument("--join-clips", action="store_true", help="on every fifth update, the clips of a batch are joined into long ones")
    ap.add_argument("--max-unsupervised-batches", type=int, default=500,
                    help="stop after this many batches in a row without one usable transcript, when the corpus has transcripts (0 = never)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="compute device")
    args = ap.parse_args()
    if args.arch in ("u5", "cisaille"):
        if args.factor != 4:
            print(f"[v2] enforcing --factor 4 for {args.arch} (was {args.factor})", flush=True)
            args.factor = 4
        if args.kd and len(args.kd_layers) != 2:
            raise SystemExit(f"{args.arch} requires exactly 2 --kd-layers (got {args.kd_layers})")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    assert not (args.kd and args.cr), "distillation and the consistency loss are not combined"
    if sum(bool(x) for x in (args.init_from, args.transfer_from, args.resume)) > 1:
        raise SystemExit("--init-from, --transfer-from, and --resume are mutually exclusive")
    if args.test:
        raise SystemExit("Routine training must never evaluate sealed test splits; run train/eval_sealed.py on a frozen milestone instead.")
    start_from = None
    if args.init_from and Path(args.init_from).is_dir():
        # A model folder brings its own word pieces and feature statistics: the weights only fit those.
        start_from = load_start(args.init_from)
        target_sp_name = Path(start_from["pieces"]).name
        shutil.copyfile(start_from["pieces"], data / target_sp_name)
        (data / "stats.json").write_text(json.dumps({"mean": start_from["mean"].tolist(), "std": start_from["std"].tolist()}))
    mvq_stages = 16
    cb_path = Path(args.mvq_codebooks or (data / "mvq_codebooks.npz"))
    if args.kd and args.kd_format == "mvq":
        if not cb_path.is_file():
            raise SystemExit(f"MVQ codebooks not found: {cb_path}")
        mvq_stages = int(np.load(cb_path)["stages"])
    train = Mix(
        data, args.train, args.kd_layers if args.kd else (),
        mask_teacher_padding=args.mask_teacher_padding, kd_format=args.kd_format, mvq_stages=mvq_stages,
    )
    has_transcripts = any(it.get("text") is not None and not it.get("unlabeled") for items in train.tagged for it in items)
    if not has_transcripts and not (args.kd and any(part.teach is not None for part in train.parts)):
        raise SystemExit("Nothing to learn from: the training sets have neither transcripts nor teacher targets in use.")
    if args.tokenizer:
        sp_path = Path(args.tokenizer)
        if not sp_path.is_file():
            raise SystemExit(f"Tokenizer file not found: {sp_path}")
        if start_from is not None:
            ckpt_sp = spm.SentencePieceProcessor(model_file=str(start_from["pieces"]))
            user_sp = spm.SentencePieceProcessor(model_file=str(sp_path))
            ckpt_pieces = [ckpt_sp.id_to_piece(i) for i in range(ckpt_sp.get_piece_size())]
            user_pieces = [user_sp.id_to_piece(i) for i in range(user_sp.get_piece_size())]
            if ckpt_pieces != user_pieces:
                raise SystemExit(
                    "Explicit --tokenizer does not match the token-to-ID mapping of --init-from checkpoint; "
                    "use --transfer-from to reset the CTC head for a new tokenizer."
                )
        elif args.init_from:
            # File-based --init-from (e.g. last.pt): verify companion tokenizer if recorded in checkpoint args.
            init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
            rec_tok = init_ckpt.get("args", {}).get("tokenizer_file")
            if rec_tok:
                cand = Path(args.init_from).parent / rec_tok
                if cand.is_file():
                    ckpt_sp = spm.SentencePieceProcessor(model_file=str(cand))
                    user_sp = spm.SentencePieceProcessor(model_file=str(sp_path))
                    if [ckpt_sp.id_to_piece(i) for i in range(ckpt_sp.get_piece_size())] != [
                        user_sp.id_to_piece(i) for i in range(user_sp.get_piece_size())
                    ]:
                        raise SystemExit(
                            "Explicit --tokenizer does not match --init-from checkpoint tokenizer; "
                            "use --transfer-from to reset the CTC head for a new tokenizer."
                        )
    elif start_from is not None:
        sp_path = data / Path(start_from["pieces"]).name
    else:
        sp_path = data / f"bpe{args.vocab}.model"
    if not sp_path.exists():
        texts = sorted({it["text"] for it in train.index})
        (data / "train_text.txt").write_text("\n".join(texts), encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(data / "train_text.txt"),
            model_prefix=str(data / f"bpe{args.vocab}"),
            vocab_size=args.vocab,
            model_type="bpe",
            character_coverage=1.0,
            normalization_rule_name="identity",
            pad_id=0,
            unk_id=1,
            bos_id=-1,
            eos_id=-1,
        )
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    if sp.get_piece_size() != args.vocab:
        raise SystemExit(f"Tokenizer vocab size ({sp.get_piece_size()}) does not match --vocab ({args.vocab})")
    args.tokenizer_file = sp_path.name
    short_turns = Split(data, args.short_turns) if args.short_turns else None
    if short_turns is not None:
        if not short_turns.index:
            raise ValueError("short-turn training set is empty")
        if args.factor != 4 or any(not 0 < it["n"] < 50 for it in short_turns.index):
            raise ValueError("--short-turns expects clips below 50 mel frames and a factor-4 encoder")
        for it in short_turns.index:
            ids = sp.encode(it["text"])
            need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
            if not ids or sp.unk_id() in ids or need > (it["n"] + 3) // 4:
                raise ValueError(f"short-turn training label does not fit clip {it['id']}")
        print(f"extra short-turn loss on {len(short_turns.index)} training clips", flush=True)

    stats = json.loads((data / "stats.json").read_text())
    shutil.copyfile(data / "stats.json", out / "stats.json")
    if sp_path.resolve() != (out / sp_path.name).resolve():
        shutil.copyfile(sp_path, out / sp_path.name)
    mean = torch.tensor(stats["mean"], device=device, dtype=torch.float32)
    std = torch.tensor(stats["std"], device=device, dtype=torch.float32)

    ipa_vocab = 0
    encode_ipa_text = None
    if args.ipa_weight > 0:
        if args.ipa_cache:
            ipa_cache_obj = torch.load(args.ipa_cache, map_location="cpu", weights_only=False)
            ipa_vocab = int(ipa_cache_obj["vocab_size"])
            ipa_map = ipa_cache_obj["map"]
            def encode_ipa_text(txt):
                b = ipa_map.get(txt)
                return list(b) if b else []
            hits = sum(1 for it in train.index if it["text"] in ipa_map)
            print(f"loaded IPA cache {args.ipa_cache} (vocab={ipa_vocab}, entries={len(ipa_map):,}, train_hits={100*hits/max(1,len(train.index)):.2f}%)", flush=True)
        else:
            from tiny_eco.ipa_fr import IPA_VOCAB_SIZE, text_to_ipa_ids
            ipa_vocab = IPA_VOCAB_SIZE
            encode_ipa_text = text_to_ipa_ids
    args.ipa_vocab = ipa_vocab
    if args.arch in ("u5", "cisaille"):
        from tiny_eco.model_v2 import build_v2_encoder
        model = build_v2_encoder(
            args.arch, vocab=args.vocab, dropout=args.dropout, branch_scale=args.branch_scale,
            causal=args.streaming, ipa_vocab=ipa_vocab,
        ).to(device)
    else:
        model = TinyEco(
            args.vocab, args.d, args.layers, args.factor, k=args.kernel, squeeze=args.squeeze, inter=args.inter,
            dropout=args.dropout, branch_scale=args.branch_scale, causal=args.streaming,
            share=args.share, ff_mult=args.ff_mult, selfcond=args.selfcond,
            full_rate_middle=args.full_rate_middle, ipa_vocab=ipa_vocab,
        ).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    params = sum(p.numel() for p in model.parameters())
    print(f"parameters {params / 1e6:.2f}M  device {device}  train hours {sum(i['n'] for i in train.index) / 360000:.1f}", flush=True)

    kd_heads, kd_weight, mvq_dec = None, None, None
    pool_for_teacher = False
    if args.kd:
        if args.arch == "classic":
            # The teacher has 80 ms frames. Our layers have them in the squeezed middle of a 40 ms model, and
            # outside the squeezed middle of an 80 ms model.
            inside = [bool(args.squeeze and args.squeeze[0] <= t < args.squeeze[1]) for t in args.kd_taps]
            pool_for_teacher = args.full_rate_middle and args.factor == 4
            factors = [args.factor * (2 if reduced and not args.full_rate_middle else 1) for reduced in inside]
            if not pool_for_teacher and any(factor != 8 for factor in factors):
                raise ValueError("the copied layers must align with the teacher's 80 ms frames")
            tap_dims = [args.d for _ in args.kd_taps]
        else:
            # U5 and Cisaille expose two native 80 ms taps directly.
            tap_dims = list(model.tap_dims)
        with_teacher = sum(it["n"] for it in train.index if train.parts[it["src"]].teach is not None and "tn" in it)
        print(f"teacher targets ({args.kd_format}) for {100 * with_teacher / sum(it['n'] for it in train.index):.1f}% of the training audio", flush=True)
        kd_heads = torch.nn.ModuleList(torch.nn.Linear(td, TEACHER_DIMS) for td in tap_dims).to(device)
        if args.kd_format == "mvq":
            from tiny_eco.mvq_kd import MVQDecoder
            mvq_dec = MVQDecoder(cb_path, layers=tuple(args.kd_layers)).to(device)
            # MVQ codebooks are already stored in kd_weight-scaled space!
            kd_weight = torch.ones((len(args.kd_layers), TEACHER_DIMS), device=device, dtype=torch.float32)
        else:
            pca = np.load(data / "teacher_pca.npz")
            # Weight each stored direction by how much the teacher varies along it, so distances mean what they
            # meant in the teacher's own space.
            scales = [torch.from_numpy(pca[f"scale{layer}"]).float() for layer in args.kd_layers]
            kd_weight = torch.stack([sc / sc.pow(2).mean().sqrt() for sc in scales]).to(device)
    named = list(model.named_parameters())
    matrix_named = [(n, p) for n, p in named if args.muon and is_matrix(n, p)]
    matrices = [p for _, p in matrix_named]
    chosen = {id(p) for p in matrices}
    adam_groups = build_optimizer_param_groups(
        model,
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        lr_mode=args.lr_mode,
        exclude_param_ids=chosen,
    )
    opt = torch.optim.AdamW(adam_groups, lr=args.lr, betas=(0.9, 0.98))
    # The teacher heads get an optimizer of their own, so a run without them can be continued with them.
    # Under differentiated LR transfer, give fresh random kd_heads the same 3.0x multiplier as the fresh CTC head.
    kd_mult = 3.0 if args.lr_mode == "differentiated" else 1.0
    kd_opt = (
        torch.optim.AdamW([{"params": list(kd_heads.parameters()), "lr": args.lr * kd_mult, "lr_mult": kd_mult, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98))
        if args.kd else None
    )
    if matrix_named:
        from tiny_eco.transfer import layerwise_lr_multiplier
        muon_buckets: dict[float, list[torch.nn.Parameter]] = {}
        for n, p in matrix_named:
            mult = layerwise_lr_multiplier(n, mode=args.lr_mode)
            muon_buckets.setdefault(mult, []).append(p)
        muon_groups = [
            {"params": ps, "lr": args.lr * mult, "lr_mult": mult, "weight_decay": args.weight_decay}
            for mult, ps in sorted(muon_buckets.items())
        ]
        opt = Pair(opt, Muon(muon_groups, lr=args.lr, weight_decay=args.weight_decay))
        print(f"Muon on {len(matrices)} matrices ({sum(p.numel() for p in matrices) / 1e6:.2f}M parameters)", flush=True)

    bank = None
    if args.augment and (data / f"{args.noise}.mel.f16").exists():
        raw = np.memmap(data / f"{args.noise}.mel.f16", dtype=np.float16, mode="r").reshape(-1, N_MELS)
        bank = torch.exp(torch.from_numpy(np.array(raw)).float().to(device))
        print(f"noise bank {len(bank) / 360000:.1f} hours", flush=True)

    def ctc(logits, out_len, targets, target_len):
        logp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        if logp.device.type == "mps":
            return F.ctc_loss(logp.cpu(), targets.cpu(), out_len, target_len, blank=0, zero_infinity=True).to(logp.device)
        return F.ctc_loss(logp, targets, out_len, target_len, blank=0, zero_infinity=True)

    def _lr_for_step(s: int, tot: int | None) -> float:
        if tot is None or s < args.warmup:
            return args.lr * min(1.0, s / max(1, args.warmup))
        progress = (s - args.warmup) / max(1, tot - args.warmup)
        return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))

    def _ctc_min_frames(seq: list[int]) -> int:
        return len(seq) + sum(1 for a, b in zip(seq, seq[1:]) if a == b)

    def _blank_nll(logits_sub: torch.Tensor, out_lens_sub: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits_sub.float(), dim=-1)
        valid_f = torch.arange(logp.shape[1], device=logp.device)[None, :] < out_lens_sub.to(logp.device)[:, None]
        return (-logp[:, :, 0] * valid_f).sum() / valid_f.sum().clamp_min(1)

    manifest_order_sha = [
        [spec, _sha256_file(data / f"{spec.partition(':')[0]}.index.json")]
        for spec in args.train
    ]
    kd_meta_path = (Path(cb_path) if args.kd_format == "mvq" else (data / "teacher_pca.npz")) if args.kd else None
    resume_fingerprints = {
        "seed": int(args.seed),
        "batch_frames": int(args.batch_frames),
        "ordered_batches": bool(args.ordered_batches),
        "train_specs": list(args.train),
        "manifest_order_sha256": manifest_order_sha,
        "tokenizer_sha256": _sha256_file(sp_path),
        "stats_sha256": _sha256_file(data / "stats.json"),
        "kd_format": args.kd_format if args.kd else None,
        "kd_meta_sha256": _sha256_file(kd_meta_path) if (kd_meta_path is not None and kd_meta_path.is_file()) else None,
        "ipa_cache_sha256": _sha256_file(args.ipa_cache) if (args.ipa_weight > 0 and args.ipa_cache) else None,
        "noise_sha256": _sha256_file(data / f"{args.noise}.mel.f16") if bank is not None else None,
        "short_turns_sha256": _sha256_file(data / f"{args.short_turns}.index.json") if args.short_turns else None,
        "options": resume_options(args),
    }

    budget = args.minutes * 60
    total_steps = args.steps
    log = []
    start = time.time()
    step = 0
    batches_consumed = 0
    updates_applied = 0
    running = 0.0
    kd_running = 0.0
    short_sum, short_count = 0.0, 0
    nonfinite_streak = 0
    nonfinite_total = 0
    empty_streak = empty_total = 0  # batches without any usable loss
    unsup_streak = unsup_longest = 0  # batches without a usable transcript (teacher-only batches included)
    loss_cov = {
        "clips_total": 0, "clips_labeled": 0, "clips_annotated_silence": 0, "clips_unlabeled": 0,
        "ctc_kept": 0, "inter_kept": 0,
        "ipa_labeled": 0, "ipa_decoded_hits": 0, "ipa_kept": 0,
        "kd_clips_valid": 0,
    }
    if args.transfer_from:
        src_state, _, src_sha = extract_encoder_state(Path(args.transfer_from))
        transfer_report = transfer_acoustic_weights(model, src_state, source_label=str(args.transfer_from), source_sha256=src_sha)
        ema.load_state_dict(model.state_dict())
        (out / "transfer_report.json").write_text(json.dumps(transfer_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("transferred acoustic weights", json.dumps(transfer_report), flush=True)
    if args.init_from:
        weights = start_from["encoder"].state_dict() if start_from else torch.load(args.init_from, map_location=device, weights_only=False)["model"]
        # Drop mismatched auxiliary IPA head on warm-start (e.g. changing ipa_vocab or stripping/adding IPA).
        model_sd = model.state_dict()
        filtered_weights = {
            k: v for k, v in weights.items()
            if not (k.startswith("ipa_head.") and (k not in model_sd or tuple(v.shape) != tuple(model_sd[k].shape)))
        }
        # Parts the old model did not have (such as self-conditioning or fresh IPA head) keep their fresh start.
        missing = model.load_state_dict(filtered_weights, strict=False)
        bad_missing = [k for k in missing.missing_keys if not (k.startswith("cond.") or k.startswith("ipa_head."))]
        bad_unexpected = [k for k in missing.unexpected_keys if not k.startswith("ipa_head.")]
        assert not bad_unexpected and not bad_missing, (bad_missing, bad_unexpected)
        ema.load_state_dict(model.state_dict())
        print(f"started from {args.init_from} (fresh optimizer & schedule)", flush=True)
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        inexact = check_resume(state, resume_fingerprints, ap.get_default, allow_schedule_change=args.allow_schedule_change)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        load_optimizer_state_compat(opt, state["opt"])
        step, total_steps, log, running = state["step"], state["total_steps"], state["log"], state["running"]
        batches_consumed = int(state.get("batches_consumed", step))
        updates_applied = int(state.get("updates_applied", step))
        kd_running = float(state.get("kd_running", 0.0))
        short_sum = float(state.get("short_sum", 0.0))
        short_count = int(state.get("short_count", 0))
        nonfinite_streak = int(state.get("nonfinite_streak", 0))
        nonfinite_total = int(state.get("nonfinite_total", 0))
        empty_streak, empty_total = int(state.get("empty_streak", 0)), int(state.get("empty_total", 0))
        unsup_streak, unsup_longest = int(state.get("unsup_streak", 0)), int(state.get("unsup_longest", 0))
        if "loss_cov" in state:
            loss_cov.update(state["loss_cov"])
        if kd_heads is not None and "kd_heads" in state:
            kd_heads.load_state_dict(state["kd_heads"])
            kd_opt.load_state_dict(state["kd_opt"])
            for g in kd_opt.param_groups:
                g["lr_mult"] = kd_mult
        if total_steps is None:
            total_steps = args.steps
        if args.steps and args.steps != total_steps:
            old_lr = _lr_for_step(step + 1, total_steps)
            new_lr = _lr_for_step(step + 1, args.steps)
            ratio = new_lr / max(1e-12, old_lr)
            if not args.allow_schedule_change:
                raise ValueError(
                    f"Refusing to stretch --steps from {total_steps} to {args.steps} on --resume at step {step} "
                    f"(LR would jump {ratio:.1f}x from {old_lr:.2e} to {new_lr:.2e}). "
                    "Use --init-from for a new corpus/schedule warm-start, or pass --allow-schedule-change explicitly."
                )
            print(f"[warn] run length changed from {total_steps} to {args.steps} steps (LR ratio {ratio:.2f}x)", flush=True)
            inexact.append(f"--steps changed from {total_steps} to {args.steps}")
            total_steps = args.steps
        rng_state = state.get("rng_state")
        if rng_state is not None:
            if rng_state.get("python") is not None:
                random.setstate(rng_state["python"])
            if rng_state.get("numpy") is not None:
                np.random.set_state(rng_state["numpy"])
            if rng_state.get("torch") is not None:
                torch.set_rng_state(rng_state["torch"].cpu())
            if device.type == "cuda" and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in rng_state["cuda"]])
            if device.type == "mps" and rng_state.get("mps") is not None:
                torch.mps.set_rng_state(rng_state["mps"].cpu())
            if device.type != "cpu" and rng_state.get(device.type) is None:
                inexact.append(f"no saved {device.type} random state")
        else:
            inexact.append("no saved rng_state: augmentation and dropout draws differ from an uninterrupted run")
        if not args.ordered_batches:
            inexact.append("without --ordered-batches the order of the clips is not reproducible")
        if args.hard_cuts and "hard_cuts" not in state:
            inexact.append("no saved state of --hard-cuts")
        for why in inexact:
            print(f"[warn] {why}", flush=True)
        print("resume mode: " + ("approximate" if inexact else "exact (same clips, order, random draws and settings)"), flush=True)
        print(f"resumed at step {step} of {total_steps} (skip_batches={batches_consumed if args.ordered_batches else 0}, updates_applied={updates_applied})", flush=True)
    stream = train_stream(
        train, sp, args.batch_frames, prefetch=max(12, 2 * args.loader_threads),
        threads=args.loader_threads, teacher=bool(args.kd),
        order_seed=args.seed if args.ordered_batches else None,
        skip_batches=batches_consumed if (args.resume and args.ordered_batches) else 0,
    )
    hard_cuts = None
    if args.hard_cuts:
        from tiny_eco.hard_cuts import HardCuts, move_teacher
        hard_cuts = HardCuts(sp, device)
        if args.resume and "hard_cuts" in state:
            hard_cuts.load_state(state["hard_cuts"])
        print(f"hard cuts on every {hard_cuts.period}. update: {hard_cuts.s}", flush=True)
    if args.join_clips:
        from tiny_eco.join_clips import SETTINGS as JOIN_SETTINGS, join
        print(f"joined clips on every {JOIN_SETTINGS['period']}. update: {JOIN_SETTINGS}", flush=True)
    probe_start, probe_step = None, step + 50

    def finished(s: int) -> bool:
        return (total_steps is not None and s >= total_steps) or (args.stop_at is not None and s >= args.stop_at)

    if finished(step):
        print(f"nothing left to train: step {step} already reaches the end of the run", flush=True)
        torch.save({"model": ema.state_dict(), "args": vars(args), "step": step}, out / "last.pt")
    # The end test and the checkpoint below are reached on every step, including those whose update is skipped.
    while not finished(step):
        step += 1
        if step == probe_step:
            probe_start = time.time()
        if total_steps is None and step == probe_step + 150:
            rate = 150 / (time.time() - probe_start)
            total_steps = max(step + 1, int(step + rate * (budget - (time.time() - start)) * 0.97))
            print(f"speed {rate:.2f} steps/s -> total steps {total_steps}", flush=True)
        lr = _lr_for_step(step, total_steps)
        apply_base_lr(opt, lr)
        if kd_opt:
            apply_base_lr(kd_opt, lr)

        x, n, tokens, has_label, *teach = next(stream)
        batches_consumed += 1
        x, n = x.to(device, non_blocking=True), n.to(device)
        join_ok, joined = None, False
        if args.join_clips and step % JOIN_SETTINGS["period"] == 0:
            # Before anything else: the clips of this batch become a few long clips.
            x, n, tokens, has_label, teach, join_ok, joined = join(x, n, tokens, has_label, teach)
        cut_front = None
        if hard_cuts is not None and step % hard_cuts.period == 0:
            # On the clean clip, before any other change: the averaged weights say where the words are.
            x, n, tokens, cut_front, was_cut = hard_cuts(ema, x, n, tokens, mean, std, normalise, long=joined)
            if step % 1000 == 0 or not hard_cuts.reported:
                print(hard_cuts.report(step), flush=True)
        target_len = torch.tensor([len(t) for t in tokens])
        targets = torch.tensor([t for seq in tokens for t in seq], device=device, dtype=torch.long)
        model.train()
        rate = 1.0
        if args.kd:
            if mvq_dec is not None:
                target = mvq_dec.decode_all(teach[0].to(device))
            else:
                target = (teach[0].to(device).float() - 128) / 32
            teach_ok = torch.arange(target.shape[1], device=device)[None, :] < teach[1].to(device)[:, None]
            if join_ok is not None:  # between joined clips there are frames the teacher never saw
                teach_ok = teach_ok & join_ok.to(device)
            if cut_front is not None:
                target, teach_ok = move_teacher(target, teach_ok, n, cut_front, was_cut)
        if args.edges > 0:
            # Before the other changes, so that silence is found in the clean clip and noise covers the new edges.
            x, n, moved = edges(x.float(), n, strength=args.edges)
            if args.kd:  # the teacher's 80 ms frames move with the clip
                source = torch.arange((int(n.max()) + 7) // 8 + 1, device=device)[None, :] - (moved // 8)[:, None]
                inside = (source >= 0) & (source < target.shape[1])
                source = source.clamp(0, target.shape[1] - 1)
                teach_ok = teach_ok.gather(1, source) & inside
                target = target.gather(1, source[:, :, None].expand(-1, -1, target.shape[2]))
        if args.augment:
            x, n, rate = augment(
                x, n, bank, args.augment_strength, tempo_prob=args.tempo_prob, tempo_mode=args.tempo_mode,
                band_prob=args.band_limit, gain_low=args.gain_range[0], gain_high=args.gain_range[1],
                return_rate=True,
            )
        views = 2 if args.cr > 0 else 1
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            base = normalise(x, n, mean, std)
            feats = torch.cat(
                [spec_augment(base, n, freq_masks=args.freq_masks, time_masks=args.time_masks, time_ratio=args.time_ratio) for _ in range(views)]
            )
            chunk = random.choice(args.chunks) if args.streaming and random.random() < 0.5 else None
            ipa_logits = None
            if args.kd:
                res = model(feats, n.repeat(views), chunk=chunk, taps=args.kd_taps)
                if len(res) == 4:
                    logits, inter, tapped, ipa_logits = res
                else:
                    logits, inter, tapped = res
                if pool_for_teacher:
                    # Project the full-rate hidden states onto the existing 80 ms teacher time grid.
                    valid = torch.arange(tapped[0].size(1), device=device)[None, :] < model.output_lengths(n)[:, None]
                    tapped = [pair_mean(t, valid) for t in tapped]
                guesses = [head(t).float() for head, t in zip(kd_heads, tapped)]
            else:
                res = model(feats, n.repeat(views), chunk=chunk)
                if len(res) == 3:
                    logits, inter, ipa_logits = res
                else:
                    logits, inter = res
        out_len = model.output_lengths(n).cpu()
        # Separate per-sample masks for (1) final CTC (+ annotated silence blank NLL), (2) intermediate CTC,
        # (3) auxiliary IPA CTC, and (4) teacher KD.
        # Strictly distinguishes:
        #   - unlabeled (has_label=False): ZERO CTC, ZERO inter-CTC, ZERO IPA, ZERO silence-blank; KD-only!
        #   - annotated silence (has_label=True, target_len==0): blank-emission NLL on CTC/inter heads!
        #   - transcribed (has_label=True, target_len>0): standard CTC / inter-CTC / IPA CTC!
        # Crucially, `loss` starts as None (NOT `logits.sum() * 0.0`) so inactive CTC/IPA heads have p.grad=None
        # on pure KD-only batches and experience ZERO AdamW momentum or weight-decay drift!
        has_label_1 = torch.tensor(has_label, dtype=torch.bool)
        has_text_1 = has_label_1 & (target_len > 0)
        ann_sil_1 = has_label_1 & (target_len == 0)
        ctc_min_frames_1 = torch.tensor([_ctc_min_frames(seq) for seq in tokens], dtype=torch.long)
        final_ctc_mask_1 = has_text_1 & (ctc_min_frames_1 <= out_len)
        inter_ctc_mask_1 = has_text_1 & (ctc_min_frames_1 <= out_len)

        loss_cov["clips_total"] += len(tokens)
        loss_cov["clips_labeled"] += int(has_text_1.sum().item())
        loss_cov["clips_annotated_silence"] += int(ann_sil_1.sum().item())
        loss_cov["clips_unlabeled"] += int((~has_label_1).sum().item())
        loss_cov["ctc_kept"] += int(final_ctc_mask_1.sum().item())
        loss_cov["inter_kept"] += int(inter_ctc_mask_1.sum().item()) if inter else 0

        loss = None
        has_ctc_loss = False
        sup_parts_final = []
        sup_parts_inter = []
        if final_ctc_mask_1.any():
            kept_ctc = [seq for seq, ok in zip(tokens, final_ctc_mask_1.tolist()) if ok]
            fmask = final_ctc_mask_1.repeat(views)
            f_tgts = torch.tensor([t for seq in kept_ctc for t in seq] * views, device=device, dtype=torch.long)
            f_tlen = torch.tensor([len(seq) for seq in kept_ctc] * views, dtype=torch.long)
            sup_parts_final.append((int(fmask.sum().item()), ctc(logits[fmask.to(device)], out_len.repeat(views)[fmask], f_tgts, f_tlen)))
            if inter and inter_ctc_mask_1.any():
                kept_inter = [seq for seq, ok in zip(tokens, inter_ctc_mask_1.tolist()) if ok]
                imask = inter_ctc_mask_1.repeat(views)
                i_tgts = torch.tensor([t for seq in kept_inter for t in seq] * views, device=device, dtype=torch.long)
                i_tlen = torch.tensor([len(seq) for seq in kept_inter] * views, dtype=torch.long)
                imask_dev = imask.to(device)
                i_out = out_len.repeat(views)[imask]
                sup_parts_inter.append((int(imask.sum().item()), sum(ctc(z[imask_dev], i_out, i_tgts, i_tlen) for z in inter) / len(inter)))
        if ann_sil_1.any():
            smask = ann_sil_1.repeat(views)
            smask_dev = smask.to(device)
            s_out = out_len.repeat(views)[smask]
            sup_parts_final.append((int(smask.sum().item()), _blank_nll(logits[smask_dev], s_out)))
            if inter:
                sup_parts_inter.append((int(smask.sum().item()), sum(_blank_nll(z[smask_dev], s_out) for z in inter) / len(inter)))
        if sup_parts_final:
            tot_w = sum(w for w, _ in sup_parts_final)
            final_sup = sum((w / tot_w) * v for w, v in sup_parts_final)
            if sup_parts_inter:
                tot_wi = sum(w for w, _ in sup_parts_inter)
                inter_sup = sum((w / tot_wi) * v for w, v in sup_parts_inter)
                sup_loss = (1 - args.inter_weight) * final_sup + args.inter_weight * inter_sup
            else:
                sup_loss = final_sup
            loss = sup_loss
            has_ctc_loss = True
        if ipa_logits is not None and args.ipa_weight > 0:
            ipa_seqs = [encode_ipa_text(sp.decode(seq)) if (hl and len(seq) > 0) else [] for seq, hl in zip(tokens, has_label)]
            # Exact CTC minimum frame requirement: len(seq) + adjacent identical symbol transitions
            ipa_min_frames = torch.tensor([_ctc_min_frames(s) for s in ipa_seqs], dtype=torch.long)
            ipa_out_len = out_len
            ipa_mask_1 = has_text_1 & (ipa_min_frames > 0) & (ipa_min_frames <= ipa_out_len)
            loss_cov["ipa_labeled"] += int(has_text_1.sum().item())
            loss_cov["ipa_decoded_hits"] += int((has_text_1 & (ipa_min_frames > 0)).sum().item())
            loss_cov["ipa_kept"] += int(ipa_mask_1.sum().item())
            if ipa_mask_1.any():
                kept_seqs = [s for s, ok in zip(ipa_seqs, ipa_mask_1.tolist()) if ok]
                ok_mask = ipa_mask_1.repeat(views)
                ipa_tgts = torch.tensor([tok for s in kept_seqs for tok in s] * views, device=device, dtype=torch.long)
                ipa_tlen = torch.tensor([len(s) for s in kept_seqs] * views, dtype=torch.long)
                ipa_loss = ctc(ipa_logits[ok_mask.to(device)], ipa_out_len.repeat(views)[ok_mask], ipa_tgts, ipa_tlen)
                loss = (args.ipa_weight * ipa_loss) if loss is None else (loss + args.ipa_weight * ipa_loss)
        ctc_only = loss.item() if has_ctc_loss else None
        if args.kd:
            if rate != 1.0:
                frames = max(1, int(round(target.shape[1] / rate)))
                target = F.interpolate(target.transpose(1, 2), size=frames, mode="linear", align_corners=False).transpose(1, 2)
                teach_ok = F.interpolate(teach_ok[:, None].float(), size=frames, mode="nearest")[:, 0] > 0.5
            frames = min(target.shape[1], guesses[0].shape[1])
            ours = (out_len.to(device) + 1) // 2 if args.factor == 4 else out_len.to(device)
            valid = teach_ok[:, :frames] & (torch.arange(frames, device=device)[None, :] < ours[:, None])
            loss_cov["kd_clips_valid"] += int(valid.any(dim=1).sum().item())
            if valid.any():
                kd_loss = 0.0
                for k, guess in enumerate(guesses):
                    want = target[:, :frames, k * TEACHER_DIMS : (k + 1) * TEACHER_DIMS] * kd_weight[k]
                    got = guess[:, :frames]
                    distance = (got - want).abs().mean(-1) + 1 - F.cosine_similarity(got, want, dim=-1)
                    kd_loss = kd_loss + (distance * valid).sum() / valid.sum().clamp_min(1) / len(guesses)
                loss = (args.kd * kd_loss) if loss is None else (loss + args.kd * kd_loss)
                kd_running = kd_loss.item() if kd_running == 0.0 else 0.98 * kd_running + 0.02 * kd_loss.item()
        unsup_streak = 0 if has_ctc_loss else unsup_streak + 1
        unsup_longest = max(unsup_longest, unsup_streak)
        if has_transcripts and 0 < args.max_unsupervised_batches <= unsup_streak:
            raise SystemExit(f"Aborting at step {step}: {unsup_streak} batches in a row without a usable transcript, although the corpus has some")
        empty_streak = empty_streak + 1 if loss is None else 0
        if loss is None:
            empty_total += 1
            print(f"[warn] step {step}: batch has zero valid CTC/IPA/KD samples; skipping update (streak={empty_streak})", flush=True)
            if empty_streak >= MAX_EMPTY_BATCHES:
                raise SystemExit(f"Aborting: {empty_streak} batches in a row without any usable loss at step {step}")
        if loss is not None and views == 2:
            b = x.shape[0]
            logp = F.log_softmax(logits.float(), dim=-1)
            a, c = logp[:b], logp[b:]
            kl = F.kl_div(a, c.detach(), reduction="none", log_target=True).sum(-1)
            kl = kl + F.kl_div(c, a.detach(), reduction="none", log_target=True).sum(-1)
            valid = torch.arange(logits.shape[1], device=device)[None, :] < out_len.to(device)[:, None]
            loss = loss + args.cr * 0.5 * (kl * valid).sum() / valid.sum()
        if loss is not None and short_turns is not None and step % 32 == 0:
            short_loss = short_turn_loss(model, short_turns, sp, mean, std, args.seed + step)
            loss = loss + 0.5 * short_loss
            short_sum += short_loss.detach().item()
            short_count += 1
        opt.zero_grad(set_to_none=True)
        if kd_opt:
            kd_opt.zero_grad(set_to_none=True)
        applied = False
        if loss is not None:
            bad = None if torch.isfinite(loss) else f"loss ({loss.item()})"
            if bad is None:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                bad = None if torch.isfinite(grad_norm) else f"grad_norm ({grad_norm.item()})"
            if bad is not None:
                opt.zero_grad(set_to_none=True)
                if kd_opt:
                    kd_opt.zero_grad(set_to_none=True)
                nonfinite_streak += 1
                nonfinite_total += 1
                print(f"[warn] step {step}: non-finite {bad}; skipping update (streak={nonfinite_streak})", flush=True)
                if nonfinite_streak >= 10:
                    raise SystemExit(f"Aborting: {nonfinite_streak} consecutive non-finite steps at step {step}")
            applied = bad is None
        if applied:
            nonfinite_streak = 0
            opt.step()
            if kd_opt:
                kd_opt.step()
            updates_applied += 1
            with torch.no_grad():
                d = min(args.ema, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

        shown = (ctc_only if args.kd else (loss.item() if has_ctc_loss else None)) if applied else None
        if shown is not None:
            running = shown if running == 0.0 else 0.98 * running + 0.02 * shown
        if step % 50 == 0 and device.type == "mps":
            torch.mps.empty_cache()
        if step % 200 == 0:
            extra = f" teacher {kd_running:.3f}" if args.kd else ""
            print(f"step {step} loss {running:.3f}{extra} lr {lr:.2e} min {(time.time() - start) / 60:.1f}", flush=True)
        if step % args.eval_every == 0 or finished(step):
            # Capture RNG states BEFORE evaluate() so exact resume reproduces identical random augmentation draws.
            rng_snapshot = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state().cpu(),
                "cuda": [s.cpu() for s in torch.cuda.get_rng_state_all()] if device.type == "cuda" else None,
                "mps": torch.mps.get_rng_state().cpu() if device.type == "mps" else None,
            }
            row = {"step": step, "minutes": round((time.time() - start) / 60, 1), "loss": round(running, 3)}
            if loss_cov["ipa_labeled"] > 0:
                row["ipa_hit_pct"] = round(100.0 * loss_cov["ipa_decoded_hits"] / loss_cov["ipa_labeled"], 2)
                row["ipa_kept_pct"] = round(100.0 * loss_cov["ipa_kept"] / loss_cov["ipa_labeled"], 2)
            if short_count:
                row["short_train_ctc"] = round(short_sum / short_count, 3)
                short_sum, short_count = 0.0, 0
            for name in args.dev:
                row[name] = round(evaluate(ema, Split(data, name), sp, mean, std, device)[0], 2)
                if args.streaming:
                    wer = evaluate(ema, Split(data, name), sp, mean, std, device, chunk=args.eval_chunk)[0]
                    row[f"{name}@{args.eval_chunk * 80}ms"] = round(wer, 2)
            log.append(row)
            print(json.dumps(row), flush=True)
            torch.save({"model": ema.state_dict(), "args": vars(args), "step": step}, out / "last.pt")
            state = {
                "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                "step": step, "total_steps": total_steps, "batches_consumed": batches_consumed,
                "updates_applied": updates_applied, "log": log, "running": running,
                "kd_running": kd_running, "short_sum": short_sum, "short_count": short_count,
                "nonfinite_streak": nonfinite_streak, "nonfinite_total": nonfinite_total,
                "empty_streak": empty_streak, "empty_total": empty_total,
                "unsup_streak": unsup_streak, "unsup_longest": unsup_longest,
                "loss_cov": dict(loss_cov), "rng_state": rng_snapshot,
                "resume_fingerprints": resume_fingerprints,
                "train_specs": list(args.train), "batch_frames": int(args.batch_frames),
                "ordered_batches": bool(args.ordered_batches), "seed": int(args.seed),
                "args": vars(args),
            }
            if kd_heads is not None:
                state["kd_heads"], state["kd_opt"] = kd_heads.state_dict(), kd_opt.state_dict()
            if hard_cuts is not None:
                state["hard_cuts"] = hard_cuts.state()
            torch.save(state, out / "ckpt.tmp")
            (out / "ckpt.tmp").replace(out / "ckpt.pt")
            if device.type == "mps":
                torch.mps.empty_cache()

    final = {"params_m": round(params / 1e6, 2), "steps": step, "train_minutes": round((time.time() - start) / 60, 1)}
    for name in args.dev:
        wer, shown = evaluate(ema, Split(data, name), sp, mean, std, device, examples=args.show_dev_examples)
        final[name] = round(wer, 2)
        if args.streaming:
            wer_s = evaluate(ema, Split(data, name), sp, mean, std, device, chunk=args.eval_chunk)[0]
            final[f"{name}@{args.eval_chunk * 80}ms"] = round(wer_s, 2)
        for ref, hyp in shown:
            print(f"[{name}] ref: {ref}\n[{name}] hyp: {hyp}", flush=True)
    (out / "results.json").write_text(json.dumps({
        "final": final, "log": log, "args": vars(args),
        "batches_consumed": batches_consumed, "updates_applied": updates_applied,
        "nonfinite_skipped": nonfinite_total, "empty_batches_skipped": empty_total,
        "longest_unsupervised_streak": unsup_longest, "loss_coverage": loss_cov,
        "resume_fingerprints": resume_fingerprints,
    }, indent=1, default=str))
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
