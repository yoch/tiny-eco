"""Turn a trained model folder into the files the reader loads.

  python train/export.py runs/final --reader-from tiny-eco

Reads runs/final/tiny-eco.pt and bpe256.model and writes next to them:
  tiny-eco.onnx   input "mel" (1, frames, 80) raw log-mel; outputs "logits" (1, steps, 256) and "rows" (1, steps, 160),
                  the encoder's last rows after local attention, which the head reads
  head.bin        the head's weights, 32-bit floats, little endian, in the order of model.json "head".tensors
  model.json      the card the reader opens
The reader's settings, the word list (words.tsv.gz) and the word-context table (context.bin) are taken from the
folder given by --reader-from. They are text data, not weights, and fit any model with the same word pieces.
Only the 32-bit graph is written: read with `node read.mjs AUDIO --model runs/final --graph fp32`.
"""
import argparse
import copy
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tiny_eco.model import from_args  # noqa: E402
from tiny_eco.reference import load, parameters  # noqa: E402

ORDER = ["enc.weight", "enc.bias", "out.weight", "out.bias", "flag.weight", "emb.weight", "ctx.weight", "ctx.bias", "dec.weight", "dec.bias"]
READER = ("reader", "words", "live_reader", "file_reader", "context")
# Frozen reranking weights of the homophone stack (reports/audit_41c1b01, lots B and C).
BIGRU_WEIGHTS = dict(nbest=8, w_hom=0.0, w_gen=0.5, w_fin=0.3, tau=2.5, min_word_count=25)
FP16_EXCLUDE_SUFFIXES = ("mean", "std", "position_bias")


def convert_onnx_to_fp16_storage(fp32_path: Path, fp16_path: Path, *, min_numel: int = 128) -> dict:
    """Convert large FP32 weight initializers to FP16 storage with Cast-to-FP32 nodes.

    Inputs, outputs, and all runtime arithmetic stay FP32 (full ORT Web WASM compatibility),
    matching upstream tiny-eco's weight_storage="half" design while halving file size.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(fp32_path))
    new_inits = []
    cast_nodes = []
    excluded = []
    converted = 0

    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            keep_fp32 = (
                arr.size < min_numel
                or init.name.endswith(FP16_EXCLUDE_SUFFIXES)
                or not np.all(np.isfinite(arr))
                or (arr.size > 0 and float(np.max(np.abs(arr))) >= 65000.0)
            )
            if keep_fp32:
                new_inits.append(init)
                excluded.append(init.name)
            else:
                half_arr = arr.astype(np.float16)
                if not np.all(np.isfinite(half_arr)):
                    new_inits.append(init)
                    excluded.append(init.name)
                else:
                    half_name = f"{init.name}.half"
                    new_inits.append(numpy_helper.from_array(half_arr, name=half_name))
                    cast_nodes.append(
                        helper.make_node("Cast", [half_name], [init.name], to=TensorProto.FLOAT)
                    )
                    converted += 1
        else:
            new_inits.append(init)

    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    old_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(cast_nodes)
    model.graph.node.extend(old_nodes)

    onnx.checker.check_model(model)
    onnx.save(model, str(fp16_path))
    return {
        "mode": "half",
        "storage": "fp16",
        "compute": "fp32",
        "min_numel": min_numel,
        "converted_tensors": converted,
        "excluded": excluded,
        "bytes": fp16_path.stat().st_size,
        "sha256": _sha256_file(fp16_path),
    }


def convert_onnx_to_int8_dynamic(fp32_path: Path, int8_path: Path) -> dict:
    """Export dynamic INT8 (QUInt8) ONNX graph for MatMul/Gemm ops (ORT Web WASM compatible).

    Leaves Conv/LayerNorm/stats in FP32 to avoid severe Conformer depthwise-conv degradation.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
        per_channel=True,
    )
    return {
        "mode": "dynamic_quint8_matmul",
        "storage": "int8_matmul_fp32_conv",
        "compute": "int8_dynamic_matmul",
        "op_types": ["MatMul", "Gemm"],
        "per_channel": True,
        "bytes": int8_path.stat().st_size,
        "sha256": _sha256_file(int8_path),
    }


class Graph(nn.Module):
    """The same function as tiny_eco.reference, with the two squeeze steps written in simple operations:
    avg_pool1d(ceil_mode=True, count_include_pad=False) leaves a last odd frame as it is, and repeating the last
    frame before pooling gives the same numbers; repeat_interleave(2) is written as stack + flatten."""

    def __init__(self, reference):
        super().__init__()
        self.m, self.attention = reference.encoder, reference.attention
        self.register_buffer("mean", reference.mean)
        self.register_buffer("std", reference.std)
        self.is_v2 = hasattr(self.m, "forward_export")
        if not self.is_v2 and (self.m.cond is not None or list(self.m.order) != list(range(len(self.m.blocks)))):
            raise SystemExit("export covers the released architecture only (no self-conditioning, no shared layers)")

    def forward(self, mel):
        m = self.m
        if self.is_v2:
            logits, rows = m.forward_export((mel - self.mean) / self.std)
            return logits, self.attention(rows)
        x = m.sub((mel - self.mean) / self.std)
        skip = None
        for i, block in enumerate(m.blocks):
            if m.squeeze and i == m.squeeze[0]:
                skip = x
                if not m.full_rate_middle:
                    x = F.avg_pool1d(torch.cat((x, x[:, -1:]), 1).transpose(1, 2), 2, 2).transpose(1, 2)
            if m.squeeze and i == m.squeeze[1]:
                if not m.full_rate_middle:
                    x = torch.stack((x, x), 2).flatten(1, 2)[:, : skip.shape[1]]
                x = x + skip
            x = block(x, None, None)
        return m.head(x), self.attention(x)


class _LinearPointwiseConv(nn.Module):
    """Mathematically equivalent export replacement for classic ConvModule (Conv1d k=1 -> nn.Linear).

    Eliminates outer transposes and enables ONNX Runtime dynamic INT8 quantization of pw1/pw2
    (saving ~4-6 MB on classic encoders with zero FP32 numerical drift).
    """

    def __init__(self, conv):
        super().__init__()
        self.left = conv.left
        self.pw1 = nn.Linear(conv.pw1.in_channels, conv.pw1.out_channels, bias=conv.pw1.bias is not None)
        self.dw = copy.deepcopy(conv.dw)
        self.bn = copy.deepcopy(conv.bn)
        self.pw2 = nn.Linear(conv.pw2.in_channels, conv.pw2.out_channels, bias=conv.pw2.bias is not None)
        with torch.no_grad():
            self.pw1.weight.copy_(conv.pw1.weight.squeeze(-1))
            if conv.pw1.bias is not None:
                self.pw1.bias.copy_(conv.pw1.bias)
            self.pw2.weight.copy_(conv.pw2.weight.squeeze(-1))
            if conv.pw2.bias is not None:
                self.pw2.bias.copy_(conv.pw2.bias)

    def forward(self, x, valid=None):
        x = F.glu(self.pw1(x), dim=-1)
        if valid is not None:
            x = x * valid[:, :, None]
        xt = x.transpose(1, 2)
        if self.left:
            xt = F.pad(xt, (self.left, 0))
        xt = F.silu(self.bn(self.dw(xt)))
        return self.pw2(xt.transpose(1, 2))


def _convert_pointwise_to_linear(encoder: nn.Module) -> nn.Module:
    """Return a deep copy of `encoder` with classic 1x1 Conv1d pw1/pw2 replaced by nn.Linear."""
    enc = copy.deepcopy(encoder).eval()
    if hasattr(enc, "blocks"):
        for block in enc.blocks:
            conv = getattr(block, "conv", None)
            if conv is not None and isinstance(getattr(conv, "pw1", None), nn.Conv1d) and isinstance(getattr(conv, "pw2", None), nn.Conv1d):
                block.conv = _LinearPointwiseConv(conv)
    return enc


class CtcOnlyGraph(nn.Module):
    """Pure-CTC encoder export graph (Phase 2+ default: no LocalHeadAttention, no head.bin, no IPA head)."""

    def __init__(self, encoder, mean, std):
        super().__init__()
        self.m = _convert_pointwise_to_linear(encoder)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.is_v2 = hasattr(self.m, "forward_export")
        if not self.is_v2 and (self.m.cond is not None or list(self.m.order) != list(range(len(self.m.blocks)))):
            raise SystemExit("export covers the released architecture only (no self-conditioning, no shared layers)")

    def forward(self, mel):
        m = self.m
        x = (mel - self.mean) / self.std
        if self.is_v2:
            logits, _ = m.forward_export(x)
            return logits
        x = m.sub(x)
        skip = None
        for i, block in enumerate(m.blocks):
            if m.squeeze and i == m.squeeze[0]:
                skip = x
                if not m.full_rate_middle:
                    x = F.avg_pool1d(torch.cat((x, x[:, -1:]), 1).transpose(1, 2), 2, 2).transpose(1, 2)
            if m.squeeze and i == m.squeeze[1]:
                if not m.full_rate_middle:
                    x = torch.stack((x, x), 2).flatten(1, 2)[:, : skip.shape[1]]
                x = x + skip
            x = block(x, None, None)
        return m.head(x)


def _load_ctc_only(folder: Path, ckpt_name: str = "last.pt"):
    ckpt = torch.load(folder / ckpt_name, map_location="cpu", weights_only=False)
    enc_args = ckpt["args"]
    encoder = from_args(enc_args, dropout=0.0)
    encoder.load_state_dict(ckpt["model"])
    encoder.eval()
    stats = json.loads((folder / "stats.json").read_text(encoding="utf-8"))
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    std = torch.tensor(stats["std"], dtype=torch.float32)
    # Exclude training-only ipa_head from exported parameter count
    exp_params = sum(p.numel() for n, p in encoder.named_parameters() if not n.startswith("ipa_head."))
    return encoder, mean, std, enc_args, exp_params


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_tokenizer(folder: Path, explicit: Path | None, ctc_only: bool = False, ckpt_name: str = "last.pt") -> Path:
    if explicit is not None:
        return explicit
    if ctc_only:
        ckpt = torch.load(folder / ckpt_name, map_location="cpu", weights_only=False)
        enc_args = ckpt.get("args", {})
        tok_f = enc_args.get("tokenizer_file")
        if tok_f and (folder / tok_f).is_file():
            return folder / tok_f
        tok_p = enc_args.get("tokenizer")
        if tok_p and Path(tok_p).is_file():
            return Path(tok_p)
        vocab = enc_args.get("vocab", 256)
    else:
        saved = torch.load(folder / "tiny-eco.pt", map_location="cpu", weights_only=True)
        tok = saved.get("config", {}).get("tokenizer")
        if tok and (folder / tok).is_file():
            return folder / tok
        vocab = saved.get("config", {}).get("encoder", {}).get("vocab", 256)
    for cand in (folder / f"bpe{vocab}.model", folder / "bpe256.model"):
        if cand.is_file():
            return cand
    models = sorted(folder.glob("*.model"))
    if len(models) == 1:
        return models[0]
    raise SystemExit(f"No SentencePiece tokenizer found in {folder}; pass --tokenizer")


def _count_tsv_words(words_gz: Path) -> int:
    seen = set()
    with gzip.open(words_gz, "rt", encoding="utf-8") as f:
        for line in f:
            tab = line.find("\t")
            if tab > 0 and line[tab + 1 :].strip():
                seen.add(line[:tab])
    return len(seen)


def bigru_card(folder: Path, weights: Path, lexicon: Path) -> dict:
    """Copy the homophone Bi-GRU and its lexical word list into `folder`; return the card's `homophone_bigru` block.

    The Bi-GRU scores lexical words (`c'est`), so it cannot use the reader's words.tsv.gz, which is acoustic (`c'` + `est`).
    """
    with gzip.open(lexicon, "rt", encoding="utf-8") as f:
        words = {line.split("\t", 1)[0] for line in f if "\t" in line}
    if any(w.endswith("'") for w in words) or not any("'" in w for w in words):
        raise SystemExit(f"--bigru-lexicon {lexicon} is not a lexical list (it must hold elided forms such as c'est, and no "
                         "bare c'); build it with scripts/build_bigru_lexicons.py")
    block = {}
    for src, name in ((weights, "homophone_bigru.int8.bin"), (lexicon, "homophone_lexicon.tsv.gz")):
        dst = folder / name
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        block[name] = dict(file=name, bytes=dst.stat().st_size, sha256=_sha256_file(dst))
    return dict(
        **block["homophone_bigru.int8.bin"],
        lexicon=dict(**block["homophone_lexicon.tsv.gz"], words=_count_tsv_words(lexicon)),
        **BIGRU_WEIGHTS,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--reader-from", type=Path, help="existing model folder whose reader settings/word list/table to reuse (same pieces only)")
    ap.add_argument("--tokenizer", type=Path, help="explicit SentencePiece .model path")
    ap.add_argument("--words", type=Path, help="autonomous FR words.tsv.gz (instead of --reader-from)")
    ap.add_argument("--context", type=Path, help="autonomous FR context.bin (instead of --reader-from)")
    ap.add_argument("--context-ids", type=Path, help="optional context_ids.u16le annex")
    ap.add_argument("--bigru", type=Path, help="homophone_bigru.int8.bin (French standard profile; needs --bigru-lexicon)")
    ap.add_argument("--bigru-lexicon", type=Path, help="lexical word<TAB>count list, gzipped (scripts/build_bigru_lexicons.py)")
    ap.add_argument("--lm-weight", type=float, default=0.2, help="weight of the word-context table; tune per encoder (scripts/eval_decode_sweep.mjs)")
    ap.add_argument("--lm-word-cost", type=float, default=-0.5, help="score added per word")
    ap.add_argument("--beam-width", type=int, default=16, help="readings kept by the beam with a context table")
    ap.add_argument("--c32", action="store_true", help="mark exported context table as C32 class-mapped (c32-fr-v2)")
    ap.add_argument("--profile", choices=["standard", "core"], default="standard")
    ap.add_argument("--lang", choices=["en", "fr"], default="en")
    ap.add_argument("--frame-ms", type=int, default=40)
    ap.add_argument("--fp16", action="store_true", help="also export verified weight-storage FP16 ONNX graph (tiny-eco.fp16.onnx)")
    ap.add_argument("--fp16-min-numel", type=int, default=128, help="minimum FP32 initializer size converted to FP16 storage")
    ap.add_argument("--fp16-tol", type=float, default=0.2, help="maximum allowed abs diff between FP16 storage and FP32 ONNX outputs")
    ap.add_argument("--int8", action="store_true", help="also export verified dynamic INT8 MatMul ONNX graph (tiny-eco.int8.onnx)")
    ap.add_argument("--ctc-only", action="store_true", help="export encoder-only pure-CTC graph from last.pt (v2 default, no head.bin)")
    ap.add_argument("--ckpt", default="last.pt", help="checkpoint filename for --ctc-only (default: last.pt)")
    args = ap.parse_args()
    import onnxruntime as ort
    import sentencepiece as spm

    if args.reader_from and any((args.words, args.context, args.context_ids, args.c32, args.bigru, args.bigru_lexicon)):
        raise SystemExit("--reader-from cannot be combined with autonomous reader flags (--words, --context, --context-ids, --c32, --bigru, --bigru-lexicon)")
    if bool(args.bigru) != bool(args.bigru_lexicon):
        raise SystemExit("--bigru and --bigru-lexicon go together")
    if args.bigru and not (args.lang == "fr" and args.profile == "standard" and args.words and args.context):
        raise SystemExit("--bigru requires --lang fr, the standard profile, --words and --context")
    if args.profile == "standard" and not args.reader_from and not args.words:
        raise SystemExit("Standard export requires --reader-from DIR or autonomous --words WORDS.tsv.gz (or use --profile core)")

    if args.ctc_only:
        encoder, mean, std, enc_args, exp_params = _load_ctc_only(args.folder, args.ckpt)
        model, head = None, None
        sp_path = _resolve_tokenizer(args.folder, args.tokenizer, ctc_only=True, ckpt_name=args.ckpt)
    else:
        model, head = load(args.folder)
        enc_args, exp_params = None, parameters(model, head)
        sp_path = _resolve_tokenizer(args.folder, args.tokenizer)
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    vocab = len(pieces)

    like = None
    if args.reader_from:
        like = json.loads((args.reader_from / "model.json").read_text(encoding="utf-8"))
        if like["pieces"] != pieces:
            raise SystemExit("the word pieces differ from those of --reader-from: its word list and table do not fit this model")

    path = args.folder / "tiny-eco.onnx"
    if args.ctc_only:
        graph = CtcOnlyGraph(encoder, mean, std).eval()
        out_names = ["logits"]
        dyn_axes = {"mel": {0: "batch", 1: "frames"}, "logits": {0: "batch", 1: "steps"}}
    else:
        graph = Graph(model).eval()
        out_names = ["logits", "rows"]
        dyn_axes = {"mel": {0: "batch", 1: "frames"}, "logits": {0: "batch", 1: "steps"}, "rows": {0: "batch", 1: "steps"}}
    torch.onnx.export(graph, (torch.randn(1, 203, 80),), str(path), input_names=["mel"], output_names=out_names,
                      dynamic_axes=dyn_axes, opset_version=17, dynamo=False)
    import onnx as _onnx
    _exported = _onnx.load(str(path))
    _leaked_ipa = [
        nm for nm in ([i.name for i in _exported.graph.initializer] + [n.name for n in _exported.graph.node])
        if "ipa_head" in nm
    ]
    if _leaked_ipa:
        raise SystemExit(f"Export leaked training-only ipa_head tensors/nodes: {_leaked_ipa[:5]}")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    test_lengths = (1, 7, 8, 9, 16, 17, 50, 123, 801, 1000, 1608, 2999)
    rng, worst = np.random.default_rng(0), 0.0
    reference_cases = []
    for frames in test_lengths:
        mel = (rng.standard_normal((1, frames, 80)) * 4 - 6).astype(np.float32)
        with torch.no_grad():
            if args.ctc_only:
                want = (encoder((torch.from_numpy(mel) - mean) / std),)
            else:
                want = model(torch.from_numpy(mel))
        got = session.run(out_names, {"mel": mel})
        for a, b in zip(want, got):
            if tuple(a.shape) != b.shape:
                raise SystemExit(f"the graph gives another shape at {frames} frames")
            if not np.all(np.isfinite(b)):
                raise SystemExit(f"non-finite FP32 ONNX output at {frames} frames")
            worst = max(worst, float(np.abs(a.numpy() - b).max()))
        reference_cases.append((frames, mel, [a.numpy() for a in want], got))
    if worst > 0.002:
        raise SystemExit(f"the graph differs from PyTorch by {worst}")

    fp16_path = args.folder / "tiny-eco.fp16.onnx"
    weight_storage = None
    if args.fp16:
        weight_storage = convert_onnx_to_fp16_storage(path, fp16_path, min_numel=args.fp16_min_numel)
        session_fp16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
        worst_fp16_fp32 = 0.0
        mean_fp16_fp32 = 0.0
        worst_fp16_pt = 0.0
        for frames, mel, want_np, got_fp32 in reference_cases:
            got_fp16 = session_fp16.run(out_names, {"mel": mel})
            for a_pt, a_fp32, b_fp16 in zip(want_np, got_fp32, got_fp16):
                if a_fp32.shape != b_fp16.shape:
                    raise SystemExit(f"the FP16 graph gives another shape at {frames} frames")
                if not np.all(np.isfinite(b_fp16)):
                    raise SystemExit(f"non-finite FP16 ONNX output at {frames} frames")
                diff_32 = np.abs(a_fp32 - b_fp16)
                worst_fp16_fp32 = max(worst_fp16_fp32, float(diff_32.max()))
                mean_fp16_fp32 = max(mean_fp16_fp32, float(diff_32.mean()))
                worst_fp16_pt = max(worst_fp16_pt, float(np.abs(a_pt - b_fp16).max()))
        if worst_fp16_fp32 > args.fp16_tol:
            raise SystemExit(f"the FP16 storage graph differs from FP32 by {worst_fp16_fp32} (> {args.fp16_tol})")
        weight_storage["max_abs_diff_vs_fp32"] = round(worst_fp16_fp32, 6)
        weight_storage["mean_abs_diff_vs_fp32"] = round(mean_fp16_fp32, 6)
        weight_storage["max_abs_diff_vs_pytorch"] = round(worst_fp16_pt, 6)

    int8_path = args.folder / "tiny-eco.int8.onnx"
    int8_meta = None
    if args.int8:
        int8_meta = convert_onnx_to_int8_dynamic(path, int8_path)
        session_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        worst_i8_fp32 = 0.0
        mean_i8_fp32 = 0.0
        for frames, mel, _want_np, got_fp32 in reference_cases:
            got_i8 = session_int8.run(out_names, {"mel": mel})
            for a_fp32, b_i8 in zip(got_fp32, got_i8):
                if a_fp32.shape != b_i8.shape:
                    raise SystemExit(f"the INT8 graph gives another shape at {frames} frames")
                if not np.all(np.isfinite(b_i8)):
                    raise SystemExit(f"non-finite INT8 ONNX output at {frames} frames")
                diff = np.abs(a_fp32 - b_i8)
                worst_i8_fp32 = max(worst_i8_fp32, float(diff.max()))
                mean_i8_fp32 = max(mean_i8_fp32, float(diff.mean()))
        int8_meta["max_abs_diff_vs_fp32"] = round(worst_i8_fp32, 6)
        int8_meta["mean_abs_diff_vs_fp32"] = round(mean_i8_fp32, 6)

    frame_ms = like["frame_ms"] if like else args.frame_ms
    files_map = dict(fp32=path.name)
    sizes_map = dict(fp32=path.stat().st_size)
    sha256_map = dict(fp32=_sha256_file(path), tokenizer=_sha256_file(sp_path))
    if not args.ctc_only:
        state = {k: v.detach().float().numpy() for k, v in head.state_dict().items()}
        tensors, blob = [], b""
        for key in ORDER:
            a = np.ascontiguousarray(state[key], dtype="<f4")
            tensors.append(dict(name=key, shape=list(a.shape), offset=len(blob) // 4))
            blob += a.tobytes()
        (args.folder / "head.bin").write_bytes(blob)
        sha256_map["head"] = _sha256_file(args.folder / "head.bin")

    # Attach SIMD module metadata matching vocab (256 or 384) if compiled manifest exists.
    simd_meta = None
    manifest_path = Path(__file__).resolve().parent.parent / "js" / "head_projection.manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        simd_meta = manifest.get("modules", {}).get(str(vocab))

    if weight_storage is not None:
        files_map["fp16"] = fp16_path.name
        sizes_map["fp16"] = weight_storage["bytes"]
        sha256_map["fp16"] = weight_storage["sha256"]
    if int8_meta is not None:
        files_map["int8"] = int8_path.name
        sizes_map["int8"] = int8_meta["bytes"]
        sha256_map["int8"] = int8_meta["sha256"]

    card = dict(
        name=args.folder.name,
        version="2" if args.ctc_only else "0",
        lang=args.lang,
        profile=args.profile,
        params=exp_params,
        sample_rate=16000,
        frame_ms=frame_ms,
        files=files_map,
        sizes=sizes_map,
        sha256=sha256_map,
        fp32_max_abs_diff_vs_pytorch=round(worst, 6),
        tokenizer=sp_path.name,
        blank=0,
        unknown=sp.unk_id(),
        pieces=pieces,
        outputs=out_names,
    )
    if args.ctc_only:
        card["arch"] = enc_args.get("arch", "classic")
    else:
        attention = model.attention
        no_sound_score = like["head"]["no_sound_score"] if like else 0.75
        card["head"] = dict(
            file="head.bin",
            bytes=len(blob),
            parameters=sum(p.numel() for p in head.parameters()),
            k=head.k,
            groups=head.groups,
            no_sound_score=no_sound_score,
            row_size=state["enc.weight"].shape[1],
            tensors=tensors,
        )
        card["attention"] = dict(
            parameters=sum(p.numel() for p in attention.parameters()),
            heads=attention.heads,
            width=attention.width,
            offsets=list(attention.offsets),
            output="rows",
        )
    if weight_storage is not None:
        card["weight_storage"] = weight_storage
    if int8_meta is not None:
        card["int8_quantization"] = int8_meta
    if simd_meta:
        card["simd"] = simd_meta

    if like:
        for key in READER:
            if key in like:
                card[key] = like[key]
        if "context_ids" in like:
            card["context_ids"] = like["context_ids"]
            if args.reader_from.resolve() != args.folder.resolve():
                shutil.copyfile(args.reader_from / like["context_ids"]["file"], args.folder / like["context_ids"]["file"])
        if "homophone_bigru" in like:
            bg = like["homophone_bigru"]
            if "lexicon" not in bg:
                raise SystemExit("--reader-from declares a homophone_bigru without its lexical word list; export it again with --bigru-lexicon")
            card["homophone_bigru"] = bg
            if args.reader_from.resolve() != args.folder.resolve():
                for name in (bg["file"], bg["lexicon"]["file"]):
                    shutil.copyfile(args.reader_from / name, args.folder / name)
        for key in ("words", "context"):
            if key in like and args.reader_from.resolve() != args.folder.resolve():
                shutil.copyfile(args.reader_from / like[key]["file"], args.folder / like[key]["file"])
    else:
        card["file_reader"] = dict(blank_penalty=0.75)
        card["live_reader"] = dict(blank_penalty=0.75)
        if args.words:
            dst = args.folder / "words.tsv.gz"
            if args.words.resolve() != dst.resolve():
                shutil.copyfile(args.words, dst)
            card["words"] = dict(
                file=dst.name,
                bytes=dst.stat().st_size,
                sha256=_sha256_file(dst),
                words=_count_tsv_words(dst),
                alpha=0.4,
                beta=0.0,
                beam=16,
                prune=12,
                token_min=1e-3,
                max_tokens=8,
                skip_blank=0.995,
                margin=2,
            )
        if args.context:
            dst = args.folder / "context.bin"
            if args.context.resolve() != dst.resolve():
                shutil.copyfile(args.context, dst)
            card["context"] = dict(
                file=dst.name,
                bytes=dst.stat().st_size,
                sha256=_sha256_file(dst),
                weight=args.lm_weight,
                word_cost=args.lm_word_cost,
                unlisted=-5.0,
                partial=-5.0,
                width=args.beam_width,
                prune=12,
            )
            if args.c32:
                card["context"]["class_table"] = "c32-fr-v2"
        if args.context_ids:
            if "words" not in card or "context" not in card:
                raise SystemExit("--context-ids requires both --words and --context")
            annex_sha = _sha256_file(args.context_ids)
            meta_path = Path(str(args.context_ids) + ".json")
            if not meta_path.is_file():
                raise SystemExit(
                    f"Missing annex provenance metadata {meta_path}; rebuild annex with context/build_context_ids.py"
                )
            annex_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_hashes = annex_meta.get("sha256", {})
            if meta_hashes.get("words_tsv_gz") != card["words"]["sha256"]:
                raise SystemExit("context_ids annex provenance mismatch: built for a different words.tsv.gz")
            if meta_hashes.get("context_bin") != card["context"]["sha256"]:
                raise SystemExit("context_ids annex provenance mismatch: built for a different context.bin")
            if meta_hashes.get("context_ids_u16le") != annex_sha:
                raise SystemExit("context_ids annex provenance mismatch: binary digest differs from metadata")
            if annex_meta.get("words_count") != card["words"]["words"]:
                raise SystemExit("context_ids annex word count does not match words.tsv.gz")
            if args.c32 and annex_meta.get("class_table") != "c32-fr-v2":
                raise SystemExit("context_ids annex was not built with --c32 (c32-fr-v2)")
            if not args.c32 and annex_meta.get("class_table") is not None:
                raise SystemExit("context_ids annex has class_table set; pass --c32 or rebuild for C0")
            dst = args.folder / "context_ids.u16le"
            if args.context_ids.resolve() != dst.resolve():
                shutil.copyfile(args.context_ids, dst)
            card["context_ids"] = dict(
                file=dst.name,
                bytes=dst.stat().st_size,
                sha256=annex_sha,
                words_sha256=card["words"]["sha256"],
                context_sha256=card["context"]["sha256"],
                class_table=annex_meta.get("class_table"),
            )
        if args.bigru:
            card["homophone_bigru"] = bigru_card(args.folder, args.bigru, args.bigru_lexicon)

    (args.folder / "model.json").write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    summary = dict(
        folder=str(args.folder),
        parameters=card["params"],
        vocab=vocab,
        profile=args.profile,
        lang=args.lang,
        graph_mb=round(card["sizes"]["fp32"] / 1e6, 2),
        graph_differs_from_pytorch_by=round(worst, 6),
    )
    if weight_storage is not None:
        summary["graph_fp16_mb"] = round(card["sizes"]["fp16"] / 1e6, 2)
        summary["fp16_diff_vs_fp32"] = weight_storage["max_abs_diff_vs_fp32"]
        summary["fp16_diff_vs_pytorch"] = weight_storage["max_abs_diff_vs_pytorch"]
    if int8_meta is not None:
        summary["graph_int8_mb"] = round(card["sizes"]["int8"] / 1e6, 2)
        summary["int8_mean_diff_vs_fp32"] = int8_meta["mean_abs_diff_vs_fp32"]
        summary["int8_max_diff_vs_fp32"] = int8_meta["max_abs_diff_vs_fp32"]
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
