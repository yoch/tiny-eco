"""What the training stages share: reading a starting point and writing a model folder."""
import json
import shutil
from pathlib import Path

import torch

from tiny_eco.attention import LocalHeadAttention
from tiny_eco.head import Head
from tiny_eco.model import from_args

ARCHITECTURE = ("vocab", "d", "layers", "factor", "kernel", "squeeze", "inter", "streaming", "share", "ff_mult", "selfcond", "full_rate_middle")
HEAD = dict(k=2, p=128, j=192, groups=32)


def _resolve_pieces(folder, config_or_args, vocab):
    tok = config_or_args.get("tokenizer") or config_or_args.get("tokenizer_file")
    if tok and (folder / tok).is_file():
        return folder / tok
    for cand in (folder / f"bpe{vocab}.model", folder / "bpe256.model"):
        if cand.is_file():
            return cand
    models = sorted(folder.glob("*.model"))
    if len(models) == 1:
        return models[0]
    return folder / f"bpe{vocab}.model"


def load_start(path):
    """A starting point for a stage. `path` is a model folder (tiny-eco.pt and its tokenizer .model)
    or an encoder run (last.pt, stats.json and its tokenizer .model, as train_encoder.py writes).
    Returns a dict: encoder (in eval mode), architecture, mean and std of the log-mel bands,
    head and attention (state dicts, or None when the start has none), head_config, pieces (a path)."""
    folder = Path(path)
    if (folder / "tiny-eco.pt").exists():
        saved = torch.load(folder / "tiny-eco.pt", map_location="cpu", weights_only=True)
        architecture = saved["config"]["encoder"]
        encoder = from_args(architecture)
        encoder.load_state_dict(saved["encoder"])
        return dict(encoder=encoder.eval(), architecture=architecture, mean=saved["feature_mean"].float(), std=saved["feature_std"].float(),
                    head=saved.get("head"), head_config=saved["config"].get("head", HEAD), attention=saved.get("attention"),
                    pieces=_resolve_pieces(folder, saved["config"], architecture["vocab"]))
    saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
    architecture = {k: saved["args"][k] for k in ARCHITECTURE if k in saved["args"]}
    encoder = from_args(architecture)
    encoder.load_state_dict(saved["model"])
    stats = json.loads((folder / "stats.json").read_text())
    return dict(encoder=encoder.eval(), architecture=architecture, mean=torch.tensor(stats["mean"], dtype=torch.float32),
                std=torch.tensor(stats["std"], dtype=torch.float32), head=None, head_config=HEAD, attention=None,
                pieces=_resolve_pieces(folder, saved["args"], architecture["vocab"]))


def attention_is_trained(state):
    return state is not None and bool(torch.count_nonzero(state["output.weight"]))


def save_model(folder, start, encoder, head, attention=None, **notes):
    """Write tiny-eco.pt in the layout tiny_eco.reference.load reads, next to the word pieces. Without a trained
    attention the file gets a fresh one, which leaves the rows as they are."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cpu = lambda module: {k: v.detach().cpu() for k, v in module.state_dict().items()}
    attention = attention if attention is not None else LocalHeadAttention(start["architecture"]["d"])
    pieces_src = Path(start["pieces"])
    pieces_name = pieces_src.name
    config = dict(
        encoder=start["architecture"],
        head=dict(k=head.k, p=head.emb.weight.shape[1], j=head.enc.weight.shape[0], groups=head.groups),
        tokenizer=pieces_name,
    )
    saved = dict(config=config, encoder=cpu(encoder), head=cpu(head), attention=cpu(attention),
                 feature_mean=start["mean"].cpu(), feature_std=start["std"].cpu())
    part = folder / "tiny-eco.pt.part"
    torch.save(saved, part)
    part.replace(folder / "tiny-eco.pt")
    if pieces_src.resolve() != (folder / pieces_name).resolve():
        shutil.copyfile(pieces_src, folder / pieces_name)
    if notes:
        (folder / "training.json").write_text(json.dumps(notes, indent=1) + "\n")


def new_head(start, encoder, **config):
    ctc = (encoder.head.weight.detach().float().clone(), encoder.head.bias.detach().float().clone())
    return Head(ctc, **(config or start["head_config"]))
