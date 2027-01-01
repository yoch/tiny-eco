"""Training-only change: on some updates the clips of a batch are joined end to end into long clips.

Only 1.9% of the training speech is in clips of 24 s or longer, so the model has had little practice with long
recordings and none with long recordings that start or stop in the middle of a sentence. Joining gives it that
practice from features we already have. A joined clip is two to four clips of the batch, taken in batch order, up to
`limit` frames. Every clip but the last is filled up to a whole number of 80 ms frames with its own background
level, so the teacher's frames stay in step. Labels are joined in the same order. Nothing changes at inference.

Only clips of the same kind are joined: transcribed, annotated silence, or teacher-only (no transcript). A joined
label then always describes the whole joined audio, and a clip without a transcript never enters a CTC target.
"""
import torch

# period: join on every Nth update. limit: longest joined clip in 10 ms frames. most: clips in one joined clip.
SETTINGS = dict(period=5, limit=3400, most=4)


def groups(lengths, limit, most, kinds=None):
    """Which batch positions become one clip, and the frame at which each of them starts inside it."""
    kinds = kinds or [0] * len(lengths)
    out = []
    for kind in dict.fromkeys(kinds):
        members, starts, total = [], [], 0
        for i, n in enumerate(lengths):
            if kinds[i] != kind:
                continue
            if members and (total + n > limit or len(members) == most):
                out.append((members, starts))
                members, starts, total = [], [], 0
            members.append(i)
            starts.append(total)
            total += n + (-n) % 8  # the next clip starts on a whole 80 ms frame
        out.append((members, starts))
    return sorted(out, key=lambda g: g[0][0])


def join(x, n, tokens, has_label, teach, settings=SETTINGS):
    """x: (B, T, 80) log-mel, n: (B,) lengths, tokens: label piece ids per clip, has_label: False for a clip without
    a transcript (an empty label with True is annotated silence), teach: [] or [teacher frames (B, Tt, D) uint8,
    their counts (B,)].

    Returns the joined x, n, tokens, has_label and teach, which teacher frames are real as (B', Tt') bool (None
    without a teacher), and whether anything was joined. When no two clips fit into one, nothing changes."""
    if any(label and not ok for label, ok in zip(tokens, has_label)):
        raise ValueError("a clip marked as not transcribed carries a label")
    lengths = n.tolist()
    kinds = [("text" if label else "silence") if ok else "teacher-only" for label, ok in zip(tokens, has_label)]
    made = groups(lengths, settings["limit"], settings["most"], kinds)
    if all(len(members) == 1 for members, _ in made):
        return x, n, tokens, has_label, teach, None, False
    b, bands = len(made), x.shape[2]
    new_n = [starts[-1] + lengths[members[-1]] for members, starts in made]
    out = x.new_zeros(b, max(new_n), bands)
    # What fills the few frames between two clips: the earlier clip's own quietest level in each band.
    valid = torch.arange(x.shape[1], device=x.device)[None, :] < n[:, None]
    ordered = x.float().masked_fill(~valid[:, :, None], float("inf")).sort(1).values
    floor = ordered.gather(1, (n * 0.05).long().clamp(max=x.shape[1] - 1)[:, None, None].expand(-1, 1, bands))[:, 0].to(x.dtype)
    new_tokens = []
    for g, (members, starts) in enumerate(made):
        label = []
        for k, (i, at) in enumerate(zip(members, starts)):
            out[g, at : at + lengths[i]] = x[i, : lengths[i]]
            if k + 1 < len(members):
                out[g, at + lengths[i] : starts[k + 1]] = floor[i]
            label += tokens[i]
        new_tokens.append(label)
    new_n = torch.tensor(new_n, device=n.device)
    new_label = [has_label[members[0]] for members, _ in made]
    if not teach:
        return out, new_n, new_tokens, new_label, teach, None, True
    frames, counts = teach
    have = counts.tolist()
    ends = [max(at // 8 + have[i] for i, at in zip(members, starts)) for members, starts in made]
    new_frames = torch.full((b, max(max(ends), 1), frames.shape[2]), 128, dtype=frames.dtype)
    real = torch.zeros(b, new_frames.shape[1], dtype=torch.bool)
    for g, (members, starts) in enumerate(made):
        for i, at in zip(members, starts):
            new_frames[g, at // 8 : at // 8 + have[i]] = frames[i, : have[i]]
            real[g, at // 8 : at // 8 + have[i]] = True
    return out, new_n, new_tokens, new_label, [new_frames, torch.tensor(ends, dtype=counts.dtype)], real, True
