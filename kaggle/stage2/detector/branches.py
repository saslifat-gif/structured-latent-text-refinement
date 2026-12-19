"""Extend the best four soft prefixes with three parallel endings each.

The branch decision takes only soft predictions and the opening. No text
readout is materialized until both winners have been fixed.
"""
from dataclasses import dataclass
import math
import time

import torch

from continuous import MASK, SEP, SEQ, autocast, layout
from fusion import project
from parallel import fixed_noise, text_from_ids
from quality import SoftReadout
from revision import assess, readout, WEIGHT

PARENTS = 4
FANOUT = 3
STEPS = 6
QUANTILES = (.18, .50, .82)
OFFSET = 6_160_713


@dataclass
class States:
    x: torch.Tensor
    vectors: torch.Tensor
    lengths: torch.Tensor

    def check(self):
        n = len(self.x)
        assert 4 <= n <= 32 and self.x.shape == (n, SEQ)
        assert self.x.eq(self.x[:1]).all() and self.x[0, 0].item() == 101
        assert self.vectors.shape[:2] == self.x.shape and torch.isfinite(self.vectors).all()
        assert self.lengths.shape == (n, 3) and (self.lengths >= 5).all()
        assert (self.lengths <= 11).all() and (self.lengths.sum(1) < SEQ).all()


def sizes(lengths, last):
    """Use the length head's marginal for sentence three within the remaining space."""
    assert len(lengths) == len(last) and last.shape[1] == 23
    capacity = SEQ - 1 - lengths[:, :2].sum(1)
    span = torch.arange(5, 12, device=last.device)
    logits = last[:, 5:12].float().masked_fill(span[None, :] > capacity[:, None], -torch.inf)
    cdf = logits.softmax(1).cumsum(1)
    q = logits.new_tensor(QUANTILES)
    proposed = 5 + (cdf[..., None] < q[None, None, :]).long().sum(1)
    assert (proposed <= capacity[:, None]).all() and (proposed <= 11).all()
    result = lengths.repeat_interleave(FANOUT, 0)
    result[:, 2] = proposed.flatten()
    return result


def regenerate(prior, x, states, lengths, soft, noise):
    """Retain the first two regions and mask the last internally predicted region.

    Each round fills the most confident open positions simultaneously. Only the
    separator, padding and closing period are fixed. The terminal period gives
    every proposed three-sentence continuation a well defined last boundary.
    """
    active, stop, code = layout(lengths, SEQ)
    prefix = (code > 0) & (code <= 6)
    open_slots = (code == 7) | (code == 8)
    assert (code == 9).sum().item() == len(x) and noise.shape == (*x.shape, 50)
    tokens = torch.where(open_slots, MASK, torch.where(stop, SEP, torch.where(code == 9, 1012, 0)))
    running = torch.where(prefix[..., None], states, prior.embed(tokens))
    ids, mass = soft
    mass = mass * prefix[..., None]
    seen = running.new_zeros((len(x), prior.net.config.vocab_size), dtype=torch.float32)
    seen.scatter_add_(1, ids.flatten(1), mass.flatten(1))
    gumbel = -torch.log(-torch.log(noise[..., :48].clamp(1.e-6, 1.-1.e-6)))
    count = open_slots.sum(1, keepdim=True)
    for i in range(STEPS):
        if not open_slots.any():
            break
        with autocast(x.device):
            h = prior.features(x, running, active | stop, code)
            v = prior.net.cls(h[open_slots]).float()
        v[:, :1000] = -torch.inf
        v[:, [1012, 1029]] = -torch.inf
        top, idx = v.topk(48, -1)
        batch, _ = open_slots.nonzero(as_tuple=True)
        neighbors = 0.
        for d in (-1, 1):
            equality = idx[..., None] == ids.roll(d, 1)[open_slots][:, None, :]
            neighbors = neighbors + (equality * mass.roll(d, 1)[open_slots][:, None, :]).sum(-1)
        repeats = seen[batch[:, None], idx].clamp_max(3.)
        cost = (idx >= 2500).float() + .20 * ((idx >= 1996) & (idx < 2500)).float()
        logits = (top - 3.3 * neighbors - .80 * cost * repeats) / (.80 - .04 * i)
        post = logits.softmax(-1)
        draw = ((logits + gumbel.roll(7 * i, -1)[open_slots]) / .17).softmax(-1)
        weights = .96 * draw + .04 * post
        priority = torch.full_like(open_slots, -torch.inf, dtype=torch.float32)
        priority[open_slots] = (post * weights).sum(-1).clamp_min(1.e-7).log() + .23 * noise[..., -2][open_slots]
        needed = (count * (i + 1) + STEPS - 1) // STEPS - (count - open_slots.sum(1, keepdim=True))
        order = priority.argsort(1, descending=True).argsort(1)
        accept = open_slots & (order < needed)
        chosen = accept[open_slots]
        update = (weights[chosen, :, None] * prior.embed(idx[chosen])).sum(1)
        running[accept] = update.to(running.dtype)
        peaks, ranks = weights[chosen].topk(ids.shape[-1], -1)
        ids[accept] = idx[chosen].gather(1, ranks)
        mass[accept] = peaks
        seen.index_put_((batch[chosen, None].expand_as(idx[chosen]), idx[chosen]),
                        weights[chosen], accumulate=True)
        open_slots &= ~accept
    assert not open_slots.any() and torch.equal(running[prefix], states[prefix])
    return running


def choose(original, proposed):
    if (original.ndim != 1 or proposed.ndim != 1 or not len(original) or not len(proposed)
            or not torch.isfinite(original).all() or not torch.isfinite(proposed).all()):
        raise ValueError("Expected two finite vectors of per-draw scores")
    # Ties favor the old candidate, as in the original selector.
    return int(original.argmax()), int(torch.cat((original, proposed)).argmax())


@torch.inference_mode()
def expand(pipe, detector, batch, seed, baseline_logits=None):
    batch.check()
    if pipe.prior.training or detector.training or not pipe.adapted:
        raise ValueError("Requires the frozen event sampler and detector")
    t0 = time.monotonic()
    x, lengths = batch.x, batch.lengths
    logits = baseline_logits if baseline_logits is not None else readout(pipe, x, batch.vectors, lengths)
    primary, ranked, _ = assess(pipe, detector, x, logits, lengths)
    bases = ranked.argsort(descending=True, stable=True)[:PARENTS]
    ids = bases.repeat_interleave(FANOUT)
    alt_lengths = sizes(lengths[bases], pipe.prior.length_scores(x[bases])[:, 2])
    soft = SoftReadout.from_logits(logits, lengths)
    prefix = (soft.indices[ids], soft.probability[ids])
    noise = fixed_noise(seed + OFFSET, 0, 1, len(ids), x.device)
    states = regenerate(pipe.prior, x[ids], batch.vectors[ids], alt_lengths, prefix, noise)
    other = readout(pipe, x[ids], states, alt_lengths)
    next_primary, next_ranked, _ = assess(pipe, detector, x[ids], other, alt_lengths)
    old, winner = choose(ranked, next_ranked)
    first = int(primary.argmax())

    def words(scores, spans):
        return [text_from_ids(pipe.tok, t, n) for t, n in
                zip(scores.argmax(-1).tolist(), spans.sum(-1).tolist(), strict=True)]

    # All selection is over. Convert to strings only for the report.
    pool = words(logits, lengths)
    new_pool = words(other, alt_lengths)
    return dict(seed=seed, parent_ids=ids.tolist(), lengths=alt_lengths.tolist(),
                primary=primary.tolist(), ranked=ranked.tolist(), new_primary=next_primary.tolist(),
                new_ranked=next_ranked.tolist(), old_pool=pool, new_pool=new_pool,
                indices=dict(original=first, detected=old, branches=winner),
                outputs=dict(original=pool[first], detected=pool[old], branches=(pool + new_pool)[winner]),
                seconds=time.monotonic() - t0)


@torch.inference_mode()
def run(pipe, detector, prompt, seed, draws=32):
    if not prompt.strip() or len(pipe.tok.encode(prompt, add_special_tokens=False)) > 30:
        raise ValueError("Use an opening of 1 to 30 word pieces")
    if not 4 <= draws <= 32:
        raise ValueError("The extension uses at least four distinct draw indices")
    batch = project(pipe, [prompt], "together", seed, 0, draws, ablation=True)
    saved = States(batch.prompt_ids, batch.vectors, batch.lengths)
    return expand(pipe, detector, saved, seed, batch.logits(WEIGHT))


def check(row, baseline):
    """Verify exact agreement with the original protocol, including every candidate."""
    assert row["seed"] == baseline["seed"] and row["old_pool"] == baseline["original_pool"]
    for method, name in (("original", "primary"), ("detected", "ranked")):
        assert row[name] == baseline["scores"][method]
        assert row["indices"][method] == baseline["indices"][method]
        assert row["outputs"][method] == baseline["outputs"][method]
    top = sorted(range(len(row["ranked"])), key=lambda j: -row["ranked"][j])[:PARENTS]
    assert row["parent_ids"] == [j for j in top for _ in range(FANOUT)]
    assert len(row["new_pool"]) == len(row["new_ranked"]) == len(row["new_primary"]) == PARENTS * FANOUT
    assert all(math.isfinite(v) for v in row["new_primary"] + row["new_ranked"])
    for j, length in zip(row["parent_ids"], row["lengths"], strict=True):
        assert length[:2] == baseline["lengths"][j][:2] and 5 <= length[2] <= 11 and sum(length) < SEQ
    ranks = row["ranked"] + row["new_ranked"]
    winner = max(range(len(ranks)), key=ranks.__getitem__)
    assert row["indices"]["branches"] == winner
    assert row["outputs"]["branches"] == (row["old_pool"] + row["new_pool"])[winner]
