"""Generate jointly in two vocabularies without constructing a text draft.

Every unfinished slot in all three sentences is scored at once by both
priors. The same convex weights update two aligned embedding states. Only the
BERT state enters the original Stage 1 and two natural-velocity steps.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "detector")]
import runtime  # The ROCStories configuration must precede all imports of the flow.
from stage2_config import LATENT_DIM, PROMPT_LEN, MAX_SEQ_LEN
if (LATENT_DIM, PROMPT_LEN, MAX_SEQ_LEN) != (768, 32, 64):
    raise RuntimeError("The original ROCStories runtime must load before the flow module")
import torch
from torch.nn import functional as F

from block_model import MASK as QMASK, EOS, WIDTH
from continuous import MASK, SEP, layout
from parallel import fixed_noise, text_from_ids
from revision import assess, readout
from stories import prompt_ids


@dataclass(frozen=True)
class Mix:
    block_weight: float = .60
    steps: int = 14
    start_temp: float = .77
    end_temp: float = .58
    repeats: float = .65
    bias: float = .30
    copy_guard: float = 0.
    prefill: bool = False

    def check(self):
        if not (0 <= self.block_weight <= 1 and 1 <= self.steps <= 24 and
                0 < self.end_temp <= self.start_temp <= 2 and 0 <= self.repeats <= 4 and
                0 <= self.copy_guard <= 3 and -3 <= self.bias <= 3):
            raise ValueError("Invalid mixture settings")


def kinds(code, prefill=False):
    pos = torch.arange(WIDTH, device=code.device)[None]
    return torch.where(pos == 0, int(prefill), torch.where(code % 3 == 1, 1, 2))


def distribution(bert, qwen, group, block, mix):
    """Compute common-vocabulary scores for each slot, keeping only 48 for its state."""
    logits = bert.new_empty((len(group), 48))
    bi = group.new_empty(logits.shape)
    qi = torch.empty_like(bi)
    for role, ((b_index, q_index), head) in enumerate(zip(block.vocab, block.heads, strict=True)):
        where = group == role
        if not where.any():
            continue
        left = bert[where][:, b_index]
        if mix.block_weight:
            right = F.linear(qwen[where], head)
            both = torch.lerp(left, right, mix.block_weight)
        else:
            both = left
        values, candidates = both.topk(48, dim=-1)
        logits[where] = values
        bi[where] = b_index[candidates]
        qi[where] = q_index[candidates]
    return logits, bi, qi


def copy_cost(x, occupied, probabilities, remaining, candidates):
    """Expected two-, three- and four-token matches to visible local context.

    No isolated word pays any cost. The comparison stops at sentence breaks
    because terminal symbols are never included in the occupied word masses.
    The input has separator and padding gaps at both ends.
    """
    depth = occupied.size(-1)
    source = F.pad(x.unsqueeze(-1), (0, depth - 1))
    active = x.ge(1996) | ((x >= 1037) & (x <= 1062))
    prompt_p = F.pad(active.float().unsqueeze(-1), (0, depth - 1))
    keys = torch.cat((source, occupied), 1)
    mass = torch.cat((prompt_p, probabilities), 1)
    equal = occupied[:, :, None, :, None] == keys[:, None, :, None, :]
    overlap = (equal * probabilities[:, :, None, :, None] * mass[:, None, :, None, :]).sum((-1, -2))
    # For each missing slot and potential repeated word, align nearby words
    # with the same relative positions in a previous span. Pad instead of wrapping.
    n, width = overlap.shape[1:]
    padded = F.pad(overlap, (3, 3, 3, 3))

    def context(d):
        return padded[:, 3+d:3+d+n, 3+d:3+d+width][remaining]

    left, right = context(-1), context(1)
    ll, rr = left * context(-2), right * context(2)
    pair = torch.maximum(left, right)
    triple = torch.maximum(torch.maximum(ll, rr), left * right)
    four = torch.maximum(torch.maximum(ll * context(-3), rr * context(3)),
                         torch.maximum(ll * right, left * rr))
    limit = x.shape[1]
    cost = 1.2 * pair + 2.4 * triple + 2.7 * four
    cost[:, :limit] = .35 * pair[:, :limit] + 1.9 * triple[:, :limit] + 3.0 * four[:, :limit]
    batch = remaining.nonzero(as_tuple=True)[0]
    repeated = (candidates[:, :, None, None] == keys[batch, None])
    prob = (repeated * mass[batch, None]).sum(-1)
    return (prob * cost[:, None]).amax(-1)


def targets(remaining, capacity, priority, step, steps):
    # Keep at least one slot for future rounds when possible.
    target = (capacity * (step + 1) + steps - 1) // steps
    required = target - (capacity - remaining.sum(1, keepdim=True))
    order = priority.masked_fill(~remaining, -torch.inf).argsort(1, descending=True).argsort(1)
    return remaining & (order < required)


def initialize(prior, block, lengths):
    content, stop, code = layout(lengths, WIDTH)
    active = content | stop
    remaining = content & (code % 3 != 0)
    ids = torch.where(remaining, MASK, torch.where(stop, SEP, torch.where(content, 1012, 0)))
    qids = torch.where(remaining, QMASK, torch.where(stop, EOS, block.period))
    return prior.embed(ids), block.embed(qids), active, code, remaining


@torch.inference_mode()
def generate_states(prior, block, x, opening, noise, mix):
    mix.check()
    count = len(x)
    assert x.device.type == "cpu" and noise.shape == (count, WIDTH, 50) and not prior.training
    assert x.eq(x[:1]).all()
    lengths = prior.choose_lengths(x, noise[:, 0, -1:]).clamp_max(11)
    assert (lengths.sum(1) < WIDTH).all() and (lengths >= 5).all()
    state, q_state, active, code, remaining = initialize(prior, block, lengths)
    prefix = block.prefix(opening, count, mix.prefill) if mix.block_weight else None
    category = kinds(code, mix.prefill)
    occupied = torch.zeros((count, WIDTH, 6), dtype=torch.long)
    probabilities = torch.zeros_like(occupied, dtype=torch.float)
    seen = torch.zeros((count, prior.net.config.vocab_size))
    capacity = remaining.sum(1, keepdim=True)
    gumbel = -torch.log(-torch.log(noise[..., :48].clamp(1.e-6, 1. - 1.e-6)))
    confidence = torch.zeros_like(remaining, dtype=torch.float)
    mass = torch.zeros_like(confidence)
    appearances = torch.zeros_like(remaining, dtype=torch.int32)
    for step in range(mix.steps):
        if not remaining.any():
            break
        h = prior.features(x, state, active, code)
        b = prior.net.cls(h[remaining]).float()
        q = block.hidden(prefix, q_state, active)[remaining] if prefix else None
        raw, ib, iq = distribution(b, q, category[remaining], block, mix)
        neighbors = 0.
        for delta in (-1, 1):
            adjacent = occupied.roll(delta, 1)[remaining]
            prob = probabilities.roll(delta, 1)[remaining]
            neighbors += ((ib[..., None] == adjacent[:, None, :]) * prob[:, None, :]).sum(-1)
        batch, _ = remaining.nonzero(as_tuple=True)
        cost = (ib >= 2500).float() + .20 * ((ib >= 1996) & (ib < 2500)).float()
        repeats = seen[batch[:, None], ib].clamp(max=3.)
        progress = step / max(1, mix.steps - 1)
        temperature = mix.start_temp + (mix.end_temp - mix.start_temp) * progress
        values = raw - 3.3 * neighbors - mix.repeats * cost * repeats
        if mix.copy_guard:
            values -= mix.copy_guard * copy_cost(x, occupied, probabilities, remaining, ib)
        scaled = values / temperature
        post = scaled.softmax(-1)
        draw = ((scaled + gumbel.roll(7 * step, -1)[remaining]) / .17).softmax(-1)
        weights = .96 * draw + .04 * post
        priority = torch.full_like(remaining, -torch.inf, dtype=torch.float)
        certainty = (post * weights).sum(-1).clamp_min(1.e-7).log()
        sentence = (code[remaining] - 1) // 3
        priority[remaining] = certainty + .23 * noise[..., -2][remaining] - mix.bias * sentence
        chosen = targets(remaining, capacity, priority, step, mix.steps)
        accepted = chosen[remaining]
        # Mixtures address both tables directly. No projection to a single word ID.
        w = weights[accepted]
        bid = ib[accepted]
        qid = iq[accepted]
        state[chosen] = (w.unsqueeze(-1) * prior.embed(bid)).sum(1)
        q_state[chosen] = (w.unsqueeze(-1) * block.embed(qid)).sum(1)
        peaks, ranks = w.topk(6, dim=1)
        occupied[chosen] = bid.gather(1, ranks)
        probabilities[chosen] = peaks
        seen.index_put_((batch[accepted, None].expand_as(bid), bid), w, accumulate=True)
        confidence[chosen] = certainty[accepted]
        mass[chosen] = peaks[:, 0]
        appearances[chosen] += 1
        remaining &= ~chosen
    assert not remaining.any() and torch.equal(appearances > 0, (code % 3 != 0))
    assert appearances.max() == 1 and torch.isfinite(state).all()
    return state, lengths, (confidence.sum(1) / capacity.flatten()), (mass.sum(1) / capacity.flatten())


@torch.inference_mode()
def run(pipe, detector, block, opening, seed, draws, mix=Mix()):
    if not 1 <= draws <= 32 or not pipe.adapted or detector.training:
        raise ValueError("Expected 1 to 32 draws and the frozen adapted pipeline")
    if not opening.strip() or len(pipe.tok.encode(opening, add_special_tokens=False)) > 30:
        raise ValueError("Use an opening with 1 to 30 word pieces")
    t0 = time.monotonic()
    x = prompt_ids(pipe.tok, [opening]).repeat_interleave(draws, 0)
    noise = fixed_noise(seed, 0, 1, draws, x.device)
    states, lengths, confidence, mass = generate_states(pipe.prior, block, x, opening, noise, mix)
    output = readout(pipe, x, states, lengths)
    primary, adjusted, _ = assess(pipe, detector, x, output, lengths)
    assert all(v.isfinite().all() for v in (primary, adjusted, confidence, mass))
    scores = dict(joint=primary.tolist(), detected=adjusted.tolist())
    indices = dict(joint=int(primary.argmax()), detected=int(adjusted.argmax()))
    # Only now, after both decisions, can BERT words be read out.
    words = [text_from_ids(pipe.tok, tokens, n) for tokens, n in
             zip(output.argmax(-1).tolist(), lengths.sum(-1).tolist(), strict=True)]
    return dict(prompt=opening, seed=seed, pool=words, scores=scores, indices=indices,
                lengths=lengths.tolist(), confidence=confidence.tolist(), mass=mass.tolist(),
                seconds=time.monotonic() - t0)
