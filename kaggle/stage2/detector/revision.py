"""One parallel reconsideration of at most two suspect embedding positions.

No continuation, external length, reference or decoded candidate is an input.
All baseline and revised choices are fixed before building any output strings.
"""
import math
import time

import torch

from continuous import MASK, SEQ, autocast, decode_logits, encode_prompt, encode_state, layout
from fusion import evidence, project
from parallel import text_from_ids
from quality import SoftReadout, score, score_features
from token_detector import inspect_soft

DETECTOR_WEIGHT = .90
MIN_RISK = .25
MIN_GAIN = .15
DRAWS = 32
WEIGHT = 14


def locations(risk, lengths):
    """Avoid sentence ends, padding, the stop symbol and adjacent concurrent changes."""
    content, _, code = layout(lengths, risk.size(1))
    allowed = content & (code % 3 != 0) & (risk >= MIN_RISK)
    positions = torch.arange(risk.size(1), device=risk.device)[None]
    chosen = torch.zeros_like(content)
    for _ in range(2):
        point = risk.masked_fill(~allowed, -torch.inf).argmax(1, keepdim=True)
        chosen |= allowed & (positions == point)
        allowed &= (positions - point).abs() > 1
    return chosen


def propose(prior, x, states, lengths, chosen, logits):
    """Use one conditional masked pass. Replacements stay in the shared embedding basis."""
    content, stop, code = layout(lengths, SEQ)
    if not chosen.any():
        return states
    masked = torch.where(chosen.unsqueeze(-1), prior.embed(torch.full_like(x, MASK)), states)
    with autocast(x.device):
        h = prior.features(x, masked, content | stop, code)
        v = prior.net.cls(h[chosen]).float()
    # Keep special tokens and new sentence-ending punctuation out of interior edits.
    top, index = v[:, 999:].topk(48, dim=-1)
    index += 999
    top = top.masked_fill((index == 1012) | (index == 999) | (index == 1029), -torch.inf)
    old = SoftReadout.from_logits(logits, lengths)
    for side in (-1, 1):
        neighbor = old.indices.roll(side, dims=1)[chosen]
        mass = (old.probability * content.unsqueeze(-1)).roll(side, dims=1)[chosen]
        top -= 3.3 * ((index[:, :, None] == neighbor[:, None, :]) * mass[:, None, :]).sum(-1)
    weights = .96 * (top / .17).softmax(-1) + .04 * (top / .65).softmax(-1)
    replacement = (prior.embed(index) * weights.unsqueeze(-1)).sum(1)
    new_state = states.clone()
    new_state[chosen] = replacement.to(new_state.dtype)
    assert torch.isfinite(new_state).all()
    return new_state


def readout(pipe, x, states, lengths):
    """Frozen Stage 1, the original two natural-velocity steps and the common readout."""
    with autocast(x.device):
        c = encode_prompt(x[:1], pipe.encoder, pipe.decoder).expand(len(x), -1, -1)
        latent = encode_state(x, states, lengths, pipe.encoder, pipe.decoder)
        z = pipe.flow(c.float(), latent.float(), strength=1., steps=2)
        raw = decode_logits(c, z, pipe.decoder)
    basis = pipe.encoder.get_input_embeddings().weight
    support = evidence(states, basis, layout(lengths, SEQ)[0])
    return raw.float().add(support, alpha=WEIGHT)


def assess(pipe, detector, x, logits, lengths):
    features = score_features(x, logits, lengths, pipe.judge, pipe.electra)
    joint = score(features, "joint")
    z, cost = inspect_soft(detector, x, logits, lengths)
    return joint, joint - DETECTOR_WEIGHT * cost, z.sigmoid()


def decide(primary, adapted, updated_primary, updated_adapted, changed):
    # A high adapter score alone cannot overrule a worse original score.
    accept = changed & (updated_primary >= primary) & (updated_adapted >= adapted + MIN_GAIN)
    values = dict(original=primary, detected=adapted,
                  revision=torch.where(accept, updated_adapted, adapted))
    if not all(torch.isfinite(v).all() for v in (*values.values(), updated_primary, updated_adapted)):
        raise ValueError("Bad selector score")
    return {k: int(v.argmax()) for k, v in values.items()}, accept, values


@torch.inference_mode()
def run(pipe, detector, prompt, seed, draws=DRAWS):
    if not prompt.strip() or len(pipe.tok.encode(prompt, add_special_tokens=False)) > 30:
        raise ValueError("The opening must have 1 to 30 BERT word pieces")
    if not pipe.adapted or detector.training or not 1 <= draws <= DRAWS:
        raise ValueError("Requires the frozen event pipeline and a trained detector in evaluation mode")
    start = time.monotonic()
    first = project(pipe, [prompt], "together", seed, 0, draws, ablation=True)
    x, lengths, states = first.prompt_ids, first.lengths, first.vectors
    assert x.eq(x[:1]).all()
    original = first.logits(WEIGHT)
    del first
    before = time.monotonic()
    base, ranked, risk = assess(pipe, detector, x, original, lengths)
    chosen = locations(risk, lengths)
    changed = chosen.any(-1)
    revised = original.clone()
    next_base, next_ranked = base.clone(), ranked.clone()
    if changed.any():
        new_states = propose(pipe.prior, x[changed], states[changed], lengths[changed],
                             chosen[changed], original[changed])
        candidate = readout(pipe, x[changed], new_states, lengths[changed])
        a, b, _ = assess(pipe, detector, x[changed], candidate, lengths[changed])
        next_base[changed], next_ranked[changed] = a, b
        revised[changed] = candidate
    winners, accept, values = decide(base, ranked, next_base, next_ranked, changed)
    # All three methods have now made their decisions. No tokens feed back into the model.
    sizes = lengths.sum(-1).tolist()

    def texts(output):
        return [text_from_ids(pipe.tok, ids, n) for ids, n in
                zip(output.argmax(-1).tolist(), sizes, strict=True)]

    originals = texts(original)
    proposals = texts(revised)
    revised_pool = [b if ok else a for a, b, ok in zip(originals, proposals, accept.tolist(), strict=True)]
    selected = {k: (revised_pool if k == "revision" else originals)[j] for k, j in winners.items()}
    return dict(prompt=prompt, seed=seed, original_pool=originals, proposal_pool=proposals,
                revisited=[r.nonzero().flatten().tolist() for r in chosen], accepted=accept.tolist(),
                lengths=lengths.tolist(), indices=winners, outputs=selected,
                scores={k: v.tolist() for k, v in values.items()},
                next_base=next_base.tolist(), next_ranked=next_ranked.tolist(),
                seconds=time.monotonic() - start, selection_seconds=time.monotonic() - before)


def check(row, prompt, seed, draws=DRAWS):
    assert row["prompt"] == prompt and row["seed"] == seed
    assert set(row["scores"]) == set(row["indices"]) == set(row["outputs"]) == {"original", "detected", "revision"}
    assert all(len(row[k]) == draws for k in ("lengths", "original_pool", "proposal_pool",
               "accepted", "revisited", "next_base", "next_ranked"))
    raw, tuned = row["scores"]["original"], row["scores"]["detected"]
    for key, scores in row["scores"].items():
        assert len(scores) == draws and all(math.isfinite(x) for x in scores)
        j = max(range(draws), key=scores.__getitem__)
        assert j == row["indices"][key]
        pool = "proposal_pool" if key == "revision" and row["accepted"][j] else "original_pool"
        assert row["outputs"][key] == row[pool][j]
    for i, cols in enumerate(row["revisited"]):
        a, b, c = row["lengths"][i]
        assert len(cols) <= 2 and all(0 <= k < a + b + c and k + 1 not in (a, a+b, a+b+c) for k in cols)
        assert len(cols) < 2 or cols[1] - cols[0] > 1
        passed = bool(cols) and row["next_base"][i] >= raw[i] and (
            row["next_ranked"][i] >= (torch.tensor(tuned[i]) + MIN_GAIN).item())
        assert row["accepted"][i] == passed
        assert row["scores"]["revision"][i] == (row["next_ranked"][i] if passed else tuned[i])
