"""Low-rank adaptation for spotting synthetic replacements in ROCStories.

Inference consumes the same soft, pre-decision distributions as the original
selector. Synthetic negatives and the gold endings that produced them belong
only to the supervised training and corruption benchmark.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from continuous import MASK, autocast, layout
from quality import ELECTRA, ELECTRA_REV, SoftReadout, sequence_inputs

RANK = 8
PRIOR_SHA = "9cd3c52a69b543e511f52090fa5c8b878a36db81add3fe7d8b2f71d53356f436"


class Projection(nn.Module):
    """A frozen linear map and a rank-r residual. Zero initialization preserves the base."""
    def __init__(self, base, rank):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)
        self.scale = 16.0 / rank

    def forward(self, x):
        base = self.base(x)
        return base + self.scale * self.up(self.down(x)).to(base.dtype)


def attach(model, rank=RANK):
    """Handle both HF query/value and q_proj/v_proj names without guessing the depth."""
    if any(isinstance(m, Projection) for m in model.modules()):
        raise ValueError("Adapter already attached")
    model.requires_grad_(False)
    pairs = {"query": "q", "q_proj": "q", "value": "v", "v_proj": "v"}
    targets = []
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in pairs and isinstance(module, nn.Linear):
            targets.append((name, module, pairs[leaf]))
    n = model.config.num_hidden_layers
    if any(sum(p[2] == k for p in targets) != n for k in ("q", "v")):
        raise ValueError(f"Expected {n} query and value projections, found {[t[0] for t in targets]}")
    for path, layer, _ in targets:
        parent, leaf = path.rsplit(".", 1)
        setattr(model.get_submodule(parent), leaf, Projection(layer, rank))
    return model


def factors(model):
    # Canonical layer order makes the small checkpoint portable across Transformers releases.
    found = {}
    for name, module in model.named_modules():
        if isinstance(module, Projection):
            leaf = name.rsplit(".", 1)[-1]
            role = "q" if leaf in ("query", "q_proj") else "v"
            index, = [int(k) for k in name.split(".") if k.isdigit()]
            for attr in ("down", "up"):
                key = f"{index}.{role}.{attr}"
                if key in found:
                    raise ValueError(key)
                found[key] = getattr(module, attr).weight
    if len(found) != 4 * model.config.num_hidden_layers:
        raise ValueError("Incomplete adapter")
    return found


def restore(model, checkpoint):
    saved = torch.load(Path(checkpoint), weights_only=True, map_location="cpu")
    config = saved["config"]
    if (config["model"], config["revision"], config["prior_sha256"], config["rank"]) != (
            ELECTRA, ELECTRA_REV, PRIOR_SHA, RANK):
        raise ValueError("Adapter trained for a different model")
    weights = saved["adapter"]
    params = factors(attach(model))
    if params.keys() != weights.keys():
        raise ValueError("Mismatched adapter keys")
    with torch.no_grad():
        for key, param in params.items():
            value = weights[key]
            if value.shape != param.shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid weight {key}")
            param.copy_(value)
    return model.requires_grad_(False).eval()


def token_logits(detector, x, vectors, span):
    args = sequence_inputs(detector.get_input_embeddings(), x, vectors, span, separator=False)
    return detector(**args).logits[:, x.shape[1]:].float()


def penalty(z, active):
    """Use exactly the same token aggregation as the original ELECTRA component."""
    n = active.sum(-1).clamp_min(1)
    nll = F.softplus(z) * active
    rate = (z.sigmoid() * active).sum(-1) / n
    return 3 * nll.sum(-1) / n + .5 * nll.topk(3, dim=-1).values.mean(-1) + 2 * rate


@torch.no_grad()
def inspect_soft(detector, x, logits, lengths):
    soft = SoftReadout.from_logits(logits, lengths)
    with autocast(x.device):
        z = token_logits(detector, x, soft.embed(detector.get_input_embeddings()), soft.content | soft.stop)
    return z.masked_fill(~soft.content, -torch.inf), penalty(z, soft.content)


@torch.no_grad()
def synthetic(prior, x, y, lengths, *, rate=None, omit_second=None):
    """Generate plausible substitutions at concealed training positions.

    Both the detector's real and altered inputs use ordinary embeddings. Masks,
    corruption rates and the teacher prompt are never shown to the detector.
    """
    active, stop, code = layout(lengths, y.shape[1])
    allowed = active & (code % 3 != 0) & (y >= 999)
    noise = torch.rand(y.shape, device=y.device)
    if rate is None:
        rate = .05 + .42 * torch.rand((len(x), 1), device=x.device).square()
    least = noise.masked_fill(~allowed, 2.).amin(-1, keepdim=True)
    hidden = allowed & ((noise < rate) | (noise == least))
    masked = prior.embed(y.masked_fill(hidden, MASK))
    # Sometimes withhold the last sentence so a fluent replacement misses a fact.
    if omit_second is None:
        omit_second = torch.rand((len(x), 1), device=x.device) < .35
    terminal = (x == 1012) | (x == 1029) | (x == 999)
    past_first = (terminal.long().cumsum(-1) - terminal.long()) > 0
    context = x.masked_fill(past_first & (x != 102) & omit_second, 0)
    with autocast(x.device):
        h = prior.features(context, masked, active | stop, code)
        logits = prior.net.cls(h[hidden])
    scores, ids = logits[:, 999:].topk(48, dim=-1)
    gumbel = -torch.log(-torch.log(torch.rand(scores.shape, device=x.device).clamp(1e-6, 1 - 1e-6)))
    draw = (scores.float() / .82 + gumbel).argmax(-1, keepdim=True)
    altered = y.clone()
    altered[hidden] = ids.gather(-1, draw).flatten() + 999
    return altered, active, stop


def paired_logits(detector, x, y, altered, active, stop):
    table = detector.get_input_embeddings()
    batch = table(torch.cat((y, altered), dim=0))
    z = token_logits(detector, x.repeat(2, 1), batch, (active | stop).repeat(2, 1))
    return z.chunk(2, dim=0)


def paired_loss(clean, noisy, changed, active):
    """Token detection plus a paired preference for the intact story."""
    token_loss = F.binary_cross_entropy_with_logits(noisy, changed.float(), reduction="none")
    token_loss = ((token_loss + .25 * F.softplus(clean)) * active).sum() / active.sum().clamp_min(1)
    gap = penalty(noisy, active) - penalty(clean, active)
    usable = changed.any(1)
    ranking = (F.softplus(-gap) * usable).sum() / usable.sum().clamp_min(1)
    return token_loss + .18 * ranking
