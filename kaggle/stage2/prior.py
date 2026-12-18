"""Prompt-conditioned diagonal Gaussian for the controlled initialization experiment."""
import torch
from torch import nn


class ConditionalPrior(nn.Module):
    def __init__(self, dim=768, width=256, length=32):
        super().__init__()
        self.register_buffer("centre", torch.zeros(1, length, dim))
        self.register_buffer("spread", torch.full_like(self.centre, .28))
        self.prompt = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.queries = nn.Parameter(torch.randn(1, length, width) * .2)
        self.blocks = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(width, 8, 3*width, dropout=.05, activation="gelu",
                                       batch_first=True, norm_first=True),
            2, norm=nn.LayerNorm(width))
        self.residual = nn.Linear(width, 2*dim)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, c):
        # Only isolated prompt encodings are visible here. No length / mask for the future.
        masked = c.abs().sum(-1).eq(0)
        h = self.blocks(self.queries.expand(len(c), -1, -1), self.prompt(c),
                        memory_key_padding_mask=masked)
        delta, scale = self.residual(h).chunk(2, -1)
        return self.centre + self.spread*delta, self.spread*torch.exp(.8*scale.tanh())

    def sample(self, c, eps, temperature=1.0):
        mean, std = self(c)
        return mean + temperature*std*eps

    def nll(self, c, target):
        mean, std = self(c)
        return (((target-mean)/std).square()*.5 + std.log()).mean()


def fit_prior(c, target, steps):
    """Fit on the training set, then freeze. Model all 32 slots, including the tail."""
    model = ConditionalPrior().to(c.device)
    sd, centre = torch.std_mean(target, dim=0, keepdim=True)
    model.centre.copy_(centre)
    model.spread.copy_(sd.clamp_min(.02))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(1, steps+1):
        ix = torch.randint(len(c), (min(len(c), 64),), device=c.device)
        loss = model.nll(c[ix], target[ix])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 250 == 0:
            print("prior", step, "train_nll_no_constant", round(loss.item(), 6), flush=True)
    return model.eval().requires_grad_(False)
