"""Matched to DraftFree v2. Only the initial distribution is changed for flow fitting."""
import hashlib
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from pilot_common import (B, batch, condition, decode, device, encode, logits, nval, pairs,
                          smoke, steps)
from prior import fit_prior
from stage2_riemannian import FlowNet, MetricNet, natural_velocity

flow = FlowNet(768, hidden_dim=256, depth=3).to(device)
metric = MetricNet(768, hidden_dim=192).to(device)
params = list(flow.parameters()) + list(metric.parameters())
opt = torch.optim.AdamW(params, lr=.0002)
pos = torch.linspace(0, 1, 32, device=device)[None].expand(B, -1)


def velocity(z, t, c):
    return natural_velocity(flow, metric, z, t.expand_as(pos), c, pos)


@torch.no_grad()
def generate(x, eps, temperature=1.0, ode_steps=8):
    c = condition(x)
    z = prior.sample(c, eps, temperature)
    for i in range(ode_steps):
        v, _ = velocity(z, pos.new_full((len(x), 1), i/ode_steps), c)
        z = z + v/ode_steps
    return logits(c, z).argmax(-1)


@torch.no_grad()
def evaluate(step):
    flow.eval()
    metric.eval()
    rng = torch.Generator(device=device).manual_seed(72)
    records, checks = [], []
    hits = total = 0
    for j in range(0, nval, B):
        rows = valid[j:j+B]
        x, y = batch(rows)
        eps = torch.randn((B, 32, 768), generator=rng, device=device)
        out = generate(x, eps)
        shuffled = generate(x.roll(1, 0), eps)
        raw = generate(x, eps, ode_steps=0)
        mean = generate(x, eps, temperature=0.)
        # All continuations above are generated before constructing oracle latents.
        true = encode(torch.cat((x, y), 1))[:, 32:]
        c = condition(x)
        oracle = logits(c, true).argmax(-1)
        checks.append([prior.nll(c, true).item(), prior.nll(c.roll(1, 0), true).item(),
                       (.5*(true/.28).square().mean()).item()+math.log(.28)])
        hits += int(((oracle == y) & y.ne(0)).sum())
        total += int(y.ne(0).sum())
        for (p, r), a, b, s, m, o, y0 in zip(rows, out, shuffled, raw, mean, oracle, y):
            records.append(dict(prompt=p, generated=decode(a), shuffled_prompt_output=decode(b),
                                prior_only=decode(s), mean_start=decode(m), reference=r,
                                oracle=decode(o), reference_32=decode(y0), stopped=bool(a.eq(102).any())))
    words = [r["generated"].split() for r in records]
    grams = [g for w in words for g in zip(w, w[1:])]
    summary = dict(step=step, oracle_accuracy=hits/total,
                   nll_cond_shuffled_gaussian=torch.tensor(checks).mean(0).tolist(),
                   distinct2=len(set(grams))/max(len(grams), 1), empty=sum(not w for w in words)/nval,
                   stop_rate=sum(r["stopped"] for r in records)/nval,
                   prompt_change_rate=sum(r["generated"] != r["shuffled_prompt_output"] for r in records)/nval)
    print(summary, records[0]["generated"], flush=True)
    Path(f"samples-{step}.json").write_text(json.dumps(records, indent=2))
    Path(f"metrics-{step}.json").write_text(json.dumps(summary, indent=2))
    flow.train()
    metric.train()


@torch.no_grad()
def cache_training(rows):
    # Full precision, deterministic frozen encoders, never reuse joint latents as condition.
    c, end, y = [], [], []
    for j in range(0, len(rows), 128):
        x0, y0 = batch(rows[j:j+128])
        c.append(condition(x0))
        end.append(encode(torch.cat((x0, y0), 1))[:, 32:].contiguous())
        y.append(y0)
    return torch.cat(c), torch.cat(end), torch.cat(y)


valid = pairs("test", nval)
train = pairs("train", B if smoke else 16000)
fingerprints = [hashlib.sha256(json.dumps(rows).encode()).hexdigest() for rows in (valid, train)]
if not smoke:
    assert fingerprints == ["cd439df9c06df433089312016700a084e04b54809c05bf9d616fc3fc191549f7",
                            "47bf532c771d738f91de0bcbfba66459fa6c681a7d0cce93478a8fe6ada10d97"]
print("split checksums", fingerprints, flush=True)
cs, ends, ys = cache_training(train)
with torch.random.fork_rng(devices=[] if smoke else [0]):
    prior = fit_prior(cs, ends, 1 if smoke else 1000)
evaluate(0)
for step in range(1, steps+1):
    ix = random.sample(range(len(train)), B)
    c, end, y = cs[ix], ends[ix], ys[ix]
    start = prior.sample(c, torch.randn_like(end))
    t = torch.rand(B, 1, device=device)
    z = start + t.unsqueeze(-1)*(end-start)
    v, g = velocity(z, t, c)
    weight = torch.where(y.ne(0), 1., .1)
    fm = (((v-(end-start))*g.detach()).square().mean(-1)*weight).sum()/weight.sum()
    pred = z+(1-t.unsqueeze(-1))*v
    ce = F.cross_entropy(logits(c, pred).flatten(0, 1), y.flatten(), ignore_index=0)
    loss = fm+.02*ce+.001*g.log().square().mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    opt.step()
    if step == 1 or step % 100 == 0:
        print(step, dict(flow=fm.item(), decoder_ce=ce.item()), flush=True)
    if step % 500 == 0 or step == steps:
        torch.save(dict(prior=prior.state_dict(), flow=flow.state_dict(),
                        metric=metric.state_dict(), step=step, fingerprints=fingerprints),
                   "conditional.pt")
        evaluate(step)
