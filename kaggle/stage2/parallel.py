"""Parallel generation and latent candidate selection. No reference data or evaluation models."""
import math
from dataclasses import dataclass

import torch

from continuous import (SEQ,SEP,MASK,autocast,layout,encode_prompt,encode_state,decode_logits)
from quality import score_features, score
from stories import prompt_ids


@dataclass(frozen=True)
class Recipe:
    method: str
    steps: int
    temperature: float
    guidance: float
    final_temperature: float = .57
    strength: float = 1.
    sweeps: int = 0
    margin: float = 1.5
    anchor: float = .43
    early: float = 0.


RECIPES = {
    "review": Recipe("spaced",16,.91,1.48,sweeps=1),
    "twice": Recipe("spaced",16,.91,1.48,sweeps=2,margin=.85,anchor=.27),
    "cascade": Recipe("spaced",16,.93,1.56,sweeps=1,margin=1.15,anchor=.34,early=1.7),
    "quick": Recipe("spaced",8,.90,1.47,sweeps=1,margin=1.15,anchor=.34),
    "base": Recipe("original",18,.86,1.25),
    "spaced": Recipe("spaced",16,.91,1.48),
    "fast": Recipe("spaced",8,.90,1.47),
    "strong": Recipe("spaced",16,1.00,1.90,.68),
    "steady": Recipe("spaced",16,.82,1.32,.50),
}


def fixed_noise(seed, offset, count, draws, device):
    """Same candidate for a row regardless of batch boundaries, including the last batch."""
    return torch.stack([torch.rand((SEQ,50),generator=torch.Generator().manual_seed(
                        (seed + i*100003 + j*1009)%(2**63-1)))
                        for i in range(offset,offset+count) for j in range(draws)]).to(device)


def spaced_positions(confidence, remaining, needed, limit):
    selected = torch.zeros_like(remaining)
    near = torch.zeros_like(remaining)
    for i in range(limit):
        priority = (confidence-near.float()*5.).masked_fill(~remaining|selected,-1e9)
        choose = torch.zeros_like(selected).scatter_(1,priority.argmax(1,keepdim=True),True)
        choose = choose & (needed>i)
        selected |= choose
        near[:,1:] |= choose[:,:-1]
        near[:,:-1] |= choose[:,1:]
    return selected


@torch.inference_mode()
def spaced_prior(net, x, noise, recipe):
    """Continuous soft embeddings with staggered confidence updates and late cooling.

    Each pass predicts all open slots together. A small distribution over word
    vectors is retained per position, so the update can penalize expected
    collisions without choosing any word or decoding an intermediate sentence.
    """
    b, steps = len(x),recipe.steps
    assert 1 <= steps <= 31 and not net.training
    lengths = net.choose_lengths(x,noise[:,0,-1:])
    content,stop,mark = layout(lengths,SEQ)
    state = net.embed(torch.where(content,MASK,torch.where(stop,SEP,0)))
    spans = (content|stop).repeat(2,1)
    marks = mark.repeat(2,1)
    blank = x.masked_fill(x.ne(101)&x.ne(SEP),0)
    conditions = torch.cat((x,blank))
    available = content.clone()
    size = content.sum(-1,keepdim=True)
    old_indices = torch.zeros((b,SEQ,4),dtype=torch.long,device=x.device)
    old_mass = torch.zeros((b,SEQ,4),device=x.device)
    gumbel = -torch.log(-torch.log(noise[:,:,:48].clamp(1e-6,1-1e-6)))
    for step in range(steps):
        progress = step/max(1,steps-1)
        guidance = (1-progress)*recipe.guidance+progress*1.08
        temperature = recipe.temperature-(recipe.temperature-recipe.final_temperature)*progress**1.6
        with autocast(x.device):
            hidden = net.features(conditions,state.repeat(2,1,1),spans,marks)
            a,b0 = net.net.cls(hidden).chunk(2)
            logits = torch.lerp(b0,a,guidance)
        logits[...,:999] = -1e4
        top,ix = logits.topk(48,-1)
        # Expected matches to neighboring positions in the current soft state.
        adjacent = sum(((ix[:,:,:,None]==old_indices.roll(j,1)[:,:,None,:]) *
                        old_mass.roll(j,1)[:,:,None,:]).sum(-1) for j in (-1,1))
        values = top.float() - 3.2*adjacent
        post = (values/temperature).softmax(-1)
        # Change the perturbation associated with each rank. This avoids conditioning a
        # late slot on the same unlucky low-confidence draw in every pass.
        random = gumbel.roll(7*step,-1)
        draw = ((values/temperature+random)/.17).softmax(-1)
        weights = .96*draw+.04*post
        proposal = (weights.unsqueeze(3)*net.embed(ix)).sum(2)
        reliability = (weights*post).sum(-1).clamp_min(1e-7).log()+.31*noise[:,:,-2]
        if recipe.early:
            # Earlier clauses get a head start. Every position is still predicted in parallel.
            reliability=reliability-recipe.early*(mark>3).float()-recipe.early*(mark>6).float()
        needed = (size*(step+1)+steps-1)//steps-(content&~available).sum(1,keepdim=True)
        accept = spaced_positions(reliability,available,needed,math.ceil(31/steps))
        state = torch.where(accept.unsqueeze(2),proposal,state)
        mass,entries = weights.topk(4,-1)
        old_indices = torch.where(accept.unsqueeze(2),ix.gather(2,entries),old_indices)
        old_mass = torch.where(accept.unsqueeze(2),mass,old_mass)
        available &= ~accept
    assert not available.any()
    if recipe.sweeps:
        from reconsider import reconsider
        state=reconsider(net,x,state,lengths,old_indices,old_mass,noise,recipe)
    return state,lengths


def text_from_ids(tok, values, cap):
    ids=values[:cap]
    if SEP in ids:
        ids=ids[:ids.index(SEP)]
    return tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)


def pick_indices(features, draws, modes):
    keys = {"single":torch.zeros((len(next(iter(features.values())))//draws,),
                                 dtype=torch.long, device=next(iter(features.values())).device)}
    for mode in modes:
        scores = score(features,mode).view(-1,draws)
        assert torch.isfinite(scores).all()
        for n in (4,8,16,32,64):
            if n<=draws:
                keys[f"{mode}{n}"]=scores[:,:n].argmax(-1)
        keys[f"{mode}{draws}"]=scores.argmax(-1)
    return keys


class Pipeline:
    def __init__(self,tok,encoder,decoder,prior,flow,judge=None,electra=None):
        self.tok,self.encoder,self.decoder=tok,encoder,decoder
        self.prior,self.flow,self.judge,self.electra=prior,flow,judge,electra
        self.device=next(prior.parameters()).device

    @torch.inference_mode()
    def predict(self,prompts,seed=72,offset=0,draws=16,recipe="spaced",
                modes=("joint","fluency","coherence","structure"),audit=False):
        if not prompts or any(not p.strip() for p in prompts):
            raise ValueError("An opening is required for each story.")
        if not 1 <= draws <= 64:
            raise ValueError("Use 1–64 candidates.")
        settings=RECIPES[recipe] if isinstance(recipe,str) else recipe
        x0=prompt_ids(self.tok,prompts).to(self.device)
        x=x0.repeat_interleave(draws,dim=0)
        noise=fixed_noise(seed,offset,len(prompts),draws,self.device)
        if settings.method=="original":
            states,lens=self.prior.sample(x,steps=settings.steps,noise=noise,
                temperature=settings.temperature,guidance=settings.guidance)
        elif settings.method=="spaced":
            states,lens=spaced_prior(self.prior,x,noise,settings)
        else:
            raise ValueError(settings.method)
        # Only continuous states cross the generator / Stage 1 boundary.
        with autocast(self.device):
            prefix=encode_prompt(x0,self.encoder,self.decoder).repeat_interleave(draws,0)
            z=encode_state(x,states,lens,self.encoder,self.decoder)
            refined=self.flow(prefix.float(),z.float(),strength=settings.strength)
            logits=decode_logits(prefix,refined,self.decoder)
        f=score_features(x,logits,lens,self.judge,self.electra)
        picks=pick_indices(f,draws,modes)
        # Selection is over soft states. Word-level argmax only occurs after the choices are final.
        picked={k:v.tolist() for k,v in picks.items()}
        results=[]
        plan=lens.tolist()
        if audit:
            audit_words=logits.argmax(-1).tolist()
            values={k:v.tolist() for k,v in f.items()}
        for i,p in enumerate(prompts):
            key={k:v[i] for k,v in picked.items()}
            j0=i*draws
            result=dict(prompt=p,selected=key)
            if audit:
                all_rows=[dict(text=text_from_ids(self.tok,audit_words[j],sum(plan[j])),plan=plan[j],
                            features={k:round(v[j],6) for k,v in values.items()})
                          for j in range(j0,j0+draws)]
                result["candidates"]=all_rows
                result.update({k:all_rows[n]["text"] for k,n in key.items()})
            else:
                decoded={n:text_from_ids(self.tok,logits[j0+n].argmax(-1).tolist(),sum(plan[j0+n]))
                         for n in set(key.values())}
                result.update({k:decoded[n] for k,n in key.items()})
            results.append(result)
        return results
