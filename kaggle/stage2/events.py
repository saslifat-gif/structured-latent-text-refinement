"""Overlapping soft sentence updates. Only the opening and random numbers enter inference."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from continuous import MASK,SEP,SEQ,autocast,layout


@dataclass(frozen=True)
class EventPlan:
    delay:int=4
    temperature:float=.85
    final_temperature:float=.61
    repeat:float=.55
    cap:int=10
    steps:int=18
    method:str="events"
    strength:float=1.
    sweeps:int=0


PLANS={
    "overlap":EventPlan(),
    "blocks":EventPlan(delay=6),
    "cool":EventPlan(delay=5,temperature=.77,final_temperature=.53,repeat=.67),
    "open":EventPlan(delay=2,temperature=.92,final_temperature=.69,repeat=.45,cap=13),
    "together":EventPlan(delay=0,temperature=.82,final_temperature=.60,repeat=.60,cap=11)
}


def schedule(lengths,recipe):
    """Number of slots to accept per sentence per round. A delay of six separates the thirds."""
    width=recipe.steps-2*recipe.delay
    if not 0<=recipe.delay<=width or width<1:
        raise ValueError("A delay cannot outlast a sentence update window.")
    t=torch.arange(recipe.steps+1,device=lengths.device)[:,None,None]
    start=recipe.delay*torch.arange(3,device=lengths.device)[None,None,:]
    progress=(t-start).clamp(0,width)
    counts=(lengths[None]*progress+width-1)//width
    return counts.diff(dim=0)


def select_positions(priority,remaining,membership,counts):
    # Sort positions within each clause. These are location indices, never vocabulary decisions.
    scores=priority.unsqueeze(-1).masked_fill(~(remaining.unsqueeze(-1)&membership),-1e6)
    ranks=scores.argsort(dim=1,descending=True).argsort(dim=1)
    return ((ranks<counts[:,None,:])&membership).any(-1)&remaining


def mask_events(content,codes,random,delay,progress):
    # q is the visible fraction per sentence at a random point on the generation path.
    group=(codes-1).clamp_min(0)//3
    q=((progress-group*delay)/(1.-2*delay)).clamp(0.,1.)
    hidden=(random>=q)&content
    # Always leave something to predict, even at the last time point.
    fallback=(random.masked_fill(~content,-2.)+group*.5).argmax(1,keepdim=True)
    hidden=hidden|(~hidden.any(1,keepdim=True)&torch.zeros_like(hidden).scatter_(1,fallback,True))
    # Focus on the active clause. Completely unseen future clauses receive a smaller loss.
    importance=(.15+.85*((q>0)|(group==0)).float())*hidden
    return hidden,importance/importance.sum(1,keepdim=True)


def event_loss(prior,x,y,lens):
    """Training-only supervised continuation denoising with 0, 4, 5 or 6 rounds of delay."""
    content,stop,codes=layout(lens,y.size(1))
    b=len(y)
    u=torch.rand((b,1),device=y.device)
    delay=torch.where(u<.16,0.,torch.where(u<.64,4.,torch.where(u<.82,5.,6.)))/18.
    progress=torch.rand((b,1),device=y.device)
    hidden,weight=mask_events(content,codes,torch.rand(y.shape,device=y.device),delay,progress)
    clean=prior.embed(y)
    jitter=.13*torch.rand((*y.shape,1),device=y.device)**2
    visible=torch.lerp(clean,clean.roll(1,0),jitter*content.unsqueeze(-1))
    masked=prior.embed(torch.full_like(y,MASK))
    states=torch.where(hidden.unsqueeze(-1),masked,visible)
    h=prior.features(x,states,content|stop,codes)
    scores=prior.net.cls(h[hidden]).float()
    ce=F.cross_entropy(scores,y[hidden],reduction="none")
    return (ce*weight[hidden]).sum()/b


@torch.inference_mode()
def sample_events(net,x,noise,recipe):
    if net.training:
        raise ValueError("Sampling requires eval mode.")
    lengths=net.choose_lengths(x,noise[:,0,-1:]).clamp_max(recipe.cap)
    content,stop,code=layout(lengths,SEQ)
    state=net.embed(torch.where(content,MASK,torch.where(stop,SEP,0)))
    remaining=content.clone()
    membership=(code.unsqueeze(-1)-1)//3==torch.arange(3,device=x.device)
    counts=schedule(lengths,recipe)
    gumbel=-torch.log(-torch.log(noise[:,:,:48].clamp(1e-6,1.-1e-6)))
    old_ids=torch.zeros((*content.shape,4),device=x.device,dtype=torch.long)
    old_mass=torch.zeros_like(old_ids,dtype=torch.float32)
    vocabulary=net.net.config.vocab_size
    seen=torch.zeros((len(x),vocabulary),device=x.device)
    recorded=torch.zeros_like(content,dtype=torch.float32)
    for i in range(recipe.steps):
        # All three sentences always share bidirectional context. No word is hard-decoded here.
        with autocast(x.device):
            h=net.features(x,state,content|stop,code)
            logits=net.net.cls(h)
        logits[...,:999]=-1.e4
        raw,indices=logits.topk(48,-1)
        raw=raw.float()
        adjacent=sum(((indices[:,:,:,None]==old_ids.roll(j,1)[:,:,None,:])*
                      old_mass.roll(j,1)[:,:,None,:]).sum(-1) for j in (-1,1))
        frequency=seen.gather(1,indices.flatten(1)).view_as(raw)
        # Frequent function words and punctuation in the BERT vocabulary cost less to reuse.
        cost=(indices>=2500).float()+.20*((indices>=1996)&(indices<2500)).float()
        values=raw-3.3*adjacent-recipe.repeat*cost*frequency.clamp_max(3.)
        phase=i/(recipe.steps-1)
        temp=recipe.temperature+(recipe.final_temperature-recipe.temperature)*phase
        post=(values/temp).softmax(-1)
        draw=((values/temp+gumbel.roll(7*i,-1))/.17).softmax(-1)
        weights=.96*draw+.04*post
        confidence=(post*weights).sum(-1).clamp_min(1e-7).log()+.23*noise[:,:,-2]
        accept=select_positions(confidence,remaining,membership,counts[i])
        proposal=(weights.unsqueeze(-1)*net.embed(indices)).sum(-2)
        state=torch.where(accept.unsqueeze(-1),proposal,state)
        mass,rank=weights.topk(4,-1)
        old_ids=torch.where(accept.unsqueeze(-1),indices.gather(-1,rank),old_ids)
        old_mass=torch.where(accept.unsqueeze(-1),mass,old_mass)
        seen.scatter_add_(1,indices.flatten(1),(weights*accept.unsqueeze(-1)).flatten(1))
        recorded+=accept*(weights*raw.log_softmax(-1)).sum(-1)
        remaining &= ~accept
    assert not remaining.any()
    # Approximate support under the model's original top-48 posterior, before any penalty.
    evidence=.75*recorded.sum(-1)/lengths.sum(-1)+.25*recorded.topk(3,largest=False).values.mean(-1)
    return state,lengths,evidence
