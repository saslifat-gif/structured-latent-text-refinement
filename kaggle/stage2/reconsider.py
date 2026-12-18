"""Additional masked updates inside the continuous prior.

Recheck separated positions against both neighbors after the first schedule.
There is no text readout, external judge or reference inside this loop.
"""
import torch
from continuous import MASK, SEQ, autocast, layout


def expected_neighbor_match(ix,old_ix,mass):
    # No wraparound at a live boundary. Position 31 can only be SEP or padding.
    return sum(((ix[:,:,:,None]==old_ix.roll(j,1)[:,:,None,:]) *
                mass.roll(j,1)[:,:,None,:]).sum(-1) for j in (-1,1))


def groups(content,noise,cycle):
    """Visit each slot once in four disjoint parallel groups, regardless of length."""
    phase = (4*noise[:,(cycle+1)%SEQ,-1:]).long().clamp_max(3)
    bucket = (torch.arange(SEQ,device=content.device)[None]+phase)%4
    for k in (0,2,1,3):
        yield content & (bucket==k)


@torch.inference_mode()
def reconsider(net,x,state,lengths,indices,mass,noise,settings):
    content,stop,mark=layout(lengths,SEQ)
    cond=torch.cat((x,x.masked_fill(x.ne(101)&x.ne(102),0)))
    active=(content|stop).repeat(2,1)
    code=mark.repeat(2,1)
    hidden=net.embed(torch.full_like(x,MASK))
    gumbel=-torch.log(-torch.log(noise[:,:,:48].clamp(1e-6,1-1e-6)))
    # Approximate a slot's previous predictive probability with its top-four
    # posterior support. This retains alternatives without choosing a token.
    for sweep in range(settings.sweeps):
        for j,current in enumerate(groups(content,noise,sweep)):
            masked=torch.where(current.unsqueeze(-1),hidden,state)
            with autocast(x.device):
                h=net.features(cond,masked.repeat(2,1,1),active,code)
                main,uncond=net.net.cls(h).chunk(2)
                raw=torch.lerp(uncond,main,1.11)
            raw[...,:999]=-1e4
            top,ix=raw.topk(48,dim=-1)
            v=top.float()-3.2*expected_neighbor_match(ix,indices,mass)
            prev=raw.gather(-1,indices).float()-3.2*expected_neighbor_match(indices,indices,mass)
            prev_mass=mass / mass.sum(-1,keepdim=True).clamp_min(1e-7)
            old=(prev+prev_mass.clamp_min(1e-9).log()).logsumexp(-1)
            post=(v/.60).softmax(-1)
            jitter=gumbel.roll(11+5*j+13*sweep,-1)
            mixture=.96*((v/.55+jitter)/.18).softmax(-1)+.04*post
            support=(mixture*post).sum(-1)
            gain=(mixture*v).sum(-1)-old
            # Preserve uncommon information if the model is uncertain.
            change=current & (gain>settings.margin) & (support>settings.anchor)
            proposal=(mixture.unsqueeze(-1)*net.embed(ix)).sum(-2)
            state=torch.where(change.unsqueeze(-1),proposal,state)
            w,t=mixture.topk(4,-1)
            indices=torch.where(change.unsqueeze(-1),ix.gather(2,t),indices)
            mass=torch.where(change.unsqueeze(-1),w,mass)
    return state
