"""Preserve high-confidence embedding evidence in the frozen decoder's final distribution."""
from dataclasses import dataclass

import torch
from torch.nn.functional import normalize

from continuous import autocast, layout, SEQ, encode_prompt, encode_state, decode_logits
from parallel import RECIPES, Recipe, fixed_noise, spaced_prior, text_from_ids, pick_indices
from quality import score_features
from stories import prompt_ids
from events import PLANS,sample_events


POLICIES={
    **RECIPES,
    **PLANS,
    "warm": Recipe("original",18,.975,1.17),
    "varied": Recipe("spaced",16,1.06,1.54,.86),
    "narrative": Recipe("spaced",16,.98,1.44,.80,sweeps=1,margin=1.25,anchor=.34,early=1.35),
    "moderate": Recipe("spaced",16,.98,1.32,.76),
}


def evidence(states,table,active):
    # Never decode or feed a sentence back. Every vocabulary entry receives a continuous score.
    # A weak maximum similarity indicates an ambiguous mixture, so trust the decoder more.
    with autocast(states.device):
        sim=normalize(states.float(),dim=-1) @ normalize(table.float(),dim=-1).T
    sim=sim.float()
    confidence=((sim.amax(-1)-.60)/.35).clamp(0.,1.)*active
    return sim * confidence.unsqueeze(-1)


@dataclass
class Output:
    prompt_ids: torch.Tensor
    lengths: torch.Tensor
    decoder: torch.Tensor
    support: torch.Tensor
    without_flow: torch.Tensor | None
    vectors: torch.Tensor | None = None
    confidence: torch.Tensor | None = None

    def logits(self,strength):
        return self.decoder if strength==0 else self.decoder.float().add(self.support,alpha=strength)


@torch.inference_mode()
def project(pipe,prompts,method,seed,offset,draws,ablation=False):
    if not prompts or not all(p.strip() for p in prompts):
        raise ValueError("A non-empty opening is required.")
    if not 1<=draws<=32:
        raise ValueError("Choose between 1 and 32 candidates.")
    params=POLICIES[method]
    p=prompt_ids(pipe.tok,prompts).to(pipe.device)
    x=p.repeat_interleave(draws,0)
    noise=fixed_noise(seed,offset,len(p),draws,pipe.device)
    confidence=None
    if params.method=="events":
        states,lens,confidence=sample_events(pipe.prior,x,noise,params)
    elif params.method=="original":
        states,lens=pipe.prior.sample(x,steps=params.steps,noise=noise,temperature=params.temperature,
                                      guidance=params.guidance)
    else:
        states,lens=spaced_prior(pipe.prior,x,noise,params)
    with autocast(pipe.device):
        c=encode_prompt(p,pipe.encoder,pipe.decoder).repeat_interleave(draws,0)
        z=encode_state(x,states,lens,pipe.encoder,pipe.decoder)
        refined=pipe.flow(c.float(),z.float(),strength=params.strength)
        decoder=decode_logits(c,refined,pipe.decoder)
        raw=decode_logits(c,z,pipe.decoder) if ablation else None
    w=pipe.encoder.get_input_embeddings().weight
    support=evidence(states,w,layout(lens,SEQ)[0])
    return Output(x,lens,decoder,support,raw,states if ablation else None,confidence)


@torch.inference_mode()
def check_fusion(pipe,prompts,method,seed,offset,draws,levels):
    batch=project(pipe,prompts,method,seed,offset,draws)
    sizes=batch.lengths.sum(-1).tolist()
    outputs=[dict(prompt=p,selected={}) for p in prompts]
    checks={}
    # All three readouts share exactly the same continuous predictions.
    for strength in levels:
        scores=batch.logits(strength)
        features=score_features(batch.prompt_ids,scores,batch.lengths,pipe.judge,pipe.electra)
        selected=pick_indices(features,draws,("joint",))["joint"+str(draws)].tolist()
        token_ids=scores.argmax(-1)
        tokens=token_ids.tolist()
        for i,choice in enumerate(selected):
            for name,n in (("single",0),("joint",choice)):
                key=f"w{strength}_{name}"
                j=i*draws+n
                outputs[i][key]=text_from_ids(pipe.tok,tokens[j],sizes[j])
                outputs[i]["selected"][key]=n
        # Agreement is evaluated *after* selection. The comparator never enters the selector.
        active=layout(batch.lengths,SEQ)[0]
        checks[strength]=[int(((batch.support.argmax(-1)!=token_ids)&active).sum()),int(active.sum())]
    return outputs,checks
