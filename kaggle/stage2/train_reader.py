"""Private discriminator training against actual prompt-only generations. No test data used as examples."""
import math
import time
import json
from pathlib import Path

import torch
from datasets import load_dataset

from rank_run import assemble, DEVICE, START, CHECK, log
from reader import Reader
from parallel import fixed_noise, spaced_prior, RECIPES
from quality import score_features,score
from continuous import SEP, SEQ, autocast, layout, encode_prompt, encode_state, decode_logits
from stories import prepare, split, DATA, REVISION, digest


@torch.no_grad()
def negatives(pipe,x,offset,recipe):
    """Both proposals start from prompt and random noise. No gold continuation or length parameter."""
    p=x.repeat_interleave(2,0)
    noise=fixed_noise(48672,offset,len(x),2,p.device)
    states,lens=spaced_prior(pipe.prior,p,noise,RECIPES[recipe])
    with autocast(p.device):
        prefix=encode_prompt(x,pipe.encoder,pipe.decoder).repeat_interleave(2,0)
        z=encode_state(p,states,lens,pipe.encoder,pipe.decoder)
        logits=decode_logits(prefix,pipe.flow(prefix.float(),z.float()),pipe.decoder)
    f=score_features(p,logits,lens,pipe.judge,pipe.electra)
    choice=score(f).reshape(-1,2).argmax(1)
    # Final token readout, used only as a negative example for classifier training.
    body,sep,_=layout(lens,SEQ)
    words=torch.where(body,logits.argmax(-1),sep.long()*SEP).view(len(x),2,SEQ)
    return words[:,0],words[torch.arange(len(x),device=p.device),choice]


@torch.no_grad()
def validate(net,data):
    net.eval()
    x,human,first,chosen=data
    vals=[]
    for neg in (first,chosen):
        stats=[]
        for i in range(0,len(x),24):
            with autocast(x.device):
                _,info=net.compare(x[i:i+24],human[i:i+24],neg[i:i+24])
            stats.append(info)
        vals.append(torch.stack(stats).mean(0))
    net.train()
    return torch.stack(vals).tolist()


def collect(pipe,meta):
    held,rows=split(load_dataset(DATA,revision=REVISION))
    assert {k:digest(v) for k,v in held.items()}==meta["splits"]
    x,y,lens=prepare(pipe.tok,rows,held)
    # Restrict real endings to the same support as the length head. Skip the earlier judge validation rows.
    keep=(lens.min(1).values>=5)&(lens.max(1).values<=14)&(lens.sum(1)>=20)&(lens.sum(1)<=31)
    keep[:1008]=False
    allowed=torch.where(keep)[0]
    order=allowed[torch.randperm(len(allowed),generator=torch.Generator().manual_seed(183))[:13824]]
    assert len(order)==13824
    x,y=x[order].to(DEVICE),y[order,:SEQ].contiguous().to(DEVICE)
    records=[]
    modes=("spaced","strong","review","quick","steady","cascade")
    for i in range(0,len(x),16):
        first,chosen=negatives(pipe,x[i:i+16],i,modes[(i//16)%len(modes)])
        records.append((first,chosen))
        if (i+16)%768==0:
            log("training prompts",i+16)
            if time.monotonic()-START>1420:
                break
    first,chosen=[torch.cat(vals,0) for vals in zip(*records)]
    n=len(first)
    assert n>=3072
    meta.update(data=REVISION,negative_modes=modes,train=n-1152,validation=1152,
                ordered_indices_sha256=digest(order[:n].tolist()),seed=183)
    return x[:n],y[:n],first,chosen


def main():
    assert torch.cuda.is_available() and not CHECK, "Training is Kaggle GPU only"
    pipe,meta=assemble()
    torch.manual_seed(183)
    data=collect(pipe,meta)
    train=[v[1152:] for v in data]
    valid=[v[:1152] for v in data]
    # Only a copy of the previous discriminator is adapted. No generator or Stage 1 gradient.
    bert=pipe.judge.bert
    del pipe
    torch.cuda.empty_cache()
    bert.requires_grad_(True)
    net=Reader(bert).to(DEVICE).train()
    groups=[dict(params=[p for p in bert.parameters() if p.requires_grad],peak=1.6e-5),
            dict(params=net.head.parameters(),peak=1.5e-4)]
    opt=torch.optim.AdamW(groups,lr=0.,weight_decay=.01,fused=True)
    scaler=torch.amp.GradScaler("cuda",init_scale=1024)
    steps=1800
    best=-1
    tracker=[]
    stats=torch.zeros(3,device=DEVICE)
    for i in range(1,steps+1):
        ix=torch.randint(len(train[0]),(24,),device=DEVICE)
        x,human,first,chosen=[t[ix] for t in train]
        y=torch.where(torch.rand(24,1,device=DEVICE)<.75,chosen,first)
        ratio=min(1.,i/120)*(.1+.9*math.cos(math.pi*.5*i/steps)**2)
        for group in opt.param_groups:
            group["lr"]=group["peak"]*ratio
        opt.zero_grad(set_to_none=True)
        with autocast(DEVICE):
            loss,info=net.compare(x,human,y,jitter=True)
        stats+=info
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        if i%150==0:
            log("reader",i,(stats/150).tolist())
            assert torch.isfinite(stats).all()
            stats.zero_()
        if i%300==0:
            normal,hard=validate(net,valid)
            log("validation",i,normal,hard)
            tracker.append(dict(step=i,first=normal,selected=hard))
            value=.25*normal[1]+.75*hard[1]
            if value>best:
                best=value
                cfg=dict(**meta,step=i,first=normal,selected=hard)
                torch.save(dict(reader={k:v.detach().cpu() for k,v in net.state_dict().items()},
                                config=cfg),"reader.pt")
            Path("reader-history.json").write_text(json.dumps(dict(**meta,history=tracker),indent=2))
            if time.monotonic()-START>1930:
                break
    log("done",best)


if __name__=="__main__":
    main()
