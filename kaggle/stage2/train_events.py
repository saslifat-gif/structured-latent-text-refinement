"""Fit the overlapping-mask prior on the existing training examples, on the private T4 only."""
import hashlib
import math
from pathlib import Path
import time

import torch
from datasets import load_dataset
from events import event_loss
from continuous import autocast
from stories import DATA,REVISION,prepare,split,digest
from rank_run import DEVICE,START,CHECK,log


def adapt(pipe,meta):
    assert not CHECK and torch.cuda.is_available() and DEVICE.type=="cuda"
    assert not any(p.requires_grad for net in [pipe.encoder,pipe.decoder,pipe.flow] for p in net.parameters())
    torch.manual_seed(734)
    held,train=split(load_dataset(DATA,revision=REVISION))
    assert {k:digest(g) for k,g in held.items()}==meta["splits"]
    x,y,lens=prepare(pipe.tok,train,held)
    assert len(x)==76908
    x,y,lens=(a.to(DEVICE) for a in (x,y,lens))
    m=pipe.prior
    m.net.requires_grad_(True)
    m.net.get_input_embeddings().requires_grad_(False)
    m.style.requires_grad_(True)
    assert not any(p.requires_grad for p in m.lengths.parameters())
    active=[p for p in m.net.parameters() if p.requires_grad]
    groups=[dict(params=active,peak=2.e-5),dict(params=list(m.style.parameters()),peak=1.e-4)]
    opt=torch.optim.AdamW(groups,lr=0.,weight_decay=.01,fused=True)
    scaler=torch.amp.GradScaler("cuda",init_scale=1024)
    m.train()
    stats=torch.zeros((),device=DEVICE)
    steps=2400
    for i in range(1,steps+1):
        ix=torch.randint(len(x),(48,),device=DEVICE)
        for group in opt.param_groups:
            group["lr"]=group["peak"]*min(1.,i/160.)*(.13+.87*math.cos(math.pi*.5*i/steps)**2)
        opt.zero_grad(set_to_none=True)
        with autocast(DEVICE):
            loss=event_loss(m,x[ix],y[ix],lens[ix])
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        stats+=loss.detach()
        if i%200==0 or i==1:
            assert torch.isfinite(stats)
            log("mask fit",i,float(stats)/(1 if i==1 else 199 if i==200 else 200))
            stats.zero_()
            if time.monotonic()-START>705 and i>=600:
                break
    opt.zero_grad(set_to_none=True)
    m.eval().requires_grad_(False)
    assert torch.equal(m.net.get_input_embeddings().weight,pipe.encoder.get_input_embeddings().weight)
    cfg={k:meta[k] for k in ("bert","splits","generator_sha256","judge_sha256","reader_sha256")}
    cfg.update(data=REVISION,update_steps=i,train=len(x),seed=734)
    path=Path("events.pt")
    # The base generator supplies frozen embeddings and the identical length head and flow.
    torch.save(dict(prior={k:v.cpu() for k,v in m.state_dict().items()},config=cfg),path)
    with path.open("rb") as f:
        meta["events_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    meta["update_steps"]=i
    log("prior saved",meta["events_sha256"])
