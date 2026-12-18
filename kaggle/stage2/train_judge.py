"""Private training of a reference-free story coherence classifier. No test labels."""
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import BertTokenizerFast

from continuous import BERT, REV, autocast
from quality import StoryJudge, corrupt
from stories import DATA, REVISION, digest, prepare, split

CHECK = os.getenv("CHECK_ONLY")=="1"
DEVICE = torch.device("cpu" if CHECK else "cuda")
START = time.monotonic()
STEPS, BATCH = (1,4) if CHECK else (4500,48)
torch.manual_seed(781)
random.seed(781)
torch.set_num_threads(4)


def log(*args):
    print(f"{time.monotonic()-START:6.1f}s",*args,flush=True)


@torch.inference_mode()
def evaluate(net, data):
    # Validation belongs to the train split, with no update on these rows.
    net.eval()
    table = net.bert.get_input_embeddings()
    batches = []
    with torch.random.fork_rng(devices=[] if CHECK else [0]):
        torch.manual_seed(188)
        for i in range(0,len(data[0]),BATCH):
            x,y,lens = (arr[i:i+BATCH] for arr in data)
            values = []
            for label in range(5):
                a,b,_ = corrupt(x,y,lens,table,torch.full((len(x),),label,device=x.device))
                assert b.eq(102).sum(1).eq(1).all()
                with autocast(x.device):
                    h = net(a,table(b),b.ne(0))
                values.append(h[:,0]-h[:,1:].logsumexp(1))
            batches.append(torch.stack(values,1))
    raw = torch.cat(batches,dim=0)
    stats = ((raw[:,:1]>raw[:,1:]).float()+.5*(raw[:,:1]==raw[:,1:]).float()).mean(0)
    net.train()
    return [round(x,6) for x in stats.tolist()]


def run():
    assert CHECK or torch.cuda.is_available()
    tok = BertTokenizerFast.from_pretrained(BERT,revision=REV)
    net = StoryJudge().to(DEVICE)
    if CHECK:
        from datasets import Dataset
        corpus = {s:Dataset.from_file(os.environ[s]) for s in ("train","test")}
    else:
        corpus = load_dataset(DATA,revision=REVISION)
    reserved,rows = split(corpus)
    all_train = prepare(tok,rows[:128] if CHECK else rows,reserved)
    cutoff = 8 if CHECK else 1008
    valid = tuple(t[:cutoff].to(DEVICE) for t in all_train)
    train = tuple(t[cutoff:].to(DEVICE) for t in all_train)
    log("training",len(train[0]),"judge validation",len(valid[0]))
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                  lr=0., weight_decay=.01,fused=not CHECK)
    scaler = torch.amp.GradScaler("cuda",enabled=not CHECK,init_scale=1024)
    stats = torch.zeros(2,device=DEVICE)
    count = 0
    best = -1
    history = []
    net.train()
    for i in range(1,STEPS+1):
        ix = torch.randint(len(train[0]),(BATCH,),device=DEVICE)
        lr = 2.5e-5*min(1.,i/250)*(.10+.90*math.cos(math.pi*.5*i/STEPS)**2)
        optimizer.param_groups[0]["lr"]=lr
        optimizer.zero_grad(set_to_none=True)
        with autocast(DEVICE):
            loss,values = net.objective(*(t[ix] for t in train))
        if not CHECK:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scaler.step(optimizer)
            scaler.update()
        stats += values
        count += 1
        if i==1 or i%250==0:
            assert torch.isfinite(stats).all()
            log("step",i,"loss/accuracy",[round(v,5) for v in (stats/count).tolist()],"scale",scaler.get_scale())
            count=0
            stats.zero_()
        if i%750==0 or i==STEPS:
            win = evaluate(net,valid)
            quality = .35*win[0]+.30*win[1]+.15*win[2]+.20*win[3]
            log("pair preference",i,win,quality)
            row = dict(step=i, pair_preference=win,quality=quality)
            history.append(row)
            if quality>best:
                if not CHECK:
                    config = dict(**row,seed=781,bert=REV,data=REVISION,train=len(train[0]),
                                  validation=cutoff,splits={k:digest(v) for k,v in reserved.items()})
                    torch.save(dict(judge={k:v.cpu() for k,v in net.state_dict().items()},
                                    config=config),"judge.pt")
                best = quality
            Path("judge_history.json").write_text(json.dumps(history,indent=2))
        if not CHECK and i%100==0 and time.monotonic()-START>1190:
            log("runtime cap",i)
            break
    log("done",best)


if __name__ == "__main__":
    run()
