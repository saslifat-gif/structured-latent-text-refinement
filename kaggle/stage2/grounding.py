"""Test if a soft continuation makes the final sentence of the opening more predictable.

One opening per call. Neither the changed fact, its location nor the alternative
opening is available to the scorer. The original 32 draws and primary scores stay fixed.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import time

from runtime import OUT
from demo import pipeline
from fusion import project
from selection import objectives
from quality import score_features,SoftReadout,sequence_inputs
from parallel import text_from_ids
from continuous import MASK
from consistency import prediction_head
from evaluate import clean
from counterfactual import openings
from matched import immutable,read
from receipts import digest

import torch

ROOT=OUT/"fact-check"
WEIGHT=1.0
SEED=93205
RUBRIC={
 "A":"Clearly fits the first fact better and gives a plausible continuation.",
 "a":"Leans toward the first fact but has a substantial error in logic, wording or progression.",
 "B":"Clearly fits the second fact better and gives a plausible continuation.",
 "b":"Leans toward the second fact but has a substantial error in logic, wording or progression.",
 "?":"The outcome is unclear, irrelevant, or fits the two facts about equally."
}


def groups(tok,tokens):
    """WordPiece positions, excluding punctuation, for the opening's last sentence."""
    ids=tokens.tolist()
    words=tok.convert_ids_to_tokens(ids)
    active=[]
    previous=[]
    for i,(ix,word) in enumerate(zip(ids,words,strict=True)):
        if ix in tok.all_special_ids:
            continue
        if word in (".","?","!"):
            if active:
                previous,active=active,[]
        elif word.startswith("##") and active and active[-1][-1]==i-1:
            active[-1].append(i)
        elif any(c.isalpha() or c.isdigit() for c in word):
            active.append([i])
    return active or previous


@torch.inference_mode()
def recover(model,head,x,logits,lengths):
    """Compare each masked word's likelihood with and without the soft ending.

    A direct repetition of the word receives at most a quarter of its positive gain.
    Clamp log likelihood changes to keep a single unusual word from dominating.
    """
    assert x.ndim==2 and x.eq(x[:1]).all() and len(x)==len(lengths)
    spans=groups(model.tok,x[0])
    if not spans:
        return logits.new_zeros(len(x),dtype=torch.float32)
    soft=SoftReadout.from_logits(logits,lengths)
    lookup=model.encoder.get_input_embeddings()
    suffix=soft.embed(lookup)
    mask=torch.zeros((len(spans),x.size(1)),dtype=torch.bool,device=x.device)
    for k,span in enumerate(spans):
        mask[k,span]=True
    missing=torch.where(mask,MASK,x[:1])
    # The baseline consists of the masked opening alone, retaining its own separator.
    baseline=model.encoder(input_ids=missing,attention_mask=missing.ne(0).long()).last_hidden_state
    base_logits=head(baseline[mask]).float().log_softmax(-1)
    targets=x[:1].expand(len(spans),-1)[mask]
    nll=-base_logits.gather(1,targets[:,None]).flatten()
    pieces=[]
    cursor=0
    for i,span in enumerate(spans):
        masked=missing[i:i+1].expand_as(x)
        args=sequence_inputs(lookup,masked,suffix,soft.content|soft.stop,separator=False)
        h=model.encoder(**args).last_hidden_state[:,span]
        logp=head(h).float().log_softmax(-1)
        token=x[:,span]
        likelihood=logp.gather(-1,token[:,:,None]).squeeze(-1)
        delta=(likelihood+nll[cursor:cursor+len(span)]).clamp(-4,4)
        cursor+=len(span)
        # Soft probability that the prompt piece appears in at least one generated slot.
        same=soft.indices[:,:,None,:].eq(token[:,None,:,None])
        occurrence=(same*soft.probability[:,:,None,:]).sum(-1)*soft.content[:,:,None]
        novel=(1-occurrence.clamp(0.,1.)).prod(1)
        adjusted=torch.where(delta>0,delta*(.25+.75*novel),delta)
        pieces.append(adjusted.mean(-1))
    assert cursor==len(nll)
    return torch.stack(pieces).sum(0)/math.sqrt(len(pieces))


@torch.inference_mode()
def run(model,head,prompt,seed):
    if not prompt.strip() or len(model.tok.encode(prompt,add_special_tokens=False))>30:
        raise ValueError("Limit the opening to 1–30 word pieces.")
    start=time.monotonic()
    batch=project(model,[prompt],"together",seed,0,32)
    values=batch.logits(14)
    x,lens=batch.prompt_ids,batch.lengths
    features=score_features(x,values,lens,model.judge,model.electra)
    scores=objectives(features,("joint",))
    rank_start=time.monotonic()
    gain=recover(model,head,x,values,lens)
    assert torch.isfinite(gain).all()
    scores["recovery"]=scores["joint"]+WEIGHT*gain
    secondary=time.monotonic()-rank_start
    indices={key:int(v.argmax()) for key,v in scores.items()}
    indices["single"]=0
    # Materialize words only after both decisions have been made.
    words=[text_from_ids(model.tok,row,n) for row,n in zip(values.argmax(-1).tolist(),lens.sum(-1).tolist(),strict=True)]
    return dict(prompt=prompt,seed=seed,indices=indices,words=words,gain=gain.tolist(),
                primary=scores["joint"].tolist(),seconds=time.monotonic()-start,added_seconds=secondary)


def protocol():
    return dict(weight=WEIGHT,order=SEED,sha256=digest(Path(__file__)),
                experiment=digest(OUT/"protocol.json"),pairs=digest(OUT/"counterfactual/results.json"),
                rubric=RUBRIC,n=16,candidates=32,
                scope="Exploratory reuse of 16 known fact pairs. Score each distinct text without a method, draw number or source label. Use the better matching fact and require plausibility for an uppercase grade.")


def read_pair(i,side,prompt,seed):
    raw=read(ROOT/f"{i:02}-{side}.json")
    old=read(OUT/f"counterfactual/pair-{i:02}-{side}.json")
    assert raw["prompt"]==old["prompt"]==prompt and raw["seed"]==old["seed"]==seed
    assert len(raw["words"])==len(raw["gain"])==len(raw["primary"])==32
    assert raw["indices"]["single"]==0 and raw["words"][0]==old["first_draw"]
    assert raw["indices"]["joint"]==old["selected_index"]-1
    assert raw["words"][raw["indices"]["joint"]]==old["ending"]
    for arm,weight in (("joint",0),("recovery",WEIGHT)):
        # Recreate float32 arithmetic to handle close numerical margins.
        score=torch.tensor(raw["primary"])+weight*torch.tensor(raw["gain"])
        assert raw["indices"][arm]==int(score.argmax())
    return raw


def infer():
    ROOT.mkdir(exist_ok=True)
    immutable(ROOT/"design.json",protocol())
    model=pipeline(32,"joint",method="together")
    assert model.adapted
    head=prediction_head(model.encoder,offline=True)
    for i,(prompts,seed) in enumerate(openings(),1):
        for side,p in enumerate(prompts):
            target=ROOT/f"{i:02}-{side}.json"
            if not target.exists():
                result=run(model,head,p,seed)
                immutable(target,result)
            raw=read_pair(i,side,p,seed)
            print("Replayed",i,side,round(raw["seconds"],3),flush=True)
        immutable(ROOT/f"packet-{i:02}.json",packet(i,prompts,seed)[0])


def packet(i,prompts,seed):
    raw=[read_pair(i,j,p,seed) for j,p in enumerate(prompts)]
    unique=list(dict.fromkeys(clean(t) for r in raw for t in r["words"]))
    random.Random(SEED+7919*i).shuffle(unique)
    return dict(pair=i,openings=prompts,options=unique),raw


def evaluate():
    assert protocol()==read(ROOT/"design.json")
    with (ROOT/"grades.csv").open() as file:
        votes=list(csv.DictReader(file))
    output=[]
    for i,((prompts,seed),row) in enumerate(zip(openings(),votes,strict=True),1):
        visible,raw=packet(i,prompts,seed)
        assert visible==read(ROOT/f"packet-{i:02}.json")
        assert int(row["pair"])==i
        grades=row["grades"].replace(" ","")
        assert len(grades)==len(visible["options"]) and all(x in RUBRIC for x in grades)
        mapping=dict(zip(visible["options"],grades,strict=True))
        sides=[]
        for j,record in enumerate(raw):
            key="AB"[j]
            assigned=[mapping[clean(t)] for t in record["words"]]
            selected={k:assigned[ix] for k,ix in record["indices"].items()}
            sides.append(dict(key=key,labels=assigned,selected=selected,usable=assigned.count(key),
                              aligned=sum(g.upper()==key for g in assigned),
                              available=[q for q,g in enumerate(assigned) if g==key]))
        output.append(dict(pair=i,seed=seed,sides=sides))
    sides=[s for r in output for s in r["sides"]]
    summary=dict(pool=len(sides)*32,aligned=sum(s["aligned"] for s in sides),
                 plausible=sum(s["usable"] for s in sides),any_aligned=sum(s["aligned"]>0 for s in sides),
                 any_plausible=sum(s["usable"]>0 for s in sides),
                 both_available=sum(all(s["usable"]>0 for s in r["sides"]) for r in output))
    for method in ("single","joint","recovery"):
        success=[s["selected"][method]==s["key"] for s in sides]
        summary[method]=dict(usable=sum(success),
            aligned=sum(s["selected"][method].upper()==s["key"] for s in sides),
            unclear=sum(s["selected"][method]=="?" for s in sides),
            both=sum(all(s["selected"][method]==s["key"] for s in r["sides"]) for r in output))
    immutable(ROOT/"report.json",dict(summary=summary,items=output,design=digest(ROOT/"design.json")))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("infer","score","demo"))
    ap.add_argument("opening",nargs="?")
    ap.add_argument("--seed",type=int,default=1203)
    args=ap.parse_args()
    torch.set_num_threads(4)
    if args.action=="demo":
        if not args.opening:
            ap.error("Supply a short opening.")
        model=pipeline(32,"joint",method="together")
        rec=run(model,prediction_head(model.encoder,offline=True),args.opening,args.seed)
        print(json.dumps({key:rec["words"][i] for key,i in rec["indices"].items()},indent=2))
    elif args.action=="infer":
        infer()
    else:
        evaluate()
