"""Supplemental length-matched evaluation of the archived 32-slot joint checkpoint.

This script is strictly downstream of the protocol lock. All word-piece deletion,
noise and scoring use local files. Neither draft nor reference can enter the
prompt-only arms. No training, network calls or changes to the locked comparison.
"""
import argparse
import csv
import json
from hashlib import sha256
import random
from pathlib import Path

import torch
from runtime import OUT, STAGE1, frozen, tokenizer, decode
from draft_controls import FLOW_PATH, pack_prompt_suffix_inputs, load_control, load_joint, logits
from diagnose_draft import drop_words
from stage2_riemannian import natural_velocity
from receipts import digest
from evaluate import clean, structure
from blind_review import assignments, RUBRIC
from screen import plan
from pool_read import orders
from diagnostics import pairs

ROOT = OUT/"matched"
N = 96
SEED = 814623
ARMS = ("selected", "verified", "draft_3", "fused_5")
STEPS = 16


def read(path):
    return json.loads(path.read_text())


def immutable(path, data):
    if path.exists():
        assert read(path) == json.loads(json.dumps(data)), path
        return
    with path.open("x") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=1, allow_nan=False)
        stream.write("\n")


def draw(eligible):
    exclude = {i for i,_ in assignments()} | set(plan("extra")[1]) | {i for i,_ in orders()}
    assert len(exclude)==140
    available = sorted(set(eligible)-exclude)
    rng = random.Random(SEED)
    return [(ix, rng.sample(ARMS, len(ARMS))) for ix in rng.sample(available, N)]


def lengths(tok, data):
    pairs = [(r["prompt"],r["reference"]) for r in data]
    sha = sha256(json.dumps(pairs).encode()).hexdigest()
    assert len(pairs)==512 and sha==read(OUT/"protocol.json")["confirm_split_sha256"]
    def count(text):
        return list(map(len,tok(text,add_special_tokens=False).input_ids))
    x = count([p for p,_ in pairs])
    y = count([t for _,t in pairs])
    eligible = [i for i,(a,b) in enumerate(zip(x,y,strict=True)) if a<=30 and b<=31]
    return dict(seed=SEED,n=N,source=sha,eligible=eligible,indices=[i for i,_ in draw(eligible)],
                arms=ARMS,steps=STEPS,flow_sha256=digest(FLOW_PATH),stage1_sha256=digest(STAGE1),
                script_sha256=digest(Path(__file__)),protocol_sha256=digest(OUT/"protocol.json"),
                scope="Exploratory. WordPiece lengths of the opening and human ending determine eligibility only. No graded index is shared with the three locked panels.")


@torch.inference_mode()
def generate(tok, records):
    # Match the archived 5% prior control's drop probabilities and noise stream.
    # The visible draft supplies both the prefix context and the padding mask.
    encoder,decoder = frozen(STAGE1)
    prior,alpha = load_control(5,32)
    flow,metric,aux,beta,strength = load_joint(encoder,decoder)
    assert (alpha,beta,strength)==(.7,.1,.01)
    assert all(not net.training for net in (encoder,decoder,prior,flow,metric,aux))
    rng = torch.Generator().manual_seed(72)
    results=[]
    for i in range(0,len(records),16):
        group = records[i:i+16]
        x=[r["prompt"] for r in group]
        y=[r["reference"] for r in group]
        packed = pack_prompt_suffix_inputs(tok,x,y,32,32)["input_ids"]
        draft = torch.tensor([drop_words(r,5,tok,42+i+j) for j,r in enumerate(packed[:,32:])])
        for record,tokens in zip(group,draft,strict=True):
            assert decode(tok,tokens)==record["d05_w32_input"]
        visible=draft.ne(0)
        mask=visible.unsqueeze(-1)
        ids=torch.cat((packed[:,:32],draft),1)
        hidden=decoder.compress(encoder(ids,attention_mask=ids.ne(0).long()).last_hidden_state)
        prompt,source=hidden[:,:32],hidden[:,32:]
        noise=torch.randn(source.shape,generator=rng)*.28-.003
        start=alpha*source+(1.-alpha**2)**.5*noise
        pos=torch.arange(32,64,dtype=torch.float32)[None].expand(len(x),-1)/63
        z=prior(start*mask,prompt,start.new_full((len(start),),alpha),pos,visible)
        unrefined=logits(decoder,prompt,z).argmax(-1)
        for j in range(STEPS):
            v,_=natural_velocity(flow,metric,z,pos.new_full(pos.shape,j/STEPS),prompt,pos)
            z=(z+strength*v/STEPS)*mask
        _,features=flow(z,torch.ones_like(pos),prompt,pos,visible,return_hidden=True)
        raw=logits(decoder,prompt,z)
        refined=raw.argmax(-1)
        fused=(raw+beta*aux(features)).argmax(-1)
        for j,r in enumerate(group):
            n=int(visible[j].sum())
            assert n>0
            variants={k:decode(tok,t[j],n) for k,t in
                      (("before",unrefined),("flow",refined),("fused_5",fused))}
            results.append(dict(prompt=r["prompt"],pieces=n,**variants))
        if len(results)%128==0:
            print("Rendered",len(results),"archived assisted controls",flush=True)
    return results


def infer():
    tok=tokenizer()
    records=read(OUT/"confirm/assisted/drafts.json")
    meta=lengths(tok,records)
    immutable(ROOT/"design.json",meta)
    print("Entire reference and opening fit:",len(meta["eligible"]),"sample:",N,flush=True)
    result=generate(tok,records)
    immutable(ROOT/"assisted.json",result)


def setup():
    meta=read(ROOT/"design.json")
    assert meta["script_sha256"]==digest(Path(__file__))
    assert meta["protocol_sha256"]==digest(OUT/"protocol.json")
    decisions=draw(meta["eligible"])
    assert meta["indices"]==[i for i,_ in decisions] and list(ARMS)==meta["arms"]
    tables=read(OUT/"final-scores/review.json")
    assisted=read(ROOT/"assisted.json")
    assert all(a["prompt"]==b["prompt"] for a,b in zip(assisted,tables["selected"],strict=True))
    tables["fused_5"]=[dict(prompt=r["prompt"],text=r["fused_5"]) for r in assisted]
    masked=[]
    for index,order in decisions:
        assert len({tables[k][index]["prompt"] for k in ARMS})==1
        masked.append(dict(opening=assisted[index]["prompt"],
                           **{letter:clean(tables[k][index]["text"]) for letter,k in zip("ABCD",order,strict=True)}))
    immutable(ROOT/"masked.json",masked)
    return decisions,masked,meta,tables,assisted


def score():
    decisions,masked,meta,tables,assisted=setup()
    with (ROOT/"grades.csv").open(newline="") as stream:
        grades=list(csv.DictReader(stream))
    results=[]
    for j,((i,order),case,r) in enumerate(zip(decisions,masked,grades,strict=True),1):
        assert int(r["number"])==j
        values=[r[l] for l in "ABCD"]
        texts=[case[l] for l in "ABCD"]
        assert all(v in RUBRIC for v in values)
        assert len(set(texts))==len(set(zip(texts,values))),j
        results.append(dict(number=j,story=i+1,order=order,ratings=dict(zip(order,map(int,values))),note=r["note"]))
    summary={}
    for k in ARMS:
        ratings=[r["ratings"][k] for r in results]
        stats=[structure(tables[k][i]["prompt"],tables[k][i]["text"]) for i in meta["eligible"]]
        summary[k]=dict(n=N,usable=sum(v>=2 for v in ratings),natural=ratings.count(3),
                        entire_eligible={s:sum(r[s] for r in stats)/len(stats)
                                         for s in ("words","three_ends","adjacent","repeated_bigram")})
    contrasts={}
    for a,b in (("selected","fused_5"),("selected","draft_3"),("verified","draft_3"),
                ("verified","fused_5"),("verified","selected")):
        contrasts[a+"_vs_"+b]=pairs(*[[r["ratings"][k]>=2 for r in results] for k in (a,b)])
    changed={a+"_to_"+b:sum(assisted[i][a]!=assisted[i][b] for i in meta["eligible"])
             for a,b in (("before","flow"),("flow","fused_5"))}
    report=dict(summary=summary,paired=contrasts,items=results,eligible=len(meta["eligible"]),
                changes=changed,rubric=RUBRIC,design=meta["scope"],
                control="Archived joint encoder, decoder, 5% DraftPrior and FlowNet + MetricNet, 16 masked Euler steps at checkpoint scale and fused auxiliary head. Visible draft context. Deterministic argmax. No oracle hidden states or true target mask. This is a masked diagnostic variant of the earlier system.")
    immutable(ROOT/"report.json",report)
    print(json.dumps({k:[v["usable"],v["natural"]] for k,v in summary.items()}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["infer","prepare","score"])
    args=parser.parse_args()
    torch.set_num_threads(4)
    ROOT.mkdir(exist_ok=True,parents=True)
    if args.action=="infer":
        infer()
    elif args.action=="prepare":
        print("Prepared",len(setup()[0]),"independent cases")
    else:
        score()


if __name__=="__main__":
    main()
