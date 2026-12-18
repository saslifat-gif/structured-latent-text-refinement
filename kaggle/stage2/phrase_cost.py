"""Discount phrases that recur across unrelated development openings.

The table stores only aggregates for short word-piece sequences. It contains no
references, prompt identifiers or texts. The scorer sees the soft decoder output.
This is a follow-up to the original evaluation and lives outside the locked run.
"""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from runtime import OUT,tokenizer
from fusion import project
from parallel import text_from_ids
from quality import score_features, SoftReadout
from selection import expected_pairs, objectives

TABLE=Path(__file__).with_name("phrase_costs.txt")
WIDTH=32768
DISCOUNT=.48


def spans(row):
    # Each word-piece n-gram counts once per ending, regardless of repetitions.
    return {tuple(row[i:i+k]) for k in (1,2,3) for i in range(len(row)-k+1)}


def build_table():
    from held_out import corpus
    from stories import split,digest
    source=OUT/"events/output/dev-together.json"
    rows=json.loads(source.read_bytes())
    held,train=split(corpus())
    assert [r["prompt"] for r in rows]==[p for p,_ in held["dev"]]
    assert len(rows)==128 and all(len(r["candidates"])==32 for r in rows)
    tok=tokenizer()
    # Document counts on the generated development set. Require a phrase to
    # appear for eight unrelated prompts to avoid penalizing case-specific details.
    machine,openings=Counter(),Counter()
    for r in rows:
        distinct=set()
        for row in tok(r["candidates"],add_special_tokens=False).input_ids:
            phrases=spans(row)
            machine.update(phrases)
            distinct.update(phrases)
        openings.update(distinct)
    frequent={k for k,n in openings.items() if n>=8 and machine[k]>=20}
    natural=Counter()
    for base in range(0,len(train),2048):
        texts=[s for p,s in train[base:base+2048]]
        for row in tok(texts,add_special_tokens=False).input_ids:
            natural.update(frequent & spans(row))
    n=sum(len(r["candidates"]) for r in rows)
    values=[]
    for k in sorted(frequent):
        # Smooth the human frequency upwards. Begin charging at 2x and saturate at 8x.
        ratio=(machine[k]/n)/((natural[k]+20)/(len(train)+20))
        if ratio>2:
            cost=round(min(1.,math.log(ratio/2,4)),6)
            if cost>0:
                values.append([list(k),cost])
    payload=dict(generated=n,openings=len(rows),human=len(train),development=digest(held["dev"]),
                 source=sha256(source.read_bytes()).hexdigest(),training=digest(train),costs=values)
    encoded=json.dumps(payload,sort_keys=True,separators=(",",":"))+"\n"
    if TABLE.exists() and TABLE.read_text()!=encoded:
        raise ValueError("Recorded phrase table differs. Keep the two experiments separate.")
    if not TABLE.exists():
        with TABLE.open("x") as file:
            file.write(encoded)
    print("Table",len(values),"entries",sha256(encoded.encode()).hexdigest())
    for size in (1,2,3):
        items=[(tok.decode(k),v,machine[tuple(k)]) for k,v in values if len(k)==size]
        print(size,sorted(items,key=lambda r:-r[1]*r[2])[:12])


def load_table(device):
    entries=json.loads(TABLE.read_bytes())["costs"]
    assert all(1<=len(k)<=3 and all(0<=i<WIDTH for i in k) and 0<v<=1 for k,v in entries)
    out=[]
    for n in (1,2,3):
        flat=sorted((sum(x*WIDTH**j for j,x in enumerate(k)),v) for k,v in entries if len(k)==n)
        assert len({key for key,_ in flat})==len(flat)>0
        ids,values=zip(*flat)
        out.append((torch.tensor(ids,device=device),torch.tensor(values,device=device)))
    return out


def expected_cost(soft,table):
    """Maximum expected cost of a 1, 2 or 3 piece phrase ending at each active slot.

    The four most likely words per slot carry their actual soft probabilities.
    The remaining tail receives zero cost. No hard winner enters the selector.
    """
    ids=soft.indices[:,:,:4]
    prob=soft.probability[:,:,:4]
    values=torch.zeros_like(prob[:,:,0])
    keys=ids
    mass=prob
    for i,(lookup,costs) in enumerate(table):
        if i:
            keys=(keys[:,:-1,:,None]+ids[:,i:,None,:]*(WIDTH**i)).flatten(2)
            mass=(mass[:,:-1,:,None]*prob[:,i:,None,:]).flatten(2)
        pos=torch.searchsorted(lookup,keys.contiguous()).clamp_max(len(lookup)-1)
        expected=((lookup[pos]==keys)*mass*costs[pos]).sum(-1)
        values[:,i:]=torch.maximum(values[:,i:],expected)
    return (values*soft.content).sum(-1)


@torch.inference_mode()
def rank_opening(pipe,prompt,seed,*,draws=32,weight=14,table=None):
    """Same 32 parallel samples, with three score-only decisions before word readout."""
    if not prompt.strip() or len(pipe.tok.encode(prompt,add_special_tokens=False))>30:
        raise ValueError("Use an opening with 1 to 30 word pieces.")
    if table is None:
        table=load_table(pipe.device)
    batch=project(pipe,[prompt],"together",seed,0,draws)
    logits=batch.logits(weight)
    f=score_features(batch.prompt_ids,logits,batch.lengths,pipe.judge,pipe.electra)
    f["pair_repeat"]=expected_pairs(logits,batch.lengths)
    f["confidence"]=batch.confidence
    rules=["joint","clarity"]
    if getattr(pipe,"reader",None) is not None:
        f["preference"]=pipe.reader.from_logits(batch.prompt_ids,logits,batch.lengths)
        rules.append("blend")
    scores=objectives(f,rules)
    tax=expected_cost(SoftReadout.from_logits(logits,batch.lengths),table)
    scores["specific"]=scores["clarity"]-DISCOUNT*tax
    assert all(x.shape==(draws,) and torch.isfinite(x).all() for x in scores.values())
    winners={k:int(value.argmax()) for k,value in scores.items()}
    # The soft decisions are final. No decoded candidate feeds back into sampling or ranking.
    lens=batch.lengths.sum(-1).tolist()
    ids=logits.argmax(-1).tolist()
    candidates=[text_from_ids(pipe.tok,row,n) for row,n in zip(ids,lens,strict=True)]
    selected={k:candidates[ix] for k,ix in winners.items()}
    return dict(prompt=prompt,seed=seed,indices=winners,candidates=candidates,choices=selected,
                objectives={k:x.tolist() for k,x in scores.items()},cost=tax.tolist())


if __name__=="__main__":
    build_table()
