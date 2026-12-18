"""Separate fixed follow-up. Never supplies a draft or length to prompt-only generation."""
import argparse
from collections import Counter
import csv
import json
import random
import re
import time

import torch

from runtime import OUT, HERE, STAGE1, tokenizer, decode
from receipts import digest
from held_out import corpus
from stories import split, human_rows, prompt_ids, digest as record_hash
from phrase_cost import DISCOUNT, rank_opening, load_table
from draft_controls import FLOW_PATH, pack_prompt_suffix_inputs
from matched import generate, immutable, read, drop_words
from blind_review import RUBRIC
from evaluate import clean, structure, grams
from diagnostics import pairs

ROOT=OUT/"fresh"
N=96
SEED=165419
ORDER=294082
ARMS=("joint","clarity","specific","shortlist","fused_5")
PAIRS=(("specific","clarity"),("specific","joint"),("specific","fused_5"),
       ("shortlist","joint"),("shortlist","fused_5"),("joint","fused_5"))


def take():
    """First eligible shorter test stories after all 768 earlier prompts.

    The only use of the ending in sampling is to restrict the evaluation set
    to cases that can fit the archived assisted decoder's 32 slots.
    """
    tok=tokenizer()
    data=corpus()
    held,training=split(data)
    existing=sum(held.values(),[])
    seen=set()
    forbidden=[p for p,_ in training+existing]
    for at in range(0,len(forbidden),2048):
        seen.update(map(tuple,prompt_ids(tok,forbidden[at:at+2048]).tolist()))
    test=list(human_rows(data["test"],set()))
    assert test[:768]==existing
    used=[]
    for i,(prompt,answer) in enumerate(test[768:],768):
        ids=tok([prompt,answer],add_special_tokens=False).input_ids
        if len(ids[0])>30 or len(ids[1])>31:
            continue
        key=tuple(prompt_ids(tok,[prompt])[0].tolist())
        if key in seen:
            continue
        seen.add(key)
        used.append((i,prompt,answer))
        if len(used)==N:
            break
    assert len(used)==N
    return used


def hashes():
    return {f:digest(HERE/f) for f in ("fresh.py","phrase_cost.py","phrase_costs.txt",
             "matched.py","verifier.py","offline_text.py","events.py","fusion.py","selection.py",
             "demo.py","diagnostics.py")}


def plan():
    ROOT.mkdir(exist_ok=True,parents=True)
    rows=take()
    design=dict(indices=[i for i,_,_ in rows],sha256=record_hash(rows),seed=SEED,n=N,order=ORDER,
                prompts_sha256=record_hash([p for _,p,_ in rows]),
                discount=DISCOUNT,arms=ARMS,pairs=PAIRS,source_hashes=hashes(),
                flow_sha256=digest(FLOW_PATH),stage1_sha256=digest(STAGE1),
                protocol_sha256=digest(OUT/"protocol.json"),
                scope="New short-context test, after the 512-opening confirmation. No changes to its settings or scores. Compare plausible rates for specific versus clarity first. Other estimates are exploratory. One AI reader.")
    immutable(ROOT/"design.json",design)
    # Only prompt strings are present in this file. All future generation skips the dataset.
    immutable(ROOT/"openings.json",[p for _,p,_ in rows])
    print("Reserved",len(rows),"openings",design["indices"][0],design["indices"][-1],digest(ROOT/"design.json"))


def setup():
    d=read(ROOT/"design.json")
    assert hashes()==d["source_hashes"]
    assert d["protocol_sha256"]==digest(OUT/"protocol.json")
    assert d["n"]==N and tuple(d["arms"])==ARMS
    assert d["seed"]==SEED and d["order"]==ORDER
    prompts=read(ROOT/"openings.json")
    assert d["prompts_sha256"]==record_hash(prompts)
    assert len(set(prompts))==len(prompts)==N
    return prompts


def assisted():
    prompts=setup()
    tok=tokenizer()
    rows=take()
    assert record_hash(rows)==read(ROOT/"design.json")["sha256"]
    assert [p for _,p,_ in rows]==prompts
    refs=[s for _,_,s in rows]
    packet=pack_prompt_suffix_inputs(tok,prompts,refs,32,32)["input_ids"]
    records=[]
    for j,(_,prompt,reference) in enumerate(rows):
        draft=drop_words(packet[j,32:],5,tok,42+j)
        records.append(dict(prompt=prompt,reference=reference,d05_w32_input=decode(tok,torch.tensor(draft))))
    immutable(ROOT/"assisted.json",generate(tok,records))
    immutable(ROOT/"controls.json",records)
    print("Finished",len(records),"assisted controls.")


def check(row,prompt,seed):
    assert row["prompt"]==prompt and row["seed"]==seed
    assert len(row["candidates"])==len(row["cost"])==32
    for rule in ("joint","clarity","specific","blend"):
        scores=row["objectives"][rule]
        assert len(scores)==32
        winner=max(range(32),key=scores.__getitem__)
        assert row["indices"][rule]==winner and row["choices"][rule]==row["candidates"][winner]
    assert all(abs(a-DISCOUNT*b-c)<.0001 for a,b,c in zip(row["objectives"]["clarity"],row["cost"],
                                                row["objectives"]["specific"],strict=True))


def raw_path(i):
    return ROOT/"generated"/f"{i:03}.json"


def score_path(i):
    return ROOT/"scored"/f"{i:03}.json"


def infer():
    from demo import pipeline
    from selection import run_batch
    prompts=setup()
    assert digest(OUT/"events/output/events.pt")==read(OUT/"protocol.json")["events_sha256"]
    pipe=pipeline(32,"blend",method="together")
    assert pipe.adapted
    table=load_table(pipe.device)
    raw_path(0).parent.mkdir(exist_ok=True)
    for i,prompt in enumerate(prompts):
        path=raw_path(i)
        seed=SEED+100003*i
        if not path.exists():
            start=time.monotonic()
            row=rank_opening(pipe,prompt,seed,table=table)
            row["seconds"]=time.monotonic()-start
            check(row,prompt,seed)
            if i==0:
                # Replay in the untouched sampler once and check every draw, not only the winner.
                old,=run_batch(pipe,pipe.reader,[prompt],method="together",seed=seed,offset=0,draws=32,
                               weight=14,selection="joint",modes=("joint","clarity","blend"),audit=True)
                assert row["candidates"]==old["candidates"]
                for k in ("joint","blend","clarity"):
                    assert row["objectives"][k]==old["objectives"][k]
            immutable(path,row)
            print("Generated",i+1,"of",N,round(row["seconds"],2),flush=True)
        check(read(path),prompt,seed)


def verify():
    from verifier import classify,contenders,choose
    from offline_text import load_cpu
    prompts=setup()
    score_path(0).parent.mkdir(exist_ok=True)
    scorer=load_cpu()
    for i,prompt in enumerate(prompts):
        path=score_path(i)
        row=read(raw_path(i))
        check(row,prompt,SEED+100003*i)
        group=contenders(prompt,row["candidates"],row["objectives"]["blend"],8)
        if not path.exists():
            start=time.monotonic()
            scores=classify(*scorer,[group],batch=8)
            choice,=choose([group],scores)
            choice["seconds"]=time.monotonic()-start
            immutable(path,choice)
            print("Scored",i+1,"of",N,round(choice["seconds"],2),flush=True)
        check_choice(group,read(path))


def check_choice(group,row):
    from verifier import choose
    result,=choose([group],row["scores"])
    assert all(row[k]==v for k,v in result.items())


def packet():
    from verifier import contenders
    rng=random.Random(ORDER)
    hidden=[]
    labels=[]
    assisted=read(ROOT/"assisted.json")
    for i,prompt in enumerate(setup()):
        raw=read(raw_path(i))
        check(raw,prompt,SEED+100003*i)
        score=read(score_path(i))
        check_choice(contenders(prompt,raw["candidates"],raw["objectives"]["blend"],8),score)
        assert assisted[i]["prompt"]==prompt
        options=dict(**raw["choices"],shortlist=score["verified"],fused_5=assisted[i]["fused_5"])
        texts={arm:clean(options[arm]) for arm in ARMS}
        distinct=list(dict.fromkeys(texts.values()))
        rng.shuffle(distinct)
        hidden.append(dict(number=i+1,prompt=prompt,endings=distinct))
        labels.append({k:distinct.index(v) for k,v in texts.items()})
    return hidden,labels


def prepare():
    rows,_=packet()
    immutable(ROOT/"masked.json",rows)
    print(len(rows),"openings",sum(len(r["endings"]) for r in rows),"distinct within story.")


def score():
    hidden,labels=packet()
    assert hidden==read(ROOT/"masked.json")
    with (ROOT/"grades.csv").open() as stream:
        votes=list(csv.DictReader(stream))
    items=[]
    for r,m,v in zip(hidden,labels,votes,strict=True):
        assert r["number"]==int(v["number"])
        grades=v["grades"].strip()
        assert len(grades)==len(r["endings"]) and all(x in RUBRIC for x in grades)
        items.append(dict(**r,order=m,ratings={k:int(grades[j]) for k,j in m.items()}))
    results={}
    binary={}
    for arm in ARMS:
        grades=[r["ratings"][arm] for r in items]
        binary[arm]=[v>=2 for v in grades]
        texts=[r["endings"][r["order"][arm]] for r in items]
        stats=[structure(r["prompt"],t) for r,t in zip(items,texts,strict=True)]
        words=[re.findall(r"[a-z0-9]+(?:'[a-z]+)?",t) for t in texts]
        bigrams=[g for w in words for g in grams(w,2)]
        results[arm]=dict(n=N,plausible=sum(binary[arm]),natural=grades.count(3),
                         ratings=dict(Counter(grades)),happy=sum("happy" in w for w in words),
                         distinct2=len(set(bigrams))/max(1,len(bigrams)),
                         mean_words=sum(map(len,words))/N,
                         repeated_bigram=sum(s["repeated_bigram"] for s in stats),
                         three_ends=sum(s["three_ends"] for s in stats))
    contrasts={}
    for a,b in PAIRS:
        delta=[r["ratings"][a]-r["ratings"][b] for r in items]
        contrasts[a+"_vs_"+b]=dict(**pairs(binary[a],binary[b]),
             changed=sum(r["order"][a]!=r["order"][b] for r in items),
             better=sum(d>0 for d in delta),tied=delta.count(0),worse=sum(d<0 for d in delta))
    immutable(ROOT/"report.json",dict(summary=results,contrasts=contrasts,items=items,rubric=RUBRIC,
             study=digest(ROOT/"design.json")))
    print(json.dumps(results,indent=1))
    print("Primary follow-up comparison",contrasts["specific_vs_clarity"])


if __name__=="__main__":
    actions=(plan,assisted,infer,verify,prepare,score)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=[f.__name__ for f in actions])
    torch.set_num_threads(4)
    mode=parser.parse_args().action
    next(f for f in actions if f.__name__==mode)()
