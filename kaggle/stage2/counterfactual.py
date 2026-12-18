"""Exploratory sensitivity to a changed fact, with equal random numbers and no target answers."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

OUT=Path(__file__).resolve().parents[2]/"results/draftfree/2026-12-18"
DEST=OUT/"counterfactual"
SEED=391072
ORDER=1927

# Written before the final sampling rule was locked. The sample is intentionally small.
PAIRS=[
 ("Leah needed a license to drive to work. She {} her driving test.", "passed","failed"),
 ("Evan had trained for months. His team {} the championship game.", "lost","won"),
 ("Ruby applied to her favorite college. Yesterday she received a letter of {}.", "acceptance","rejection"),
 ("Owen took his broken watch to a shop. The repairman said it {} be fixed.", "could not","could"),
 ("Ava wanted to go camping. Her mother said {}.", "yes","no"),
 ("We drove three hours to the beach. When we arrived it was {}.", "raining","sunny"),
 ("Pete went to the shelter to look for his dog. His dog {} there.", "was","was not"),
 ("Mia had to catch the last bus home. She {} it.", "missed","caught"),
 ("Noah wanted to take the elevator. The elevator was {}.", "working","broken"),
 ("Maya baked a pie for her family. Everyone {} it.", "hated","loved"),
 ("Liam checked the front door. It was {}.", "unlocked","locked"),
 ("Anna entered a raffle for a new car. Her ticket {} the winning number.", "did not match","matched"),
 ("I put a glass vase on the shelf. It fell onto the floor and {}.", "shattered","stayed intact"),
 ("Tim had a job interview today. The manager decided {} him.", "to hire","not to hire"),
 ("Lily opened the fridge to make breakfast. There {} milk left.", "was no","was plenty of"),
 ("The pilot checked the weather before takeoff. The flight was {}.", "canceled","on time")
]


def openings():
    for i,(frame,a,b) in enumerate(PAIRS):
        yield [frame.format(a),frame.format(b)],SEED+i*100003


def infer():
    from demo import pipeline,continue_story
    import torch
    torch.set_num_threads(4)
    lock=OUT/"protocol.json"
    cfg=json.loads(lock.read_text())
    digest=sha256(lock.read_bytes()).hexdigest()
    pipe=pipeline(cfg["draws"],cfg["selection"])
    DEST.mkdir(exist_ok=True,parents=True)
    for i,(prompts,seed) in enumerate(openings(),1):
        for side,p in enumerate(prompts):
            file=DEST/f"pair-{i:02d}-{side}.json"
            if file.exists():
                r=json.loads(file.read_text())
                assert (r["prompt"],r["seed"],r["protocol"])==(p,seed,digest)
                continue
            d=continue_story(pipe,p,seed,cfg["draws"],cfg["method"],cfg["selection"],
                             compare=True,weight=cfg["weight"])
            with file.open("x") as f:
                json.dump(dict(**d,protocol=digest),f,indent=2)
            print(f"Pair {i} of {len(PAIRS)}, side {side+1}, {d['seconds']} seconds.",flush=True)
    write_packet()


def packet():
    rng=random.Random(ORDER)
    entries=[]
    truths={}
    for i,(prompts,seed) in enumerate(openings(),1):
        samples=[json.loads((DEST/f"pair-{i:02d}-{j}.json").read_text()) for j in (0,1)]
        assert prompts==[d["prompt"] for d in samples] and all(d["seed"]==seed for d in samples)
        assert samples[0]["protocol"]==samples[1]["protocol"]
        for method in ("first_draw","ending"):
            order=rng.sample([0,1],2)
            entry=dict(number=len(entries)+1,pair=i,openings=prompts,endings=[samples[j][method] for j in order])
            truths[entry["number"]]=dict(method=method,correct="AB"[order[0]])
            entries.append(entry)
    rng.shuffle(entries)
    labels=[]
    visible=[]
    for j,r in enumerate(entries,1):
        labels.append(truths[r["number"]])
        visible.append({**r,"number":j})
    return visible,labels


def write_packet():
    rows,_=packet()
    (DEST/"masked.json").write_text(json.dumps(rows,indent=1,ensure_ascii=False))
    print("Prepared",len(rows),"permuted pairs.")


def score():
    rows,labels=packet()
    assert rows==json.loads((DEST/"masked.json").read_text())
    with (DEST/"matches.csv").open() as stream:
        votes=list(csv.DictReader(stream))
    items=[]
    for i,(r,v,label) in enumerate(zip(rows,votes,labels,strict=True),1):
        assert i==int(v["number"]) and v["choice"] in ("A","B","?") and v["note"]
        if r["endings"][0]==r["endings"][1]:
            assert v["choice"]=="?"
        result="unknown" if v["choice"]=="?" else ("matched" if v["choice"]==label["correct"] else "reversed")
        items.append(dict(**r,**label,result=result,choice=v["choice"],note=v["note"]))
    summary={m:{s:sum(r["method"]==m and r["result"]==s for r in items)
                for s in ("matched","reversed","unknown")} for m in ("first_draw","ending")}
    stats=dict(summary=summary,items=items,seed=SEED,permutation=ORDER,
               rule="One AI reader maps the first ending to opening A, B, or ? for ambiguous. This is an exploratory match test, not a grade for writing.")
    (DEST/"results.json").write_text(json.dumps(stats,indent=1))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["prompts","infer","prepare","show","score"])
    action=ap.parse_args().action
    if action=="prompts":
        json.dump(list(openings()),sys.stdout,indent=2)
    elif action=="infer":
        infer()
    elif action=="prepare":
        write_packet()
    elif action=="show":
        for r in json.loads((DEST/"masked.json").read_text()):
            print(r["number"],"A",r["openings"][0],"B",r["openings"][1])
            print("1",r["endings"][0],"\n2",r["endings"][1])
    else:
        score()
