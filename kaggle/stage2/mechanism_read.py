"""Exploratory masked reading of all previously ungraded openings.

The six alternatives were already saved by the locked comparison. Only distinct
strings are displayed, in random order. A row with no differing output is a tie
on every comparison by construction. This study measures differences only.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

from blind_review import assignments, RUBRIC
from evaluate import clean
from screen import plan
from pool_read import orders
from study_eval import OUT

DEST=OUT/"ai-mechanism"
SEED=21057
ARMS=("selected","nearest","no_flow","rerank_no_flow","no_support","rerank_no_support")


def read(path):
    return json.loads(path.read_text())


def ordered_indices(matched):
    groups=[{i for i,_ in assignments()},set(plan("extra")[1]),{i for i,_ in orders()},set(matched)]
    assert list(map(len,groups))==[64,64,12,96]
    reserved=set().union(*groups)
    assert len(reserved)==236 and reserved.issubset(range(512))
    remainder=sorted(set(range(512))-reserved)
    return random.Random(SEED).sample(remainder,len(remainder))


def packet(tables,indices):
    samples=[]
    mapping=[]
    rng=random.Random(SEED+1)
    for i in indices:
        openings={tables[k][i]["prompt"] for k in ARMS}
        assert len(openings)==1
        answers={k:clean(tables[k][i]["text"]) for k in ARMS}
        # Start from sorted text so even the tie-breaking order ignores the method.
        group=sorted(set(answers.values()))
        rng.shuffle(group)
        key={name:group.index(value) for name,value in answers.items()}
        number=None
        if len(group)>1:
            samples.append(dict(opening=openings.pop(),endings=group))
            number=len(samples)
        mapping.append(dict(story=i+1,number=number,key=key))
    return samples,mapping


def delta(values):
    from diagnostics import pairs
    a,b=zip(*values,strict=True)
    stats=pairs(a,b)
    # The two categories of absolute ties are unknowable on identical cases.
    return {k:v for k,v in stats.items() if k not in {"both","neither"}}


def summarize(samples,records,grades):
    assert len(grades)==len(samples)
    for j,(row,g) in enumerate(zip(samples,grades,strict=True),1):
        assert len(g)==len(row["endings"]) and all(x in RUBRIC for x in g),j
    for record in records:
        n=record["number"]
        if n is not None:
            s=grades[n-1]
            record["ratings"]={k:int(s[index]) for k,index in record["key"].items()}
    result={}
    for arm in ARMS[1:]:
        differences=[]
        pairs=[]
        changed=0
        for r in records:
            differs=r["key"]["selected"]!=r["key"][arm]
            if differs:
                changed+=1
                x,y=r["ratings"]["selected"],r["ratings"][arm]
            else:
                x=y=0  # Only differences enter the inference. No absolute grade is assigned.
            differences.append((x>y)-(x<y))
            pairs.append((x>=2,y>=2))
        c=Counter(differences)
        result[arm]=dict(different_texts=changed,higher=c[1],tied=c[0],lower=c[-1],
                         usable_difference=delta(pairs))
    return dict(seed=SEED,openings=len(records),graded=len(samples),
                strings=sum(len(row["endings"]) for row in samples),
                contrasts=result,items=records,rubric=RUBRIC,
                scope="Exploratory differences, primary minus alternative, on all previously ungraded prompts. Identical normalized texts always tie. One AI reading. No individual acceptability rate is estimated. Intervals are per comparison without multiplicity adjustment.")


def save(path,value):
    if path.exists():
        assert read(path)==json.loads(json.dumps(value)),path
    else:
        with path.open("x") as f:
            json.dump(value,f,indent=1,ensure_ascii=False,allow_nan=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","prepare","score"))
    args=ap.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    indices=ordered_indices(read(OUT/"matched/design.json")["indices"])
    save(DEST/"design.json",dict(seed=SEED,indices=indices,arms=ARMS,
         sha256=sha256(Path(__file__).read_bytes()).hexdigest()))
    if args.action=="plan":
        print(len(indices),"fresh prompts")
        return
    tables=read(OUT/"final-scores/review.json")
    samples,records=packet(tables,indices)
    save(DEST/"masked.json",samples)
    if args.action=="prepare":
        print(len(samples),"different panels;",sum(len(r["endings"]) for r in samples),"texts")
        return
    with (DEST/"grades.csv").open(newline="") as stream:
        votes=list(csv.DictReader(stream))
        assert [int(r["number"]) for r in votes]==list(range(1,len(samples)+1))
    report=summarize(samples,records,[r["grades"] for r in votes])
    save(DEST/"report.json",report)
    print(json.dumps(report["contrasts"],indent=2))


if __name__=="__main__":
    main()
