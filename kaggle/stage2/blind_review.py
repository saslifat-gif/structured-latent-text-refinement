"""Create an anonymized sample for a single AI read-through. No model supplies these labels.

The assignment of methods to A, B and C is independent per prompt. Scores are
recorded before the mapping is joined. This is a qualitative AI check, never a
human rating. Inference, selection and evaluation do not consume any of the ratings.
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path
from collections import Counter
from evaluate import clean

OUT=Path(__file__).resolve().parents[2]/"results/draftfree/2026-12-18"
ARM = ("selected","single","draft_3")
SAMPLE=64
SEED=528259
RUBRIC={
    "0":"Broken wording or fragments make the core event hard to recover.",
    "1":"Readable parts, with a substantial grammar, identity, logic or progression failure.",
    "2":"Plausible, understandable continuation. Minor awkwardness or a generic ending is allowed.",
    "3":"Natural wording, consistent details and a clear progression through the ending."
}


def assignments():
    rng=random.Random(SEED)
    chosen=rng.sample(range(512),SAMPLE)
    for ix in chosen:
        yield ix,rng.sample(ARM,3)


def packet(tables,folder):
    assert all(len(tables[k])==512 for k in ARM)
    packet=[]
    for ix,order in assignments():
        prompts={tables[k][ix]["prompt"] for k in ARM}
        assert len(prompts)==1
        packet.append(dict(opening=prompts.pop(),**{name:clean(tables[k][ix]["text"])
                                                for name,k in zip("ABC",order)}))
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"masked.json").write_text(json.dumps(packet,indent=1,ensure_ascii=False))
    (folder/"rubric.json").write_text(json.dumps(dict(rubric=RUBRIC,usable="2 or 3",seed=SEED,
        sample=SAMPLE,normalization="Lowercase and normalize spaces and apostrophes across arms.",
        instruction="Judge each text independently. Ignore capitalization, spacing around contractions and whether this is the reference. Do not reward verbosity. A nonsensical event or unresolved major contradiction is a failure."),indent=2))


def show(folder,start,count):
    rows=json.loads((folder/"masked.json").read_text())
    for i,r in enumerate(rows[start-1:start+count-1],start):
        print(f"{i:02d}. {r['opening']}")
        for label in "ABC":
            print(label,r[label])


def wilson(s,n):
    z=1.96
    p=s/n
    d=1+z*z/n
    center=(p+z*z/(2*n))/d
    delta=z/d*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [round(center-delta,4),round(center+delta,4)]


def unmask(folder):
    ratings=list(csv.DictReader((folder/"ai-grades.csv").open()))
    hidden=json.loads((folder/"masked.json").read_text())
    assert len(ratings)==len(hidden)==SAMPLE
    ballots=[]
    for i,((ix,order),row,sample) in enumerate(zip(assignments(),ratings,hidden),1):
        assert int(row["number"])==i
        grade=[row[c] for c in "ABC"]
        assert all(v in RUBRIC for v in grade)
        # Identical text must receive the same grade within one prompt.
        for left in "ABC":
            for right in "ABC":
                if sample[left]==sample[right]:
                    assert row[left]==row[right],(i,"duplicate ratings must agree")
        ballots.append(dict(number=i,story=ix+1,order=order,opening=sample["opening"],
                    ratings={k:int(v) for k,v in zip(order,grade)},note=row["note"]))
    aggregates={}
    for k in ARM:
        counts=Counter(r["ratings"][k] for r in ballots)
        usable=counts[2]+counts[3]
        aggregates[k]=dict(counts=dict(sorted(counts.items())),usable=usable,total=len(ballots),
                          wilson95=wilson(usable,len(ballots)))
    pairs={}
    for other in ARM[1:]:
        diff=[r["ratings"]["selected"]-r["ratings"][other] for r in ballots]
        pairs[other]=dict(selected_higher=sum(d>0 for d in diff),same=sum(d==0 for d in diff),
                         selected_lower=sum(d<0 for d in diff))
    data=dict(rater="One AI read-through with method names hidden. No independent human review.",
              rubric=RUBRIC,sample=SAMPLE,seed=SEED,summary=aggregates,comparison=pairs)
    print(json.dumps(data,indent=2))
    (folder/"ai-review.json").write_text(json.dumps(dict(**data,items=ballots),indent=1))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("prepare","show","unmask"))
    ap.add_argument("--start",type=int,default=1)
    ap.add_argument("--count",type=int,default=8)
    ap.add_argument("--results",type=Path,default=OUT/"final-scores")
    ap.add_argument("--folder",type=Path,default=OUT/"ai-review")
    opts=ap.parse_args()
    if opts.action=="prepare":
        packet(json.loads((opts.results/"review.json").read_text()),opts.folder)
    elif opts.action=="show":
        show(opts.folder,opts.start,opts.count)
    else:
        unmask(opts.folder)
