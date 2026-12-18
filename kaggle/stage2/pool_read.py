"""Read 12 full candidate sets with scores, selection indices and method names hidden."""
import argparse
import csv
import json
import random
from pathlib import Path

from blind_review import RUBRIC,assignments
from screen import plan
from evaluate import clean

OUT=Path(__file__).resolve().parents[2]/"results/draftfree/2026-12-18"
DEST=OUT/"ai-pool"
N=12
SEED=189704


def orders():
    used={ix for ix,_ in assignments()}|set(plan("extra")[1])
    chooser=random.Random(SEED)
    assert len(used)==128
    for i in chooser.sample(sorted(set(range(512))-used),N):
        yield i,chooser.sample(range(32),32)


def packet(rows):
    data=[]
    for ix,order in orders():
        row=rows[ix]
        assert len(row["candidates"])==32
        data.append({"opening":row["prompt"],"endings":[clean(row["candidates"][j]) for j in order]})
    return data


def unmask(rows,text,data,ballots):
    results=[]
    for number,((ix,order),case,b) in enumerate(zip(orders(),data,ballots,strict=True),1):
        assert number==int(b["number"])
        chars=b["grades"].replace(" ","")
        assert len(chars)==32 and all(c in RUBRIC for c in chars),number
        words=case["endings"]
        assert len(set(words))==len(set(zip(words,chars))),("duplicate ratings",number)
        scores=[int(chars[order.index(i)]) for i in range(32)]
        assert rows[ix]["prompt"]==text[ix]["prompt"]
        picks=dict(single=0,selected=rows[ix]["indices"]["selected"],
                   verified=text[ix]["index"],verified8=text[ix]["index8"])
        results.append(dict(number=number,story=ix+1,ratings=scores,indices=picks,
                            accepted=sum(v>=2 for v in scores),best=max(scores),
                            chosen={k:scores[v] for k,v in picks.items()},note=b["note"]))
    accepted=sum(row["accepted"] for row in results)
    summary=dict(prompts=N,candidates=N*32,usable=accepted,
                 any_usable=sum(row["best"]>=2 for row in results),
                 any_natural=sum(row["best"]==3 for row in results),methods={})
    for k in results[0]["chosen"]:
        summary["methods"][k]=dict(usable=sum(r["chosen"][k]>=2 for r in results),
                       passed_over_usable=sum(r["chosen"][k]<2<=r["best"] for r in results),
                       strictly_better_available=sum(r["best"]>r["chosen"][k] for r in results))
    return dict(seed=SEED,summary=summary,items=results,rubric=RUBRIC,
                design="One AI read-through of all candidates in random order. No ranks or winning identities were shown. These 12 prompts are outside both other screens. This checks opportunity in the pool, not achievable performance on all prompts.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("prepare","show","unmask"))
    ap.add_argument("--start",type=int,default=1)
    ap.add_argument("--count",type=int,default=2)
    args=ap.parse_args()
    source=OUT/"confirmation/output"
    rows=json.loads((source/"confirm-final.json").read_text())
    data=packet(rows)
    path=DEST/"masked.json"
    DEST.mkdir(parents=True,exist_ok=True)
    if args.action=="prepare":
        path.write_text(json.dumps(data,indent=1,ensure_ascii=False))
        print("Prepared",N,"sets of 32")
        return
    assert data==json.loads(path.read_text())
    if args.action=="show":
        for i,r in enumerate(data[args.start-1:args.start-1+args.count],args.start):
            print(f"Case {i}.",r["opening"])
            for j,t in enumerate(r["endings"],1):
                print(j,t)
    else:
        term=json.loads((source/"confirm-extra-final.json").read_text())
        with (DEST/"grades.csv").open() as stream:
            report=unmask(rows,term,data,list(csv.DictReader(stream)))
        (DEST/"report.json").write_text(json.dumps(report,indent=1))
        print(json.dumps(report["summary"],indent=2))


if __name__=="__main__":
    main()
