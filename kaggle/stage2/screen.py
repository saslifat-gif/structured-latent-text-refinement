"""Small label-hidden development screens and an independent, exploratory classifier check."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from blind_review import RUBRIC, assignments
from evaluate import clean

OUT=Path(__file__).resolve().parents[2]/"results/draftfree/2026-12-18"


def plan(phase):
    ids=random.Random(35297).sample(range(128),48)
    new=random.Random(28991).sample(sorted(set(range(128))-set(ids)),48)
    if phase=="sampling":
        return ["base_blend32","warm_blend32","narrative_blend32"],ids[:24]
    if phase=="extra":
        skip={ix for ix,_ in assignments()}
        return ["selected","verified","verified8"],random.Random(17301).sample(sorted(set(range(512))-skip),64)
    if phase=="pace":
        methods=("pre_overlap","overlap","blocks","cool","open","together")
        return ["narrative_joint32",*[name+"_clarity32" for name in methods]],new[:24]
    if phase=="consistency":
        return ["joint32","clarity32","masked32"],sorted(set(range(128))-set(ids)-set(new))
    if phase.startswith("compare_"):
        name=phase.removeprefix("compare_")
        return ["narrative_joint32","narrative_detail32",*[name+"_"+k+"32" for k in ("joint","clarity","detail")]],new[24:]
    assert phase in {"base","warm","narrative"}
    return [phase+"_"+rule+"32" for rule in ("joint","blend","detail","reader")],ids[24:]


def records(phase):
    names,ids=plan(phase)
    shuffler=random.Random(82219 if phase=="consistency" else 8117)
    for i in ids:
        yield i,dict(zip("ABCDEFGH",shuffler.sample(names,len(names))))


def masked(phase,tables):
    samples=[]
    for ix,order in records(phase):
        prompts={tables[k][ix]["prompt"] for k in order.values()}
        assert len(prompts)==1
        samples.append(dict(opening=prompts.pop(),**{c:clean(tables[k][ix]["text"]) for c,k in order.items()}))
    return samples


def reveal(phase,rows,values):
    assert len(rows)==len(values)==len(plan(phase)[1])
    counts={name:Counter() for name in plan(phase)[0]}
    ballots=[]
    for j,((ix,order),r,v) in enumerate(zip(records(phase),rows,values),1):
        assert len(v)==len(order) and all(a in RUBRIC for a in v),j
        assert len({r[c] for c in order})==len({(r[c],a) for c,a in zip(order,v)}),j
        scores={k:int(a) for k,a in zip(order.values(),v)}
        for k,s in scores.items():
            counts[k][s]+=1
        ballots.append(dict(number=j,story=ix+1,order=order,ratings=scores))
    summary={k:dict(usable=c[2]+c[3],natural=c[3],n=sum(c.values()),counts=dict(c)) for k,c in counts.items()}
    print(json.dumps(summary,indent=2))
    return dict(phase=phase,summary=summary,items=ballots,rubric=RUBRIC,
                review="AI ratings entered with labels hidden. Development or exploratory use only.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=["sampling","base","warm","narrative","extra","pace","consistency",
                     *["compare_"+s for s in ("pre_overlap","overlap","blocks","cool","open","together")]])
    ap.add_argument("--scores",type=Path,help="Directory with review.json")
    ap.add_argument("--grades",help="One string of digits per question, separated by spaces.")
    args=ap.parse_args()
    phase=args.phase
    source=args.scores or OUT/("final-scores" if phase=="extra" else "selection-scores")
    folder=OUT/"ai-screens"/phase
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/"masked.json"
    if phase=="consistency":
        rows=[]
        for i,order in records(phase):
            item=json.loads((folder/f"dev-{i:03d}.json").read_text())
            rows.append(dict(opening=item["prompt"],**{c:item[k] for c,k in order.items()}))
    else:
        tables=json.loads((source/"review.json").read_text())
        if phase=="pace" or phase.startswith("compare_"):
            second=args.scores or OUT/"events-scores"
            tables.update(json.loads((second/"review.json").read_text()))
            tables.update(json.loads((OUT/"selection-scores/review.json").read_text()))
        rows=masked(phase,tables)
    if not file.exists():
        file.write_text(json.dumps(rows,indent=1,ensure_ascii=False))
    assert rows==json.loads(file.read_text())
    if args.grades:
        saved=reveal(phase,rows,args.grades.split())
        result=folder/"ratings.json"
        if result.exists():
            assert json.loads(result.read_text())==json.loads(json.dumps(saved))
        else:
            result.write_text(json.dumps(saved,indent=1))
    else:
        print(len(rows),"label-hidden prompts saved in",file)


if __name__=="__main__":
    main()
