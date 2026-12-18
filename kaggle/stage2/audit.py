"""Audit literal repetition, training overlap and copying without a retrieval index at generation."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from evaluate import clean,grams
from held_out import corpus
from stories import human_rows


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?",clean(text))


def check(tables,train,full):
    # Invert the query on the evaluation side. Only store n-grams that we actually look for.
    wanted=set()
    for records in tables.values():
        for row in records:
            wanted.update(grams(words(row["text"]),8))
    found=set()
    exact=set()
    for p,r in train:
        exact.add(tuple(words(r)))
        found.update(g for g in grams(words(p+' '+r),8) if g in wanted)
    results={}
    for k,records in tables.items():
        flags=[]
        for row in records:
            w=words(row["text"])
            p=words(row["prompt"])
            four=grams(w,4)
            eight=grams(w,8)
            repeated = bool(four) and len(set(four)) < len(four)
            flags.append(dict(training_8=bool(found.intersection(eight)),prompt_8=bool(set(grams(p,8)).intersection(eight)),
                              exact_training=bool(w) and tuple(w) in exact,repeated_4=repeated,
                              dominant=max(Counter(w).values(),default=0)/max(1,len(w)),
                              low_variety=len(w)>5 and len(set(w))/len(w)<.45))
        counts = {key:sum(r[key] for r in flags) for key in flags[0]}
        if full is not None:
            for i,r in enumerate(flags): full[k][i].update(r)
        results[k]={k:round(v/len(records),6) for k,v in counts.items()}
    return results


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path,help="Directory containing per_prompt.json from evaluate.py")
    args=ap.parse_args()
    rows=json.loads((args.directory/"per_prompt.json").read_text())
    # Use *all* five-sentence stories on the train side, including unused training rows.
    data=corpus()
    train=list(human_rows(data["train"],set()))
    audit=check(rows,train,rows)
    out={"all_eligible_train_stories":len(train),"metrics":audit}
    (args.directory/"overlap.json").write_text(json.dumps(out,indent=2))
    (args.directory/"review.json").write_text(json.dumps(rows,indent=1))
    with (args.directory/"review.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["prompt_id","prompt",*rows])
        for i,row in enumerate(next(iter(rows.values()))):
            values=[i+1,row["prompt"]]+[m[i]["text"] for m in rows.values()]
            writer.writerow(["'"+v if isinstance(v,str) and v.startswith(("=","+","-","@","\t","\r")) else v for v in values])
    print(json.dumps(out))


if __name__=="__main__":
    main()
