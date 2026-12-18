"""Exact finite-pool expectations across uniformly sampled candidate subsets.

Condition on one saved pool per prompt. For score rank r starting at zero,
C(n-r-1,k-1)/C(n,k) is the chance of including that item and no higher item.
Average the probabilities within ties to represent uniformly random ordering.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
import re

import numpy as np
from evaluate import structure,grams,clean
from study_eval import OUT


def probabilities(values,k):
    n=len(values)
    if not 1<=k<=n or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected finite scores and a valid number of draws.")
    ties=defaultdict(list)
    for i,v in enumerate(values):
        ties[v].append(i)
    result=np.zeros(n)
    start=0
    for v in sorted(ties,reverse=True):
        ix=ties[v]
        end=start+len(ix)
        mass=(math.comb(n-start,k)-math.comb(n-end,k))/math.comb(n,k)
        result[ix]=mass/len(ix)
        start=end
    assert abs(result.sum()-1)<1e-10
    return result


def ranking_percentile(scores):
    # Half credit for ties, excluding self. Random draws have expectation 0.5.
    u=np.asarray(scores)
    gap=u[:,None]-u[None,:]
    return ((gap>0).sum(1)+.5*((gap==0).sum(1)-1))/(len(scores)-1)


def reduction(x,indices):
    s=x[indices].mean(1)
    return dict(mean=float(x.mean()),bootstrap95=np.percentile(s,[2.5,97.5]).tolist())


def estimate(rows,term,rule):
    sizes=(1,4,8,16,32)
    keys=["three_ends","adjacent","repeated_bigram","repeated_4","prompt_5gram","words"]
    if term:
        keys.append("classifier_percentile")
        assert len(rows)==len(term)
    matrix=[]
    for i,r in enumerate(rows):
        values=r["objectives"][rule]
        texts=r["candidates"]
        assert len(values)==len(texts)==32
        entries=[]
        if term:
            t=term[i]
            assert t["prompt"]==r["prompt"] and sorted(t["pool"])==list(range(32))
            rewards=ranking_percentile(np.asarray(t["scores"])[np.argsort(t["pool"])])
        for j,text in enumerate(texts):
            metrics=structure(r["prompt"],text)
            seq=grams(re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?",clean(text)),4)
            metrics["repeated_4"]=len(set(seq))<len(seq)
            if term:
                metrics["classifier_percentile"]=float(rewards[j])
            entries.append([float(metrics[key]) for key in keys])
        chance=np.stack([probabilities(values,k) for k in sizes])
        matrix.append(chance@np.asarray(entries))
    values=np.stack(matrix)
    if term:
        assert np.allclose(values[:,0,-1],.5)
    ix=np.random.default_rng(5018).integers(0,len(matrix),size=(5000,len(matrix)))
    summary={}
    for j,k in enumerate(sizes):
        summary[k]={key:reduction(values[:,j,h],ix) for h,key in enumerate(keys)}
        for h,key in enumerate(keys):
            summary[k][key]["minus_one"]=reduction(values[:,j,h]-values[:,0,h],ix)
            summary[k][key]["minus_32"]=reduction(values[:,j,h]-values[:,-1,h],ix)
    return dict(rule=rule,prompts=len(matrix),draws=32,summary=summary,
                scope="All uniform subsets within the saved pool. Ties share equal probability. The 95% intervals resample prompts, keeping candidate sets fixed. Classifier agreement is a diagnostic, not a judgment of story quality.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev",choices=["base","narrative","warm"])
    args=ap.parse_args()
    if args.dev:
        folder=OUT/"selection-scores"
        rows=json.loads((OUT/f"selection/output/dev-{args.dev}.json").read_text())
        source=args.dev
        rule="joint"
        extra=None
    else:
        root=OUT/"confirmation/output"
        folder=OUT/"final-scores"
        rows=json.loads((root/"confirm-final.json").read_text())
        extra=json.loads((root/"confirm-extra-final.json").read_text())
        rule=json.loads((OUT/"protocol.json").read_text())["selection"]
        source="final"
    output=estimate(rows,extra,rule)
    folder.mkdir(exist_ok=True,parents=True)
    (folder/(source+"-curve.json")).write_text(json.dumps(output,indent=2,allow_nan=False))
    with (folder/(source+"-curve.csv")).open("w",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["draws","measure","mean","low","high","minus_one","minus_one_low","minus_one_high","minus_32","minus_32_low","minus_32_high"])
        for k,stats in output["summary"].items():
            for column,v in stats.items():
                w.writerow([k,column,v["mean"],*v["bootstrap95"],v["minus_one"]["mean"],
                            *v["minus_one"]["bootstrap95"],v["minus_32"]["mean"],*v["minus_32"]["bootstrap95"]])
    print(source,rule,[(k,round(s["repeated_bigram"]["mean"],3)) for k,s in output["summary"].items()])


if __name__=="__main__":
    main()
