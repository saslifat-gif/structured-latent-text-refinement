"""Join the local fact labels to the verified, already generated Colab replay."""
import ast
import csv
import json
import random

import numpy as np

from tally import ROOT as REPO, STAGE, FOLDERS, clean, digest, freeze, read
from counterfactual import openings

ROOT = REPO / FOLDERS["facts"]
OUT = ROOT.parent
SEED = 93205
WEIGHT = 1.0


def rubric():
    module = ast.parse((STAGE / "grounding.py").read_text())
    node, = (item for item in module.body if isinstance(item, ast.Assign)
             and getattr(item.targets[0], "id", "") == "RUBRIC")
    return ast.literal_eval(node.value)


RUBRIC = rubric()


def check_design():
    assert read(ROOT / "design.json") == dict(
        weight=WEIGHT, order=SEED, sha256=digest(STAGE / "grounding.py"),
        experiment=digest(OUT / "protocol.json"), pairs=digest(OUT / "counterfactual/results.json"),
        rubric=RUBRIC, n=16, candidates=32,
        scope="Exploratory reuse of 16 known fact pairs. Score each distinct text without a method, draw number or source label. Use the better matching fact and require plausibility for an uppercase grade.")


def read_pair(i, side, prompt, seed):
    row = read(ROOT / f"{i:02}-{side}.json")
    old = read(OUT / f"counterfactual/pair-{i:02}-{side}.json")
    assert row["prompt"] == old["prompt"] == prompt and row["seed"] == old["seed"] == seed
    assert len(row["words"]) == len(row["gain"]) == len(row["primary"]) == 32
    assert row["indices"]["single"] == 0 and row["words"][0] == old["first_draw"]
    assert row["indices"]["joint"] == old["selected_index"] - 1
    assert row["words"][row["indices"]["joint"]] == old["ending"]
    for arm, weight in (("joint", 0), ("recovery", WEIGHT)):
        # Same float32 operation as the Colab logits, without a model dependency.
        scores = np.asarray(row["primary"], dtype=np.float32) + np.float32(weight) * np.asarray(row["gain"], dtype=np.float32)
        assert np.isfinite(scores).all() and int(scores.argmax()) == row["indices"][arm]
    return row


def packet(i,prompts,seed):
    raw=[read_pair(i,j,p,seed) for j,p in enumerate(prompts)]
    unique=list(dict.fromkeys(clean(t) for r in raw for t in r["words"]))
    random.Random(SEED+7919*i).shuffle(unique)
    return dict(pair=i,openings=prompts,options=unique),raw


def evaluate():
    check_design()
    with (ROOT/"grades.csv").open() as file:
        votes=list(csv.DictReader(file))
    output=[]
    for i,((prompts,seed),row) in enumerate(zip(openings(),votes,strict=True),1):
        visible,raw=packet(i,prompts,seed)
        assert visible==read(ROOT/f"packet-{i:02}.json")
        assert int(row["pair"])==i
        grades=row["grades"].replace(" ","")
        assert len(grades)==len(visible["options"]) and all(x in RUBRIC for x in grades)
        mapping=dict(zip(visible["options"],grades,strict=True))
        sides=[]
        for j,record in enumerate(raw):
            key="AB"[j]
            assigned=[mapping[clean(t)] for t in record["words"]]
            selected={k:assigned[ix] for k,ix in record["indices"].items()}
            sides.append(dict(key=key,labels=assigned,selected=selected,usable=assigned.count(key),
                              aligned=sum(g.upper()==key for g in assigned),
                              available=[q for q,g in enumerate(assigned) if g==key]))
        output.append(dict(pair=i,seed=seed,sides=sides))
    sides=[s for r in output for s in r["sides"]]
    summary=dict(pool=len(sides)*32,aligned=sum(s["aligned"] for s in sides),
                 plausible=sum(s["usable"] for s in sides),any_aligned=sum(s["aligned"]>0 for s in sides),
                 any_plausible=sum(s["usable"]>0 for s in sides),
                 both_available=sum(all(s["usable"]>0 for s in r["sides"]) for r in output))
    for method in ("single","joint","recovery"):
        success=[s["selected"][method]==s["key"] for s in sides]
        summary[method]=dict(usable=sum(success),
            aligned=sum(s["selected"][method].upper()==s["key"] for s in sides),
            unclear=sum(s["selected"][method]=="?" for s in sides),
            both=sum(all(s["selected"][method]==s["key"] for s in r["sides"]) for r in output))
    freeze(ROOT/"report.json",dict(summary=summary,items=output,design=digest(ROOT/"design.json")))
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use normal Python with assertions enabled")
    evaluate()
