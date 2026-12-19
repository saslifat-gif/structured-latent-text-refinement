"""Build a separate, offline comparison for the phrase discount and eight-choice study."""
import argparse
import json

from report import make, OUTPUT
from study_eval import run, HERE
from receipts import digest

ROOT=OUTPUT/"fresh"
FIELDS=["specific","clarity","joint","shortlist","fused_5","single","reference"]


def read(path):
    return json.loads(path.read_text())


def rows():
    d=read(ROOT/"design.json")
    assert all(digest(HERE/k)==sha for k,sha in d["source_hashes"].items())
    controls=read(ROOT/"controls.json")
    answers=read(ROOT/"assisted.json")
    openings=read(ROOT/"openings.json")
    assert len(openings)==d["n"]==96
    items=[]
    for i,(p,control,answer) in enumerate(zip(openings,controls,answers,strict=True)):
        raw=read(ROOT/"generated"/f"{i:03}.json")
        extra=read(ROOT/"scored"/f"{i:03}.json")
        assert p==raw["prompt"]==answer["prompt"]==control["prompt"]==extra["prompt"]
        assert raw["seed"]==d["seed"]+100003*i
        assert extra["pool"]==sorted(range(32),key=lambda j:-raw["objectives"]["blend"][j])[:8]
        j=extra["pool"][max(range(8),key=extra["scores"].__getitem__)]
        assert j==extra["index"] and raw["candidates"][j]==extra["verified"]
        r=dict(prompt=p,reference=control["reference"],fused_5=answer["fused_5"],
               single=raw["candidates"][0],shortlist=extra["verified"])
        for k in ("specific","clarity","joint"):
            ix=max(range(32),key=raw["objectives"][k].__getitem__)
            r[k]=raw["candidates"][ix]
            assert r[k]==raw["choices"][k] and raw["indices"][k]==ix
        items.append(r)
    return items


def evaluate():
    data=rows()
    file=ROOT/"combined.json"
    file.write_text(json.dumps(data,ensure_ascii=False))
    run([(k,file,k) for k in FIELDS],ROOT/"scores")


def build():
    report=read(ROOT/"report.json")
    assert report["study"]==digest(ROOT/"design.json")
    saved=read(ROOT/"scores/review.json")
    for item,vote in zip(rows(),report["items"],strict=True):
        i=vote["number"]-1
        assert vote["prompt"]==item["prompt"]
        for key in FIELDS:
            assert item["prompt"]==saved[key][i]["prompt"] and item[key]==saved[key][i]["text"]
    sums=report["summary"]
    contrasts=report["contrasts"]
    info=dict(followup=True,grades={str(r["number"]):r["ratings"] for r in report["items"]},
              panels=[],cases={})
    target=contrasts["specific_vs_clarity"]
    for title,caption,keys in [
        ("Does the phrase discount help?",
         f"Adding the penalty changed {target['changed']} of 96 endings. A higher grade went to the adjusted choice {target['better']} times, to the original confidence selector {target['worse']} times. The remaining {target['tied']} tied.",
         ("specific","clarity","joint")),
        ("Can ranking close the gap?",
         "The same 96 openings. The text classifier scores eight finished candidates. The older joint model has access to a corrupted human ending.",
         ("joint","shortlist","fused_5"))]:
        counts={k:dict(n=sums[k]["n"],usable=sums[k]["plausible"],natural=sums[k]["natural"]) for k in keys}
        info["panels"].append(dict(title=title,caption=caption,counts=counts))
    for name,match in [
        ("swapped",lambda o,v:o["specific"]!=o["clarity"]),
        ("helped",lambda o,v:v["specific"]>v["clarity"]),
        ("hurt",lambda o,v:v["specific"]<v["clarity"]),
        ("textwin",lambda o,v:v["shortlist"]>v["joint"])]:
        info["cases"][name]=[r["number"] for r in report["items"] if match(r["order"],r["ratings"])]
    labels={
        "specific":("Phrase discount","Prompt only","Subtract the expected cost of overused words and phrases from the confidence score. The penalty is based on 570 groups of up to three word pieces. Its weight is 0.48."),
        "clarity":("Without discount","Prompt only","The same confidence, syntax, fluency, coherence and repetition terms. No cost for overused phrases."),
        "joint":("Original selector","Prompt only","The frozen coherence, fluency and repetition selector used in the 512-opening experiment."),
        "shortlist":("Text ranking · eight","Text ranked","The combined reader nominates eight candidates. Skywork scores them and returns one unchanged ending. It sees the finished texts."),
        "fused_5":("Joint model · 5% deletion","Assisted","The earlier joint model sees the reference ending with 5% deletion of eligible word pieces. It uses the draft mask, 16 metric updates and the auxiliary readout.")}
    lede=("A separate comparison on 96 new openings. The opening and human ending both fit the shorter model. The main comparison isolates the cost of overused phrases.")
    setup=("The generation input is a short opening and a random seed. All three soft selectors share 32 candidates and decide before final decoding. The phrase table compares generated development samples with the frequency of short phrases in training endings. "
           "For an extra check, a larger classifier receives eight finished candidates. The assisted model receives most of the original ending. These 96 prompts were reserved after the 512-story experiment and share no tokenized opening with its splits or the training set.")
    make(ROOT/"scores",OUTPUT/"Follow-up.html","specific","clarity","New short stories",lede,setup,
         keys=FIELDS,updates=labels,insights=info,date="18–19 Dec 2026")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["evaluate","build"])
    (evaluate if parser.parse_args().action=="evaluate" else build)()
