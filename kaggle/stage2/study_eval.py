"""Compare development-only sampling policies or a locked model against independent controls."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"results/draftfree/2026-12-18"
LOCAL_MINI = (ROOT.parent/"AI_eval/.hf_cache/hub/models--sentence-transformers--all-MiniLM-L6-v2/"
               "snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41")


def run(arms, folder, contrast="first",audit=True):
    task = [sys.executable,str(HERE/"evaluate.py"),"--out",str(folder),"--contrast",contrast]
    if LOCAL_MINI.exists():
        task += ["--embedding",str(LOCAL_MINI)]
    for name, filename, column in arms:
        task.extend(("--arm",name,str(filename),column))
    env = dict(os.environ,HF_HUB_OFFLINE="1",USE_TF="0",TOKENIZERS_PARALLELISM="false")
    subprocess.run(task,check=True,env=env)
    if audit:
        subprocess.run([sys.executable,str(HERE/"audit.py"),str(folder)],check=True,env=env)
    summary=json.loads((folder/"scores.json").read_text())["summary"]
    if audit:
        overlap=json.loads((folder/"overlap.json").read_text())["metrics"]
        for key,values in summary.items():
            values.update(overlap[key])
    with (folder/"metrics.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["method",*next(iter(summary.values()))])
        writer.writeheader()
        for key,values in summary.items():
            writer.writerow({"method":key,**values})


def pilot():
    const = OUT/"conditional/output/samples-1500.json"
    new = OUT/"embedding/output/samples-pilot.json"
    arms=[("gaussian",OUT/"gaussian/output/samples-1500.json","generated"),
          ("conditional",const,"generated")]
    for label,key in [("embedding","generated"),("prior_only","prior_only"),
                      ("shuffled","shuffled_prompt_output"),("unguided","unguided"),
                      ("second_seed","second_seed"),("no_layout","no_layout"),("fast8","fast")]:
        arms.append((label,new,key))
    for label,key in [("draft_5","d05_w32_draft_context"),("draft_3","d03_w64_draft_context"),
                      ("clean_draft","d00_w64_draft_context")]:
        arms.append((label,OUT/"assisted/drafts.json",key))
    arms.extend([("stage1_oracle",const,"oracle"),("reference_32",const,"reference_32"),
                 ("reference",const,"reference")])
    run(arms, OUT/"pilot-scores",contrast="all")


def dev(source,context=False):
    methods = ("review","twice","cascade","quick") if context else ("spaced","base","fast","strong","steady")
    arms=[]
    for method in methods:
        file=source/f"dev-{method}.json"
        if not file.exists():
            continue
        data=json.loads(file.read_text())
        assert len(data)==128
        # No rewriting between a candidate and the selected output.
        for row in data:
            assert all(row[k]==row["candidates"][i]["text"] for k,i in row["selected"].items())
        keys=["single","joint16"]
        if method in ("spaced","base"):
            keys+=["joint4","joint8","coherence16","fluency16","structure16"]
        arms.extend([(method+"_"+k,file,k) for k in keys])
    arms.append(("reference",arms[0][1],"reference"))
    run(arms,OUT/("context-scores" if context else "study-scores"),contrast="none")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("pilot","dev","context","matched"))
    ap.add_argument("--source",type=Path)
    options=ap.parse_args()
    if options.phase=="pilot":
        pilot()
    elif options.phase=="matched":
        # Keep this supplementary control in a separate score directory.
        source=OUT/"matched/assisted.json"
        run([("fused_5",source,"fused_5")],OUT/"matched/scores",contrast="none")
    else:
        context=options.phase=="context"
        dev(options.source or (OUT/("context/output" if context else "study/output")),context)
