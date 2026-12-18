"""Record one setting from the selector sweep before generating the 512 independent endings."""
import argparse
import hashlib
import json
from build_comparison import comparison, HERE, EVENTS
from compare_outputs import checked
from study_eval import OUT


def lock(method,selection,rationale):
    folder="events" if method in EVENTS["configs"] else "selection"
    root=OUT/folder/"output"
    checked(root,"dev")
    study=json.loads((root/"dev-protocol.json").read_text())
    config=study["settings"]["configs"][method].copy()
    saved=json.loads((root/f"dev-{method}.json").read_text())
    assert all(selection in r["objectives"] for r in saved)
    config["selection"]=selection
    settings=dict(split="confirm",seed=87219,shortlist=config["draws"],soft_cap=1240,locked=True,
                  context_check=True,configs={"final":config})
    hashes={k:study[k] for k in ("generator_sha256","judge_sha256","reader_sha256")}
    if folder=="events" and not method.startswith("pre_"):
        settings["adapted"]=True
        hashes["events_sha256"]=study["events_sha256"]
    sources={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in (
             "selection.py","run_selection.py","verifier.py","reader.py","quality.py","parallel.py",
             "fusion.py","reconsider.py","continuous.py","stories.py","events.py","train_events.py",
             "compare_outputs.py","blind_review.py","screen.py","pool_read.py","counterfactual.py",
             "consistency.py","budget_curve.py","diagnostics.py")}
    protocol=dict(**config,**hashes,kaggle=settings,method_parameters=study["recipes"][method],
                  dev_split_sha256=study["split_hash"],confirm_split_sha256=study["splits"]["confirm"],
                  source_hashes=sources,rationale=rationale,dev_study=folder,dev_name=method,
                  primary="Final word choice from soft-state selection. No ending, length, or terminal text is input to this selector.",
                  secondary="A separate classifier scores each complete text. The top eight by blend and full pool results reuse these same scores.",
                  controls=["single","draft_3","draft_5","gaussian","conditional","reference","no_support","no_flow"],
                  review={"arms":["selected","single","draft_3"],"seed":528259,"sample":64,"usable":[2,3]},
                  exploratory={"arms":["selected","verified","verified8"],"seed":17301,"sample":64,"usable":[2,3]},
                  pool_review={"seed":189704,"sample":12,"candidates":32,"usable":[2,3]})
    file=OUT/"protocol.json"
    if file.exists():
        assert json.loads(file.read_text())==protocol,"This split already has a frozen configuration."
    else:
        with file.open("x") as stream:
            json.dump(protocol,stream,indent=2)
            stream.write("\n")
    comparison(settings)
    print(f"Protocol SHA-256 {hashlib.sha256(file.read_bytes()).hexdigest()}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method")
    parser.add_argument("selection")
    parser.add_argument("--rationale",required=True)
    args=parser.parse_args()
    lock(args.method,args.selection,args.rationale)
