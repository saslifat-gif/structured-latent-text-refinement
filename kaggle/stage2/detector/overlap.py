"""Document an earlier mechanism-panel overlap before reading the new comparison.

Preserve the sealed 83-case analysis. Report the same primary comparison on
the 56 openings that were absent from the earlier graded mechanism panel.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
ROOT = STAGE.parents[1]
BEFORE = ROOT / "results/draftfree/2026-12-18"
WORK = ROOT / "results/draftfree/2026-12-19/archive-screen"
sys.path.insert(0, str(STAGE))
from readings import freeze, read


def reserve():
    panel = BEFORE / "ai-mechanism/report.json"
    items = read(panel)["items"]
    prior = {r["story"] for r in items if "ratings" in r}
    order = read(WORK / "plan.json")["stories"]
    assert len(items) == 276 and set(order) <= {r["story"] for r in items}
    clean = [s for s in order if s not in prior]
    overlap = [s for s in order if s in prior]
    assert len(clean) == 56 and len(overlap) == 27
    freeze(WORK / "scope.json", dict(
        note="Correction to the archived plan. It excluded four main panels. A separate "
             "mechanism comparison previously graded endings for 27 of these 83 openings. "
             "All cases stay in the planned analysis. Repeat it on the 56 remaining cases.",
        first_read=clean, earlier_mechanism=overlap,
        old_sha256=sha256(panel.read_bytes()).hexdigest(),
        plan_sha256=sha256((WORK / "plan.json").read_bytes()).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))
    print("New to reading", len(clean), "earlier mechanism panel", len(overlap))


def analyze():
    from diagnostics import pairs
    scope = read(WORK / "scope.json")
    plan = read(WORK / "plan.json")
    assert sha256((WORK / "plan.json").read_bytes()).hexdigest() == scope["plan_sha256"]
    assert sha256(Path(__file__).read_bytes()).hexdigest() == scope["source_sha256"]
    report = read(WORK / "report.json")
    pools = dict(zip(plan["stories"], report["items"], strict=True))
    output = {}
    for label in ("first_read", "earlier_mechanism"):
        votes = [pools[k]["ratings"] for k in scope[label]]
        methods = {method: [r[method] >= 2 for r in votes] for method in plan["methods"]}
        output[label] = dict(n=len(votes), plausible={k: sum(v) for k, v in methods.items()},
            natural={k: sum(r[k] == 3 for r in votes) for k in methods},
            contrasts={a + "_vs_" + b: pairs(methods[a], methods[b]) for a, b in plan["contrasts"]})
        print(label, len(votes), output[label]["plausible"])
    for method in plan["methods"]:
        assert sum(v["plausible"][method] for v in output.values()) == report["summary"][method]["plausible"]
    freeze(WORK / "sensitivity.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("reserve", "analyze"))
    if parser.parse_args().step == "reserve":
        reserve()
    elif Path("/content").is_dir():
        analyze()
    else:
        raise SystemExit("Analyze on Colab")
