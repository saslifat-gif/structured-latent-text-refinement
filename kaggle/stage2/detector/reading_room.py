"""Build a private, dependency-free comparison of the label-hidden evaluations."""
from hashlib import sha256
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "results/draftfree"
TODAY = ROOT / "2026-12-19"
LABELS = {
    "original": "Original selector", "joint": "Original selector", "detected": "Detector ranking",
    "revision": "Soft revision", "reference": "Human ending", "skywork": "Full text ranking",
    "base_mix": "Combined · frozen", "mix": "Combined · trained", "assisted": "With a draft",
    "fused_5": "With a draft", "specific": "Phrase discount", "clarity": "No discount",
    "shortlist": "Text ranking · eight",
    "branches": "Final sentence · 12 more",
    "untrained": "Extra weight · frozen",
    "emphasis": "Extra weight · frozen",
    "assisted64": "With a draft · 64 slots",
    "first8": "Original · 8 draws",
    "limited": "New rules · event model only",
    "combined8": "Shared prior · 8 draws",
    "combined_detector": "Shared prior · detector",
    "first8_text": "Original 8 · text ranking",
    "combined_text": "Shared 8 · text ranking",
}
STUDIES = [
    (TODAY / "revision", "Before decoding",
     "Three prompt-only methods use the same 32 draws. The revision can change up to two soft positions per draw. The human ending is a separate reading control."),
    (TODAY / "mixed", "Eight draws",
     "This panel uses the same 96 openings and ratings as Before decoding. The two models share seeds and predicted lengths for eight draws. The event-only control keeps the new word restrictions and turns off diffusion scores. Text ranking uses Skywork. The original selector also appears with all 32 draws. Only the 64-slot assisted control sees a draft."),
    (TODAY / "archive-screen", "After decoding",
     "These 83 openings come from the earlier 512. A separate check had already graded some endings for 27 of them. The combined selectors use Skywork, the original score and either frozen or trained ELECTRA. Only the assisted control sees a draft."),
    (ROOT / "2026-12-18/fresh", "Phrase discount",
     "The rare-phrase comparison uses 96 reserved openings. Shortlisting scores eight complete candidates. The assisted model receives the original ending with a 5% word-deletion probability."),
    (TODAY / "weight-control", "Detector weight",
     "Exploratory reanalysis of the same 83 archived openings. Both variants add the same weight to a detector score. One uses the frozen pretrained detector and one uses the Kaggle adapter. Both choose a finished text. Original grades take priority for every previously read ending."),
]


def read(path):
    return json.loads(path.read_text())


def panel(directory, title, description):
    data = read(directory / "report.json")
    natural = read(directory / "natural.json")
    items = data["items"]
    keys = list(data["summary"])
    if directory.name == "mixed":
        # Show only methods in this panel's contrasts. Keep rating and text identities intact.
        parent = read(TODAY / "assisted64/report.json")
        used = {name for pair in data["contrasts"] for name in pair.split("_vs_")}
        keys = [k for k in keys if k in used]
        data["summary"] = {k: data["summary"][k] for k in keys}
        for old, row in zip(parent["items"], items, strict=True):
            assert old["prompt"] == row["prompt"] and old["number"] == row["number"]
            assert all(row["ratings"][k] == v for k, v in old["ratings"].items())
            assert all(row["endings"][row["order"][k]] == old["endings"][j] for k, j in old["order"].items())
            shown = sorted({row["order"][k] for k in keys})
            row["endings"] = [row["endings"][j] for j in shown]
            row["order"] = {k: shown.index(row["order"][k]) for k in keys}
            row["ratings"] = {k: row["ratings"][k] for k in keys}
    for extra in ("branches", "soft-control", "assisted64"):
        if directory.name != "revision" or not (TODAY / extra / "report.json").is_file():
            continue
        expanded = read(TODAY / extra / "report.json")
        for old, new in zip(items, expanded["items"], strict=True):
            assert old["prompt"] == new["prompt"] and old["number"] == new["number"]
            for k, v in old["ratings"].items():
                assert new["ratings"][k] == v
                assert old["endings"][old["order"][k]] == new["endings"][new["order"][k]]
        data["contrasts"].update(expanded["contrasts"])
        natural.update(read(TODAY / extra / "natural.json"))
        items = expanded["items"]
        data["summary"] = expanded["summary"]
        keys = list(data["summary"])
        if extra == "branches":
            description += (" A separate experiment keeps those 32 draws and adds 12 proposals "
                            "for the last sentence. The same detector compares the expanded pool.")
        elif extra == "soft-control":
            description += " A control gives the frozen detector the same additional weight as the trained one."
        else:
            description += (" The 64-slot assisted prior receives a version of the human ending "
                            "with a 3% chance of deleting each eligible word piece.")
    meta = {"key": directory.name, "title": title, "desc": description}
    prompt_only = [k for k in keys if k not in {"reference", "assisted", "fused_5", "assisted64"}]
    assert prompt_only and all(k in LABELS for k in keys)
    best = [max(r["ratings"][k] for k in prompt_only) for r in items]
    meta["promptOnly"] = prompt_only
    meta["available"] = {
        "plausible": sum(v >= 2 for v in best), "natural": best.count(3),
        "options": sum(len({r["order"][k] for k in prompt_only}) for r in items)
    }
    choices = []
    for pair, value in data["contrasts"].items():
        a, b = pair.split("_vs_")
        assert a in keys and b in keys and len(items) == value["total"]
        assert sum(r["order"][a] != r["order"][b] for r in items) == value["changed"]
        assert sum(r["ratings"][a] > r["ratings"][b] for r in items) == value["better"]
        for threshold, tally in ((2, value), (3, natural[pair])):
            aa = [r["ratings"][a] >= threshold for r in items]
            bb = [r["ratings"][b] >= threshold for r in items]
            assert tally["only_first"] + tally["both"] == sum(aa)
            assert tally["only_second"] + tally["both"] == sum(bb)
            assert tally["both"] == sum(x and y for x, y in zip(aa, bb, strict=True))
        choices.append(dict(a=a, b=b, natural=natural[pair], **value))
    assert all(sum(r["ratings"][k] >= 2 for r in items) == data["summary"][k]["plausible"] for k in keys)
    assert all(sum(r["ratings"][k] == 3 for r in items) == data["summary"][k]["natural"] for k in keys)
    rng = random.Random(25125)
    rows = []
    earlier = set()
    order = list(range(1, len(items) + 1))
    if directory.name in {"archive-screen", "weight-control"}:
        archive = TODAY / "archive-screen"
        order = read(archive / "plan.json")["stories"]
        earlier = set(read(archive / "scope.json")["earlier_mechanism"])
        first = [r["ratings"] for r, s in zip(items, order, strict=True) if s not in earlier]
        assert len(first) == 56
        counts = {k: sum(v[k] >= 2 for v in first) for k in keys}
        if directory == archive:
            assert counts == read(archive / "sensitivity.json")["first_read"]["plausible"]
        else:
            assert counts == read(directory / "recheck.json")["first_read"]
        meta["sensitivity"] = dict(n=len(first), plausible=counts,
                                   natural={k: sum(v[k] == 3 for v in first) for k in keys})
    for i, (row, source) in enumerate(zip(items, order, strict=True), 1):
        assert i == row["number"] and set(row["order"]) == set(row["ratings"]) == set(keys)
        assert len(row["endings"]) == len(set(row["endings"]))
        rows.append(dict(**row, earlier=source in earlier, original=source, flip=rng.random() < .5))
    return dict(**meta, rows=rows, choices=choices, counts=data["summary"],
                edition=sha256((directory / "report.json").read_bytes()).hexdigest()[:16])


def build():
    panels = [panel(*row) for row in STUDIES if (row[0] / "report.json").exists()]
    if not panels:
        raise SystemExit("No completed readings")
    payload = json.dumps(dict(studies=panels, labels=LABELS), ensure_ascii=True,
                         allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (HERE / "reading_room.html").read_text()
    assert page.count("__DATA__") == 1
    dest = TODAY / "Read-the-endings.html"
    dest.write_text(page.replace("__DATA__", payload))
    print(dest.name, [(p["key"], len(p["rows"])) for p in panels], sha256(dest.read_bytes()).hexdigest())
    for p in panels:
        print(p["key"], "openings with an available prompt-only choice", p["available"])


if __name__ == "__main__":
    build()
