"""Tabulate private readings offline from the downloaded, verified Colab records.

There is no model dependency, network operation or access to a weights file.
The paired bootstrap uses NumPy and the original seed. A source parity test
compares the text normalization and statistical routines with the frozen code.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import sys

import numpy as np

from collect import FOLDERS, ROOT
STAGE = ROOT / "kaggle/stage2"
sys.path[:0] = [str(STAGE / "detector"), str(STAGE)]
from readings import freeze, read
from receipts import digest

WORK = ROOT / FOLDERS["archive"]
RUBRIC={
    "0":"Broken wording or fragments make the core event hard to recover.",
    "1":"Readable parts, with a substantial grammar, identity, logic or progression failure.",
    "2":"Plausible, understandable continuation. Minor awkwardness or a generic ending is allowed.",
    "3":"Natural wording, consistent details and a clear progression through the ending."
}


def clean(text):
    # Standardise case and WordPiece apostrophes across all arms, including references.
    text = re.sub(r"\s+", " ", text.lower().replace("’", "'")).strip()
    return re.sub(r"(?<=\w)\s*'\s*(?=\w)", "'", text)


def grams(words, n):
    return list(zip(*(words[i:] for i in range(n))))


def structure(prompt, text):
    def tokenize(t):
        return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", clean(t))

    words = tokenize(text)
    bigrams = grams(words, 2)
    fives = grams(words, 5)
    prompt_grams = set(grams(tokenize(prompt), 5))
    punct = re.findall(r"[.!?]+(?=\s|$)", text)
    end = bool(re.search(r"[.!?]+$", text.strip()))
    return dict(words=len(words), empty=not words, terminal=end,
                three_ends=end and len(punct) == 3, adjacent=any(a == b for a,b in bigrams),
                repeated_bigram=len(set(bigrams)) < len(bigrams),
                prompt_5gram=bool(prompt_grams.intersection(fives)),
                copy_fraction=sum(g in prompt_grams for g in fives)/max(1, len(fives)))


def pairs(a,b):
    """Paired difference in binary ratings and two-sided exact McNemar test."""
    d=np.array(a,dtype=np.int16)-np.array(b,dtype=np.int16)
    plus=int((d>0).sum())
    minus=int((d<0).sum())
    n=plus+minus
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(plus,minus)+1))/2**n)
    sim=np.random.default_rng(2049).choice(d,size=(20000,len(d))).mean(1)
    return dict(total=len(a),only_first=plus,only_second=minus,both=int(np.logical_and(a,b).sum()),
                neither=int((np.logical_not(np.logical_or(a,b))).sum()),difference=float(d.mean()),
                paired_bootstrap_95=np.percentile(sim,[2.5,97.5]).tolist(),exact_two_sided=p)


def mask(rows, methods, seed):
    rng = random.Random(seed)
    packet, mapping = [], []
    for n, row in enumerate(rows, 1):
        texts = {arm: clean(row[arm]) for arm in methods}
        unique = list(dict.fromkeys(texts.values()))
        rng.shuffle(unique)
        packet.append(dict(number=n, prompt=row["prompt"], endings=unique))
        mapping.append({arm: unique.index(v) for arm, v in texts.items()})
    return packet, mapping


def join_grades(packet, mapping, votes):
    items = []
    for i, (row, order, vote) in enumerate(zip(packet, mapping, votes, strict=True), 1):
        grades = vote["grades"].strip()
        if (vote["number"] != str(i) or i != row["number"]
                or len(grades) != len(row["endings"]) or not all(g in RUBRIC for g in grades)
                or set(order.values()) != set(range(len(grades)))):
            raise ValueError(f"Check packet and grades for row {i}")
        items.append(dict(**row, order=order, ratings={k: int(grades[v]) for k, v in order.items()}))
    return items


def insert_branches(rows, plan, original):
    packet, _ = mask(rows, original["methods"], original["order"])
    return add_option(rows, plan, packet, "branches")


def add_option(rows, plan, packet, field):
    """Insert only genuinely new texts. Preserve the original order exactly."""
    rng = random.Random(plan["order"])
    packet = [dict(r, endings=list(r["endings"])) for r in packet]
    mapping = []
    for row, base in zip(packet, rows, strict=True):
        assert row["prompt"] == base["prompt"]
        new = clean(base[field])
        options = row["endings"]
        if new not in options:
            options.insert(rng.randrange(len(options) + 1), new)
        mapping.append({k: options.index(clean(base[k])) for k in plan["methods"]})
    return packet, mapping


def project_votes(shared, original, items):
    """Join on exact normalized text so an insertion cannot shift a grade."""
    result = []
    for full, prior, row in zip(shared, original, items, strict=True):
        assert full["prompt"] == prior["prompt"] == row["prompt"]
        assert full["number"] == prior["number"] == row["number"]
        assert [t for t in full["endings"] if t in prior["endings"]] == prior["endings"]
        grades = {full["endings"][i]: row["ratings"][k] for k, i in row["order"].items()}
        result.append("".join(str(grades[t]) for t in prior["endings"]))
    return result


def preserve_sheet(target, grades):
    text = "number,grades\n" + "".join(f"{i},{g}\n" for i, g in enumerate(grades, 1))
    if target.exists():
        assert target.read_text() == text
    else:
        with target.open("x") as stream:
            stream.write(text)


def score(directory, rows, plan, fresh=False, shared=None):
    methods = plan["arms" if fresh else "methods"]
    contrasts = plan["pairs" if fresh else "contrasts"]
    packet, mapping = mask(rows, methods, plan["order"]) if shared is None else shared
    if packet != read(directory / "masked.json"):
        raise ValueError("The anonymized packet differs from the downloaded selections")
    with (directory / "grades.csv").open() as stream:
        items = join_grades(packet, mapping, csv.DictReader(stream))
    stats, binary, diffs = {}, {}, {}
    for method in methods:
        marks = [r["ratings"][method] for r in items]
        binary[method] = [m >= 2 for m in marks]
        texts = [r["endings"][r["order"][method]] for r in items] if fresh else [r[method] for r in rows]
        info = [structure(r["prompt"], t) for r, t in zip(rows, texts, strict=True)]
        result = dict(n=len(rows), plausible=sum(binary[method]), natural=marks.count(3),
                      three_ends=sum(t["three_ends"] for t in info))
        repeated = sum(t["repeated_bigram"] for t in info)
        if fresh:
            words = [re.findall(r"[a-z0-9]+(?:'[a-z]+)?", t) for t in texts]
            bigrams = [g for w in words for g in grams(w, 2)]
            result.update(ratings=dict(Counter(marks)), happy=sum("happy" in w for w in words),
                          distinct2=len(set(bigrams)) / max(1, len(bigrams)),
                          mean_words=sum(map(len, words)) / len(rows), repeated_bigram=repeated)
        else:
            result.update(grades=dict(Counter(marks)), repeated_pairs=repeated)
        stats[method] = result
    for a, b in contrasts:
        delta = [r["ratings"][a] - r["ratings"][b] for r in items]
        diffs[a + "_vs_" + b] = dict(**pairs(binary[a], binary[b]),
            changed=sum(r["order"][a] != r["order"][b] for r in items),
            better=sum(x > 0 for x in delta), tied=delta.count(0), worse=sum(x < 0 for x in delta))
    result = dict(summary=stats, contrasts=diffs, items=items, rubric=RUBRIC)
    if fresh:
        result["study"] = digest(directory / "design.json")
    else:
        result["evaluation"] = "One AI reader. Labels hidden and identical endings graded once per opening."
    freeze(directory / "report.json", result)
    natural = {a + "_vs_" + b: pairs(*[[r["ratings"][k] == 3 for r in items] for k in (a, b)])
               for a, b in contrasts}
    freeze(directory / "natural.json", natural)
    print(json.dumps({k: (v["plausible"], v["natural"]) for k, v in stats.items()}))
    print("Primary", next(iter(diffs.items())))
    return items


def sensitivity():
    scope = read(WORK / "scope.json")
    plan = read(WORK / "plan.json")
    assert sha256((WORK / "plan.json").read_bytes()).hexdigest() == scope["plan_sha256"]
    assert digest(STAGE / "detector/overlap.py") == scope["source_sha256"]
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


def archive():
    from archive_screen import combined
    plan = read(WORK / "plan.json")
    assert read(WORK / "checkpoint.json")["adapter"] == read(WORK.parent / "detector/receipt.json")["files_sha256"]["detector.pt"]
    assert digest(ROOT / "results/draftfree/2026-12-18/ai-mechanism/report.json") == read(WORK / "scope.json")["old_sha256"]
    rows = combined()
    assert [r["story"] for r in rows] == plan["stories"] and len(rows) == 83
    freeze(WORK / "combined.json", rows)
    score(WORK, rows, plan)
    sensitivity()


def fresh():
    from fresh_view import rows
    directory = ROOT / FOLDERS["fresh"]
    plan = read(directory / "design.json")
    assert digest(directory.parent / "protocol.json") == plan["protocol_sha256"]
    selected = rows()
    assert selected == read(directory / "combined.json")
    score(directory, selected, plan, fresh=True)


def revision():
    directory = ROOT / FOLDERS["revision"]
    plan = read(directory / "design.json")
    assert all(digest(ROOT / p) == want for p, want in plan["sources"].items())
    assert digest(directory / "comparison.json") == plan["comparison"]
    assert digest(directory / "openings.json") == plan["prompts"]
    assert plan["adapter"] == read(directory.parent / "detector/receipt.json")["files_sha256"]["detector.pt"]
    rows = read(directory / "combined.json")
    assert len(rows) == plan["n"] == 96 and plan["draws"] == 32
    for i, (prompt, row, ref) in enumerate(zip(read(directory / "openings.json"), rows,
                                            read(directory / "comparison.json"), strict=True)):
        case = read(directory / f"cases/{i:03}.json")
        assert prompt == case["prompt"] == row["prompt"] == ref["prompt"]
        assert case["seed"] == plan["seed"] + i * 100003
        assert row == dict(**ref, **case["outputs"])
        for key, values in case["scores"].items():
            j = max(range(32), key=values.__getitem__)
            assert j == case["indices"][key]
            pool = "proposal_pool" if key == "revision" and case["accepted"][j] else "original_pool"
            assert row[key] == case[pool][j]
    score(directory, rows, plan)
    cases = [read(directory / f"cases/{i:03}.json") for i in range(len(rows))]
    summary = dict(pool=len(rows) * 32, reconsidered=sum(bool(v) for r in cases for v in r["revisited"]),
                   accepted=sum(sum(r["accepted"]) for r in cases),
                   accepted_text_change=sum(r["accepted"][j] and a != b for r in cases
                     for j, (a, b) in enumerate(zip(r["original_pool"], r["proposal_pool"], strict=True))),
                   revised_winner=sum(r["accepted"][r["indices"]["revision"]] for r in cases),
                   changed_vs_detected=sum(r["detected"] != r["revision"] for r in rows),
                   seconds=sum(r["seconds"] for r in cases),
                   selection_seconds=sum(r["selection_seconds"] for r in cases))
    freeze(directory / "changes.json", summary)
    print(summary)


def branches():
    directory = ROOT / FOLDERS["branches"]
    prior = ROOT / FOLDERS["revision"]
    plan = read(directory / "design.json")
    assert plan["study"] == digest(prior / "design.json")
    assert all(digest(STAGE / "detector" / f) == want for f, want in plan["sources"].items())
    rows = read(directory / "combined.json")
    source = read(prior / "combined.json")
    original = read(prior / "design.json")
    assert len(rows) == len(source) == plan["n"] == 96
    added, winners, worker_seconds = 0, 0, 0.
    for i, (base, extended) in enumerate(zip(source, rows, strict=True)):
        branch = read(directory / f"cases/{i:03}.json")
        existing = read(prior / f"cases/{i:03}.json")
        assert branch["seed"] == existing["seed"] == plan["seed"] + 100003 * i
        assert branch["old_pool"] == existing["original_pool"]
        assert all(branch[key] == existing["scores"][method]
                   for key, method in [("primary", "original"), ("ranked", "detected")])
        assert len(branch["new_pool"]) == len(branch["new_ranked"]) == plan["parents"] * plan["variants"]
        scores = branch["ranked"] + branch["new_ranked"]
        j = max(range(len(scores)), key=scores.__getitem__)
        assert branch["indices"]["branches"] == j
        winner = (branch["old_pool"] + branch["new_pool"])[j]
        assert extended == dict(**base, branches=winner)
        winners += int(j >= len(branch["old_pool"]))
        added += len(set(branch["new_pool"]) - set(branch["old_pool"]))
        worker_seconds += branch["seconds"]
    shared = insert_branches(rows, plan, original)
    items = score(directory, rows, plan, shared=shared)
    packets = read(prior / "masked.json")
    assert packets == mask(source, original["methods"], original["order"])[0]
    grades = project_votes(shared[0], packets, items)
    preserve_sheet(prior / "grades.csv", grades)
    revision()
    for before, after in zip(read(prior / "report.json")["items"], items, strict=True):
        assert all(after["ratings"][k] == v for k, v in before["ratings"].items())
    summary = dict(proposals=len(rows)*plan["parents"]*plan["variants"], novel=added,
                   new_draw_selected=winners, seconds=worker_seconds)
    freeze(directory / "changes.json", summary)
    print(summary)


def control_packet():
    directory = ROOT / FOLDERS["soft-control"]
    extended = ROOT / FOLDERS["branches"]
    original = ROOT / FOLDERS["revision"]
    plan = read(directory / "design.json")
    assert plan["source"] == digest(STAGE / "detector/soft_control.py")
    assert plan["study"] == digest(original / "design.json")
    assert plan["branches"] == digest(extended / "design.json")
    rows = read(extended / "combined.json")
    assert len(rows) == plan["n"] == 96 and plan["weight"] == .90
    for i, row in enumerate(rows):
        case = read(directory / f"cases/{i:03}.json")
        base = read(original / f"cases/{i:03}.json")
        assert row["prompt"] == base["prompt"] and case["seed"] == base["seed"] == plan["seed"] + 100003 * i
        assert case["words"] == base["original_pool"] and case["primary"] == base["scores"]["original"]
        assert case["original"] == base["indices"]["original"]
        calc = np.asarray(case["primary"], dtype=np.float32) - np.float32(plan["weight"]) * np.asarray(case["penalty"], dtype=np.float32)
        assert len(calc) == 32 and np.isfinite(calc).all() and calc.tolist() == case["scores"]
        assert int(calc.argmax()) == case["emphasis"]
        row["emphasis"] = case["words"][case["emphasis"]]
    prior = read(extended / "masked.json")
    shared = add_option(rows, plan, prior, "emphasis")
    freeze(directory / "masked.json", shared[0])
    freeze(directory / "combined.json", rows)
    print("Readings", len(rows), sum(len(r["endings"]) for r in shared[0]))
    return directory, rows, plan, shared, prior


def control():
    directory, rows, plan, shared, prior = control_packet()
    entries = score(directory, rows, plan, shared=shared)
    grades = project_votes(shared[0], prior, entries)
    parent = ROOT / FOLDERS["branches"]
    preserve_sheet(parent / "grades.csv", grades)
    branches()
    for before, after in zip(read(parent / "report.json")["items"], entries, strict=True):
        assert all(after["ratings"][k] == v for k, v in before["ratings"].items())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use normal Python with assertions enabled")
    tasks = {f.__name__: f for f in (archive, fresh, revision, branches, control_packet, control)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=tasks)
    tasks[parser.parse_args().study]()
