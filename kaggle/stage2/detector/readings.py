"""Method-hidden, per-opening grades and paired comparisons for the new studies."""
from collections import Counter
import csv
import json
from pathlib import Path
import random


def read(path):
    return Path(path).read_text() if Path(path).suffix == ".txt" else json.loads(Path(path).read_text())


def freeze(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serial = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    if path.exists():
        if read(path) != json.loads(serial):
            raise ValueError(f"Saved result changed: {path.name}")
    else:
        with path.open("x") as f:
            f.write(serial)


def mask(rows, methods, seed):
    from evaluate import clean
    rng = random.Random(seed)
    packet, mapping = [], []
    for n, row in enumerate(rows, 1):
        texts = {arm: clean(row[arm]) for arm in methods}
        unique = list(dict.fromkeys(texts.values()))
        rng.shuffle(unique)
        packet.append(dict(number=n, prompt=row["prompt"], endings=unique))
        mapping.append({arm: unique.index(v) for arm, v in texts.items()})
    return packet, mapping


def grade(root, rows, methods, seed, contrasts):
    from blind_review import RUBRIC
    from diagnostics import pairs
    from evaluate import structure
    packet, mapping = mask(rows, methods, seed)
    assert packet == read(root / "masked.json")
    with (root / "grades.csv").open() as stream:
        votes = list(csv.DictReader(stream))
    items = []
    for i, (r, order, vote) in enumerate(zip(packet, mapping, votes, strict=True), 1):
        assert int(vote["number"]) == i == r["number"]
        grades = vote["grades"].strip()
        assert len(grades) == len(r["endings"]) and all(g in RUBRIC for g in grades)
        items.append(dict(**r, order=order, ratings={k: int(grades[v]) for k, v in order.items()}))
    stats, binary, diffs = {}, {}, {}
    for method in methods:
        marks = [r["ratings"][method] for r in items]
        binary[method] = [m >= 2 for m in marks]
        info = [structure(r["prompt"], r[method]) for r in rows]
        stats[method] = dict(n=len(rows), plausible=sum(binary[method]), natural=marks.count(3),
                             grades=dict(Counter(marks)), repeated_pairs=sum(t["repeated_bigram"] for t in info),
                             three_ends=sum(t["three_ends"] for t in info))
    for a, b in contrasts:
        delta = [r["ratings"][a] - r["ratings"][b] for r in items]
        diffs[a + "_vs_" + b] = dict(**pairs(binary[a], binary[b]),
            changed=sum(r["order"][a] != r["order"][b] for r in items),
            better=sum(x > 0 for x in delta), tied=delta.count(0), worse=sum(x < 0 for x in delta))
    result = dict(summary=stats, contrasts=diffs, items=items, rubric=RUBRIC,
                  evaluation="One AI reader. Labels hidden and identical endings graded once per opening.")
    freeze(root / "report.json", result)
    print(json.dumps({k: (v["plausible"], v["natural"]) for k, v in stats.items()}))
    print("Primary", next(iter(diffs.items())))
    return result
