"""Post-hoc matched-weight control on the archived finished-text scores.

Use no model, labels or test references for selection. The two archived
mixtures differ only in the detector used. Invert the saved mixture with
the original frozen detector, then give that signal the same weight as in
the detector-only arm. Check the inversion against the saved trained arm.
"""
import argparse
import csv
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "colab"))
from tally import WORK as ARCHIVE, clean, digest, freeze, join_grades, mask, pairs, read, score
from archive_screen import data

WORK = ARCHIVE.parent / "weight-control"
METHODS = ["detected", "untrained", "joint"]
CONTRASTS = [["detected", "untrained"], ["untrained", "joint"]]
ORDER = 819201


def infer(row, pick):
    """All five stored score arrays are in the original draw order."""
    assert row["story"] == pick["story"] and row["prompt"] == pick["prompt"]
    s = pick["scores"]
    assert len(row["candidates"]) == 32 and all(len(v) == 32 for v in s.values())

    def recover(mixed):
        return [j + (combined - text - .45 * j) * (.90 / .60)
                for j, text, combined in zip(s["joint"], s["skywork"], s[mixed], strict=True)]

    adapted = recover("mix")
    err = max(abs(a-b) for a, b in zip(adapted, s["detected"], strict=True))
    assert err < 1.e-5
    assert max(range(32), key=adapted.__getitem__) == pick["indices"]["detected"]
    frozen = recover("base_mix")
    ranked = sorted(range(32), key=lambda j: -frozen[j])
    winner = ranked[0]
    wording = row["candidates"][winner]
    other = next((j for j in ranked if clean(row["candidates"][j]) != clean(wording)), None)
    gap = frozen[winner] - frozen[other] if other is not None else None
    # The archived .60 and .90 multiplications used float32. Never resolve a
    # near-tie based only on inversion in double precision.
    if gap is not None and gap < 2.e-5:
        raise ArithmeticError("Need direct frozen rescoring for story " + str(row["story"]))
    return dict(story=row["story"], prompt=row["prompt"], index=winner,
                recovered_error=err, margin=gap, joint=pick["joint"],
                detected=pick["detected"], untrained=wording)


def prepare():
    rows, changes = [], []
    for i, r in enumerate(data(), 1):
        item = infer(r, read(ARCHIVE / f"picks/{i:03}.json"))
        if clean(item["detected"]) != clean(item["untrained"]):
            changes.append(i - 1)
        rows.append(item)
    random.Random(ORDER + 1).shuffle(changes)
    comparison = [rows[i] for i in changes]
    packet, _ = mask(comparison, METHODS[:2], ORDER + 2)
    freeze(WORK / "combined.json", rows)
    freeze(WORK / "masked.json", mask(rows, METHODS, ORDER)[0])
    freeze(WORK / "disagreements.json", packet)
    freeze(WORK / "design.json", dict(source=digest(Path(__file__)), archive=digest(ARCHIVE / "plan.json"),
           order=ORDER, methods=METHODS, contrasts=CONTRASTS, changes=changes, n=len(rows),
           new=digest(WORK / "combined.json"), recheck=digest(WORK / "disagreements.json"),
           scope="Exploratory test on the same archive, added after the original results. "
                 "Use the original grade for any text that has already been read on this opening. "
                 "Grade both options on each disagreement without labels. Use the second grades "
                 "only for previously unseen texts and a separate measure of rereading agreement."))
    print(len(rows), "rows,", len(packet), "paired rereadings.")
    print("Maximum trained reconstruction error", max(r["recovered_error"] for r in rows),
          "minimum distinct frozen margin", min(r["margin"] for r in rows if r["margin"] is not None))


def analyze():
    prepare()
    plan = read(WORK / "design.json")
    prior = read(ARCHIVE / "report.json")["items"]
    rows = read(WORK / "combined.json")
    subset = [rows[i] for i in plan["changes"]]
    packet, keys = mask(subset, METHODS[:2], ORDER + 2)
    assert packet == read(WORK / "disagreements.json")
    with (WORK / "recheck.csv").open() as stream:
        checks = join_grades(packet, keys, csv.DictReader(stream))
    repeat = dict(zip(plan["changes"], checks, strict=True))
    full, _ = mask(rows, METHODS, ORDER)
    grades = []
    old_marks, new_marks = [], []
    added = 0
    for i, (visible, historic) in enumerate(zip(full, prior, strict=True)):
        assert visible["prompt"] == historic["prompt"] and visible["number"] == historic["number"]
        assigned = {historic["endings"][j]: historic["ratings"][k] for k, j in historic["order"].items()}
        if i in repeat:
            check = repeat[i]
            assert check["prompt"] == visible["prompt"]
            for k, j in check["order"].items():
                phrase, vote = check["endings"][j], check["ratings"][k]
                if phrase in assigned:
                    old_marks.append(assigned[phrase])
                    new_marks.append(vote)
                else:
                    assert k == "untrained"
                    assigned[phrase] = vote
                    added += 1
        grades.append("".join(str(assigned[t]) for t in visible["endings"]))
    body = "number,grades\n" + "".join(f"{i},{g}\n" for i, g in enumerate(grades, 1))
    if (WORK / "grades.csv").exists():
        assert (WORK / "grades.csv").read_text() == body
    else:
        with (WORK / "grades.csv").open("x") as stream:
            stream.write(body)
    items = score(WORK, rows, plan)
    for historic, scored in zip(prior, items, strict=True):
        assert all(historic["ratings"][k] == scored["ratings"][k] for k in ("joint", "detected"))
    same = list(zip(old_marks, new_marks, strict=True))
    first = set(read(ARCHIVE / "scope.json")["first_read"])
    unexposed = [i for i, r in enumerate(rows) if r["story"] in first]
    assert len(unexposed) == 56
    fresh = {k: [items[i]["ratings"][k] >= 2 for i in unexposed] for k in METHODS}
    stats = dict(new_texts=added, repeat=len(same), same_grade=sum(x==y for x,y in same),
                 same_plausibility=sum((x>=2)==(y>=2) for x,y in same),
                 first_read={k:sum(v) for k,v in fresh.items()},
                 first_contrast=pairs(fresh["detected"], fresh["untrained"]))
    freeze(WORK / "recheck.json", stats)
    print(stats)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use normal Python to retain the integrity checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["prepare", "analyze"])
    (prepare if parser.parse_args().task == "prepare" else analyze)()
