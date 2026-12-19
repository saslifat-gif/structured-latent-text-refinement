"""A secondary experiment on the same 96 openings as the soft revision.

The read-only capture avoids a second pass over the prior. The primary study's
inputs, checks, checkpoint code and scoring are unchanged. The extension sees
only a snapshot of the original input distributions to Stage 1. Before it can
be graded, all 32 original candidates and both score vectors must match.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import torch
import study
from branches import PARENTS, FANOUT, STEPS, QUANTILES, OFFSET, States, check, expand
from readings import freeze, read, mask
from receipts import digest
from stories import prompt_ids

WORK = study.TODAY / "branches"
CACHE = Path("/content/df19/branch-inputs")
ORDER = 835972
METHODS = ("original", "detected", "revision", "branches", "reference")
CONTRASTS = (("branches", "detected"), ("branches", "original"),
             ("branches", "revision"), ("branches", "reference"))


def plan():
    return dict(study=digest(study.WORK / "design.json"), n=study.N, seed=study.SEED,
                sources={f: digest(HERE / f) for f in ("branches.py", "branch_study.py")},
                order=ORDER, parents=PARENTS, variants=FANOUT, quantiles=list(QUANTILES),
                seed_offset=OFFSET, rounds=STEPS, methods=list(METHODS), contrasts=list(map(list, CONTRASTS)),
                scope="Secondary, same 96 prompts. Add twelve endings to the shared detector pool. "
                      "Compare plausible rate against detector ranking on the original pool. "
                      "Assess natural wording separately. Read duplicates once across both studies.")


def reserve():
    assert study.N == len(study.prompts()) == 96
    freeze(WORK / "design.json", plan())
    print("Branch comparison", digest(WORK / "design.json"), flush=True)


def baseline(pipe, detector, prompt, seed, draws=32):
    """Copy only the first frozen Stage 1 input. The hook never writes to model inputs."""
    captures = []

    def observe(_module, _args, kwargs):
        vectors = kwargs.get("inputs_embeds")
        if vectors is not None and not captures and vectors.shape[:2] == (draws, 64):
            captures.append(vectors[:, 32:].detach().clone())

    handle = pipe.encoder.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        row = study.run(pipe, detector, prompt, seed, draws)
    finally:
        handle.remove()
    study.check(row, prompt, seed, draws)
    x = prompt_ids(pipe.tok, [prompt]).to(pipe.device).repeat_interleave(draws, 0)
    vectors, = captures
    saved = States(x, vectors, torch.tensor(row["lengths"], device=x.device))
    saved.check()
    return row, saved


def control(pipe, prompt, seed, row):
    from selection import run_batch
    old, = run_batch(pipe, None, [prompt], method="together", seed=seed, offset=0,
                     draws=len(row["original_pool"]), weight=14, selection="joint", modes=("joint",), audit=True)
    assert row["original_pool"] == old["candidates"]
    assert row["scores"]["original"] == old["objectives"]["joint"]


def restore(path, pipe, prompt, seed):
    data = torch.load(path, map_location=pipe.device, weights_only=True)
    assert data.pop("seed") == seed
    value = States(**data)
    value.check()
    x = prompt_ids(pipe.tok, [prompt]).to(pipe.device)
    assert value.x.eq(x).all() and len(value.x) == 32
    return value


def capture():
    if plan() != read(WORK / "design.json"):
        raise ValueError("The study plan changed")
    roster = study.prompts()
    pipe, detector = study.pipeline()
    CACHE.mkdir(parents=True, exist_ok=True)
    for i, prompt in enumerate(roster):
        seed = study.SEED + i * 100003
        path = study.WORK / f"cases/{i:03}.json"
        state = CACHE / f"{i:03}.pt"
        if not path.exists() or not state.exists():
            row, snapshot = baseline(pipe, detector, prompt, seed)
            if i == 0:
                control(pipe, prompt, seed, row)
            if path.exists():
                prior = read(path)
                assert all(row[k] == prior[k] for k in row if not k.endswith("seconds"))
            else:
                freeze(path, row)
            tmp = state.with_suffix(".writing")
            torch.save(dict(seed=seed, **asdict(snapshot)), tmp)
            tmp.replace(state)
            print("Saved", i + 1, "of", len(roster), round(row["seconds"], 2), flush=True)
        study.check(read(path), prompt, seed)
        assert restore(state, pipe, prompt, seed).lengths.tolist() == read(path)["lengths"]


def infer():
    assert plan() == read(WORK / "design.json")
    roster = study.prompts()
    pipe, detector = study.pipeline()
    for i, prompt in enumerate(roster):
        seed = study.SEED + i * 100003
        target = WORK / f"cases/{i:03}.json"
        if not target.exists():
            state = restore(CACHE / f"{i:03}.pt", pipe, prompt, seed)
            result = expand(pipe, detector, state, seed)
            check(result, read(study.WORK / f"cases/{i:03}.json"))
            freeze(target, result)
            print("Expanded", i + 1, "of", len(roster), round(result["seconds"], 2), flush=True)
        check(read(target), read(study.WORK / f"cases/{i:03}.json"))


def prepare():
    assert plan() == read(WORK / "design.json")
    rows = study.combined()
    for i, base in enumerate(rows):
        branch = read(WORK / f"cases/{i:03}.json")
        check(branch, read(study.WORK / f"cases/{i:03}.json"))
        assert all(base[k] == branch["outputs"][k] for k in ("original", "detected"))
        base["branches"] = branch["outputs"]["branches"]
    # Retain the original permutation. Insert an unseen ending at a seeded
    # random location so the original grades can be recovered exactly.
    from evaluate import clean
    import random
    rng = random.Random(ORDER)
    original = read(study.WORK / "masked.json")
    assert original == mask(rows, study.METHODS, study.ORDER)[0]
    for r, b in zip(original, rows, strict=True):
        text = clean(b["branches"])
        if text not in r["endings"]:
            r["endings"].insert(rng.randrange(len(r["endings"]) + 1), text)
    freeze(WORK / "combined.json", rows)
    freeze(WORK / "masked.json", original)
    print("Shared readings", len(rows), sum(len(r["endings"]) for r in original))


def evaluate():
    from study_eval import run as metrics
    data = WORK / "combined.json"
    metrics([(arm, data, arm) for arm in METHODS], WORK / "scores")


def smoke():
    from tempfile import TemporaryDirectory
    pipe, detector = study.pipeline()
    text = "Dawn saw a loose dog outside. She checked its collar for a phone number."
    seed = 4277
    row, snapshot = baseline(pipe, detector, text, seed, 4)
    control(pipe, text, seed, row)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "tiny.pt"
        torch.save(dict(seed=seed, **asdict(snapshot)), path)
        loaded = torch.load(path, map_location=pipe.device, weights_only=True)
        assert loaded.pop("seed") == seed
        result = expand(pipe, detector, States(**loaded), seed)
    check(result, row)
    print("Matched every original candidate and score. New options", len(result["new_pool"]),
          "seconds", round(result["seconds"], 2), flush=True)


if __name__ == "__main__":
    if not __debug__ or not Path("/content").is_dir():
        raise SystemExit("Run normally in Colab")
    torch.set_num_threads(2)
    tasks = {f.__name__: f for f in (reserve, capture, infer, prepare, evaluate, smoke)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=tasks)
    tasks[parser.parse_args().action]()
