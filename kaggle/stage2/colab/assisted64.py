"""Independent positive control for the new 96 openings.

Only the Colab inference process reads the answer to create a draft. No draft,
decoder states or assisted predictions are passed to prompt-only generation.
The local reader joins immutable completed outputs by exact text.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import tally as tables
from tally import ROOT, STAGE, FOLDERS, digest, freeze, read

BASE = ROOT / FOLDERS["revision"]
PRIOR = ROOT / FOLDERS["soft-control"]
WORK = ROOT / FOLDERS["assisted64"]
REPO = "lifatsastain/structured-latent-text-refinement"
REV = "dec3742437bd72097e8d007315779a84bfc061fb"
ENCODER = "stage1_rocstories_768_64x64_best.pt"
WEIGHTS = {
    ENCODER: "25f15b6d96c191004a883c72bf97c8a0bd12f109634034b2f8bb0305a78b473b",
    "draft_prior_rocstories_768_drop03_best.pt": "30b9406aeaf96f56051dc9e394baa9c8d5c535c2be09c52ec743a4a8e3cb142d",
}
REPLAY = {
    "prompt": "05a1ef820a7202e8d7b095a92b0d4997cd9397913137641320169ada63a7007d",
    "reference": "35dc958910417abfcc64a3d19b65fd9247c9a40c1344533846dab1dd9211fe41",
    "d03_w64_input": "676a8cc5c8b7f84d1d311db201553786c85bacfd787c39602bf4f439648749af",
    "d03_w64_draft_context": "480c738728bb3df69fc685c3d7886c26f6d79acf20db0931b5d5e96fcbd35d44",
}


def plan():
    prior = read(PRIOR / "design.json")
    assert prior["n"] == 96 and prior["study"] == digest(BASE / "design.json")
    files = [Path(__file__).resolve(), STAGE / "diagnose_draft.py", STAGE / "runtime.py",
             STAGE / "draft_controls.py", ROOT / "benchmark_rocstories.py",
             ROOT / "src/parallel_decoder.py", ROOT / "src/stage2_riemannian.py"]
    return dict(n=96, slots=64, drop_percent=3, order=627511, repo=REPO, revision=REV,
                weights=WEIGHTS, replay=REPLAY, study=prior["study"], prior=digest(PRIOR / "design.json"),
                sources={str(p.relative_to(ROOT)): digest(p) for p in files},
                methods=prior["methods"] + ["assisted64"],
                contrasts=[[m, "assisted64"] for m in ("revision", "original", "detected", "branches", "emphasis")],
                scope="Supplementary comparison against the primary 64-slot draft-assisted prior on the same "
                      "96 short stories. Pair soft revision with the draft control for plausibility and natural "
                      "language. Methods, capacity and access to the answer differ. The original comparisons "
                      "are preserved. Added during generation and before any new reading.")


def fingerprints(rows):
    return {k: sha256(json.dumps([r[k] for r in rows]).encode()).hexdigest() for k in REPLAY}


def reserve():
    freeze(WORK / "design.json", plan())
    print("Assisted control", digest(WORK / "design.json"))


def checked_records():
    original = read(BASE / "design.json")
    assert digest(BASE / "comparison.json") == original["comparison"]
    assert digest(BASE / "openings.json") == original["prompts"]
    records = read(BASE / "comparison.json")
    assert len(records) == original["n"] == 96
    assert [row["prompt"] for row in records] == read(BASE / "openings.json")
    assert all(set(row) == {"prompt", "reference"} for row in records)
    return records


def checkpoints(download=False):
    if ROOT != Path("/content/df19/repo"):
        raise RuntimeError("Use the private Colab research runtime for model access")
    from huggingface_hub import hf_hub_download
    paths = {}
    for name, want in WEIGHTS.items():
        p = Path(hf_hub_download(REPO, name, revision=REV, local_files_only=not download, token=False))
        if digest(p) != want:
            raise ValueError("Incorrect public model file: " + name)
        paths[name] = p
    return paths


def infer():
    assert plan() == read(WORK / "design.json")
    models = checkpoints()
    import torch
    from held_out import checked_splits
    from runtime import tokenizer
    from diagnose_draft import compare
    from draft_controls import DRAFT_REPO, DRAFT_REV
    assert (REPO, REV) == (DRAFT_REPO, DRAFT_REV)
    torch.set_num_threads(2)
    tok = tokenizer()
    previous = [dict(prompt=p, reference=r) for p, r in checked_splits()["confirm"][:16]]
    compare(previous, 64, 3, models[ENCODER], tok, False)
    if fingerprints(previous) != REPLAY:
        raise RuntimeError("Previous assisted output differed, stopping before the new comparison")
    freeze(WORK / "replay.json", dict(n=len(previous), hashes=fingerprints(previous)))
    print("Exact batch replay", len(previous), flush=True)
    records = checked_records()
    compare(records, 64, 3, models[ENCODER], tok, False)
    freeze(WORK / "outputs.json", records)
    freeze(WORK / "receipt.json", dict(study=digest(WORK / "design.json"),
           records=digest(WORK / "outputs.json"), replay=digest(WORK / "replay.json"), weights=WEIGHTS))
    print("Assisted control ready", len(records))


def packet():
    config = plan()
    assert read(WORK / "design.json") == config
    assert read(WORK / "receipt.json") == dict(study=digest(WORK / "design.json"),
           records=digest(WORK / "outputs.json"), replay=digest(WORK / "replay.json"), weights=WEIGHTS)
    assert read(WORK / "replay.json") == dict(n=16, hashes=REPLAY)
    old = ROOT / "results/draftfree/2026-12-18/confirm/assisted/drafts.json"
    if old.exists():
        assert fingerprints(read(old)[:16]) == REPLAY
    _, rows, _, prior, _ = tables.control_packet()
    for row, ref, assisted in zip(rows, checked_records(), read(WORK / "outputs.json"), strict=True):
        assert all(assisted[k] == row[k] == ref[k] for k in ("prompt", "reference"))
        assert set(assisted) == set(REPLAY)
        row["assisted64"] = assisted["d03_w64_draft_context"]
    shared = tables.add_option(rows, config, prior[0], "assisted64")
    freeze(WORK / "masked.json", shared[0])
    freeze(WORK / "combined.json", rows)
    print("Shared reading", len(rows), sum(len(r["endings"]) for r in shared[0]))
    return rows, config, shared, prior[0]


def score():
    rows, config, shared, prior = packet()
    items = tables.score(WORK, rows, config, shared=shared)
    tables.preserve_sheet(PRIOR / "grades.csv", tables.project_votes(shared[0], prior, items))
    tables.control()
    for base, full in zip(read(PRIOR / "report.json")["items"], items, strict=True):
        assert all(full["ratings"][k] == v for k, v in base["ratings"].items())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use normal Python with assertions enabled")
    actions = dict(reserve=reserve, fetch=lambda: checkpoints(True), infer=infer, packet=packet, score=score)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
