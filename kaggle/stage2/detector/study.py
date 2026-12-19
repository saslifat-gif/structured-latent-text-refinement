"""Frozen evaluation of the pre-decode revision with new short ROCStories openings."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
REPO = STAGE.parents[1]
sys.path.insert(0, str(STAGE))

from runtime import OUT, STAGE1, tokenizer
from receipts import digest
from readings import freeze, read, grade, mask
from revision import DRAWS, run, check
from token_detector import restore
import torch

TODAY = REPO / "results/draftfree/2026-12-19"
ADAPTER = TODAY / "detector/output/detector.pt"
WORK = TODAY / "revision"
N = 96
SEED = 946365
ORDER = 305718
METHODS = ("original", "detected", "revision", "reference")
CONTRASTS = (("revision", "original"), ("detected", "original"), ("revision", "detected"),
             ("revision", "reference"))


def fingerprints():
    return {str(p.relative_to(REPO)): digest(p) for p in [
        HERE / "study.py", HERE / "revision.py", HERE / "readings.py", HERE / "token_detector.py",
        STAGE / "demo.py", STAGE / "sample.py", STAGE / "continuous.py", STAGE / "fusion.py",
        STAGE / "quality.py", STAGE / "events.py", STAGE / "parallel.py", STAGE / "runtime.py",
        REPO / "src/parallel_decoder.py", REPO / "src/stage2_riemannian.py", REPO / "src/stage2_config.py"
    ]}


def reserve():
    from held_out import corpus
    from stories import human_rows, prompt_ids, split
    tok = tokenizer()
    data = corpus()
    previous = read(OUT / "fresh/design.json")
    start = max(previous["indices"]) + 1
    test = list(human_rows(data["test"], set()))
    held, train = split(data)
    assert start == 974 and test[:768] == sum(held.values(), [])
    assert [test[i][0] for i in previous["indices"]] == read(OUT / "fresh/openings.json")
    blocked = set()
    prompts = [p for p, _ in train + test[:start]]
    for i in range(0, len(prompts), 2048):
        blocked.update(map(tuple, prompt_ids(tok, prompts[i:i+2048]).tolist()))
    chosen = []
    for i, (prompt, ending) in enumerate(test[start:], start):
        a, b = tok([prompt, ending], add_special_tokens=False).input_ids
        key = tuple(prompt_ids(tok, [prompt])[0].tolist())
        if len(a) > 30 or len(b) > 31 or key in blocked:
            continue
        chosen.append((i, prompt, ending))
        blocked.add(key)
        if len(chosen) == N:
            break
    assert len(chosen) == N
    # Only the prompt file is opened by inference. The second file is a reading control.
    freeze(WORK / "openings.json", [p for _, p, _ in chosen])
    freeze(WORK / "comparison.json", [dict(prompt=p, reference=r) for _, p, r in chosen])
    design = dict(indices=[i for i, _, _ in chosen], seed=SEED, order=ORDER, draws=DRAWS, n=N,
                  methods=METHODS, contrasts=CONTRASTS, sources=fingerprints(),
                  prompts=digest(WORK / "openings.json"), comparison=digest(WORK / "comparison.json"),
                  previous=digest(OUT / "fresh/design.json"), protocol=digest(OUT / "protocol.json"),
                  adapter=digest(ADAPTER), stage1=previous["stage1_sha256"],
                  primary="Revision minus original plausible rate on paired stories. "
                          "Secondary checks isolate moving the selector and changing the soft states. "
                          "The human reference is for reading calibration only.")
    freeze(WORK / "design.json", design)
    print(len(chosen), chosen[0][0], chosen[-1][0], digest(WORK / "design.json"))


def prompts():
    design = read(WORK / "design.json")
    assert design["sources"] == fingerprints()
    assert design["protocol"] == digest(OUT / "protocol.json")
    assert design["previous"] == digest(OUT / "fresh/design.json")
    assert design["prompts"] == digest(WORK / "openings.json")
    assert design["adapter"] == digest(ADAPTER)
    assert (design["seed"], design["order"], design["n"], design["draws"]) == (SEED, ORDER, N, DRAWS)
    items = read(WORK / "openings.json")
    assert len(set(items)) == len(items) == N
    return items


def pipeline():
    from demo import pipeline as original
    from quality import electra_model
    saved = read(OUT / "protocol.json")
    for path, want in [(STAGE1, read(OUT / "fresh/design.json")["stage1_sha256"]),
                       (OUT / "embedding/output/continuous.pt", saved["generator_sha256"]),
                       (OUT / "events/output/events.pt", saved["events_sha256"]),
                       (OUT / "judge/output/judge.pt", saved["judge_sha256"])]:
        if digest(path) != want:
            raise ValueError(f"Incorrect checkpoint: {path.name}")
    pipe = original(DRAWS, "joint", method="together")
    detector = restore(electra_model(offline=True), ADAPTER)
    return pipe, detector


def infer():
    from selection import run_batch
    roster = prompts()
    pipe, detector = pipeline()
    for i, prompt in enumerate(roster):
        path = WORK / f"cases/{i:03}.json"
        seed = SEED + i * 100003
        if not path.is_file():
            row = run(pipe, detector, prompt, seed)
            check(row, prompt, seed)
            if i == 0:
                # Verify identical original pools against the unchanged reader.
                old, = run_batch(pipe, None, [prompt], method="together", seed=seed, offset=0,
                                 draws=DRAWS, weight=14, selection="joint", modes=("joint",), audit=True)
                assert row["original_pool"] == old["candidates"]
                assert row["scores"]["original"] == old["objectives"]["joint"]
            freeze(path, row)
            print("Test", i + 1, "of", N, round(row["seconds"], 2), flush=True)
        check(read(path), prompt, seed)


def combined():
    assert digest(WORK / "comparison.json") == read(WORK / "design.json")["comparison"]
    rows = []
    for i, (prompt, reference) in enumerate(zip(prompts(), read(WORK / "comparison.json"), strict=True)):
        row = read(WORK / f"cases/{i:03}.json")
        check(row, prompt, SEED + i * 100003)
        assert prompt == reference["prompt"]
        rows.append(dict(**reference, **row["outputs"]))
    return rows


def prepare():
    entries = combined()
    packet, _ = mask(entries, METHODS, ORDER)
    freeze(WORK / "masked.json", packet)
    print("Label-hidden readings", len(packet), sum(len(r["endings"]) for r in packet))


def score():
    rows = combined()
    grade(WORK, rows, METHODS, ORDER, CONTRASTS)
    freeze(WORK / "combined.json", rows)
    cases = [read(WORK / f"cases/{i:03}.json") for i in range(N)]
    summary = dict(pool=N * DRAWS, reconsidered=sum(bool(v) for r in cases for v in r["revisited"]),
                   accepted=sum(sum(r["accepted"]) for r in cases),
                   accepted_text_change=sum(r["accepted"][j] and a != b for r in cases
                     for j, (a, b) in enumerate(zip(r["original_pool"], r["proposal_pool"], strict=True))),
                   revised_winner=sum(r["accepted"][r["indices"]["revision"]] for r in cases),
                   changed_vs_detected=sum(r["detected"] != r["revision"] for r in rows),
                   seconds=sum(r["seconds"] for r in cases),
                   selection_seconds=sum(r["selection_seconds"] for r in cases))
    freeze(WORK / "changes.json", summary)
    print(summary)


def evaluate():
    from study_eval import run as metrics
    path = WORK / "combined.json"
    freeze(path, combined())
    metrics([(arm, path, arm) for arm in METHODS], WORK / "scores")


if __name__ == "__main__":
    if not Path("/content").is_dir():
        raise SystemExit("Use the Colab runtime for this evaluation")
    torch.set_num_threads(2)
    actions = {fn.__name__: fn for fn in (reserve, infer, prepare, score, evaluate)}
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=actions)
    actions[ap.parse_args().action]()
