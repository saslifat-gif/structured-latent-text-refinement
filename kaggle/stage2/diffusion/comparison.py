"""One matched test of a fixed shared vocabulary generator on 96 openings.

Run reserve before seeing the held-out generated candidates. Colab inference
requires the previous 32-draw cases for a length check. Only the opening and
seed reach either sampler. Ranking is a separate process. Only the offline
packet and score phases use the answer controls or any grades.
"""
import argparse
from pathlib import Path
import math
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "colab")]
import assisted64
import tally as tables
from tally import ROOT, FOLDERS, STAGE, digest, read, freeze
from block_model import MODEL, REV, FILES

BASE = ROOT / FOLDERS["revision"]
PRIOR = ROOT / FOLDERS["assisted64"]
WORK = ROOT / FOLDERS["mixed"]
DRAWS = 8
ORDER = 742391
ADDED = ["first8", "limited", "combined8", "combined_detector", "first8_text", "combined_text"]
CONTRASTS = [
    ["combined8", "first8"], ["combined8", "limited"], ["limited", "first8"],
    ["combined8", "original"], ["combined8", "assisted64"],
    ["combined_detector", "combined8"], ["combined_text", "first8_text"],
    ["combined_text", "combined8"], ["combined_text", "assisted64"],
]


def plan(settings):
    assert set(settings) == {"block_weight", "steps", "start_temp", "end_temp", "repeats", "bias",
                             "copy_guard", "prefill"}
    assert settings["block_weight"] > 0 and type(settings["prefill"]) is bool
    prior = read(PRIOR / "design.json")
    study = read(BASE / "design.json")
    assert prior == assisted64.plan() and prior["study"] == digest(BASE / "design.json")
    assert prior["n"] == study["n"] == 96
    files = [HERE / n for n in ("shared_prior.py", "block_model.py", "comparison.py", "pilot.py")]
    files += [STAGE / "verifier.py", STAGE / "offline_text.py"]
    return dict(n=96, seed=study["seed"], order=ORDER, draws=DRAWS, settings=settings,
                methods=prior["methods"] + ADDED, contrasts=CONTRASTS, study=prior["study"],
                prior=digest(PRIOR / "design.json"), model=MODEL, revision=REV, public=FILES,
                sources={str(p.relative_to(ROOT)): digest(p) for p in files},
                scope="Supplementary test after three development openings and before grading. "
                      "First compare plausible rates of the mixed model and the original on eight draws, "
                      "with the original joint score for both. Zero-weight and completed-text comparisons "
                      "are secondary. Equal draw count does not imply equal CPU time. One shared reading.")


def reserve(args):
    if any((WORK / "cases").glob("*.json")) and not (WORK / "design.json").is_file():
        raise RuntimeError("Do not start a new study using existing outputs")
    settings = dict(block_weight=args.weight, steps=14, start_temp=.77, end_temp=.58,
                    repeats=.65, bias=args.bias, copy_guard=args.guard, prefill=args.prefill)
    freeze(WORK / "design.json", plan(settings))
    print("Matched eight-draw plan", digest(WORK / "design.json"))


def roster():
    p = read(WORK / "design.json")
    assert p == plan(p["settings"])
    design = read(BASE / "design.json")
    assert digest(BASE / "openings.json") == design["prompts"]
    assert all(digest(ROOT / name) == sha for name, sha in design["sources"].items())
    prompts = read(BASE / "openings.json")
    assert len(set(prompts)) == len(prompts) == p["n"] == 96
    from pilot import EXAMPLES
    assert not set(prompts).intersection(EXAMPLES)
    return prompts, p


def top(values, n=DRAWS):
    if len(values) != n or not all(math.isfinite(s) for s in values):
        raise ValueError("Expected a finite score per candidate")
    return max(range(n), key=values.__getitem__)


def check_case(row, original, prompt, seed):
    assert original["prompt"] == prompt and original["seed"] == seed
    assert len(original["original_pool"]) == len(original["lengths"]) == 32
    for name in ("combined", "limited"):
        record = row[name]
        assert record["prompt"] == prompt and record["seed"] == seed
        assert record["lengths"] == original["lengths"][:DRAWS]
        assert len(record["pool"]) == len(record["mass"]) == len(record["confidence"]) == DRAWS
        assert all(0 < s <= 1.000001 for s in record["mass"])
        assert set(record["scores"]) == set(record["indices"]) == {"joint", "detected"}
        assert all(top(s) == record["indices"][k] for k, s in record["scores"].items())
        assert record["seconds"] > 0


def load_case(i, opening, plan):
    source = read(BASE / f"cases/{i:03}.json")
    row = read(WORK / f"cases/{i:03}.json")
    check_case(row, source, opening, plan["seed"] + 100003*i)
    return source, row


def colab_only():
    if ROOT != Path("/content/df19/repo"):
        raise RuntimeError("Run all model work on the private Colab CPU")


def generate():
    colab_only()
    openings, settings = roster()
    from dataclasses import replace
    from shared_prior import Mix, run
    from block_model import Block
    from study import pipeline
    import torch
    torch.set_num_threads(2)
    mix = Mix(**settings["settings"])
    mix.check()
    limited = replace(mix, block_weight=0.)
    pipe, detector = pipeline()
    block = Block(pipe.tok.get_vocab())
    for i, prompt in enumerate(openings):
        path = WORK / f"cases/{i:03}.json"
        if not path.is_file():
            seed = settings["seed"] + 100003*i
            result = dict(combined=run(pipe, detector, block, prompt, seed, DRAWS, mix),
                          limited=run(pipe, detector, block, prompt, seed, DRAWS, limited))
            original = read(BASE / f"cases/{i:03}.json")
            check_case(result, original, prompt, seed)
            freeze(path, result)
            print("Mixed", i+1, "/", len(openings), "seconds",
                  [round(r["seconds"], 2) for r in result.values()], flush=True)
        load_case(i, prompt, settings)


def check_ranked(scored, prompt, original, row):
    assert scored["prompt"] == prompt
    previous = {}
    for arm, pool in (("first8", original["original_pool"][:DRAWS]), ("combined", row["combined"]["pool"])):
        ranked = scored[arm]
        assert ranked["pool"] == pool and ranked["index"] == top(ranked["scores"])
        for text, value in zip(pool, ranked["scores"], strict=True):
            assert previous.setdefault(text, value) == value
    assert scored["seconds"] > 0


def rank():
    colab_only()
    openings, settings = roster()
    from offline_text import load_cpu
    from verifier import classify
    import torch
    torch.set_num_threads(2)
    tok, model = load_cpu()
    for i, prompt in enumerate(openings):
        path = WORK / f"ranked/{i:03}.json"
        old, row = load_case(i, prompt, settings)
        if not path.is_file():
            t0 = time.monotonic()
            pools = dict(first8=old["original_pool"][:DRAWS], combined=row["combined"]["pool"])
            unique = list(dict.fromkeys(sum(pools.values(), [])))
            scores = classify(tok, model, [dict(prompt=prompt, words=unique)], batch=8)
            mapping = dict(zip(unique, scores, strict=True))
            scored = dict(prompt=prompt, seconds=time.monotonic() - t0)
            for arm, pool in pools.items():
                values = [mapping[t] for t in pool]
                scored[arm] = dict(pool=pool, scores=values, index=top(values))
            check_ranked(scored, prompt, old, row)
            freeze(path, scored)
            print("Ranked", i+1, "/", len(openings), round(scored["seconds"], 2), flush=True)
        check_ranked(read(path), prompt, old, row)


def selections(original, row, scores):
    first = original["original_pool"][:DRAWS]
    limited, combined = row["limited"], row["combined"]
    return dict(first8=first[top(original["scores"]["original"][:DRAWS])],
                limited=limited["pool"][limited["indices"]["joint"]],
                combined8=combined["pool"][combined["indices"]["joint"]],
                combined_detector=combined["pool"][combined["indices"]["detected"]],
                first8_text=first[scores["first8"]["index"]],
                combined_text=combined["pool"][scores["combined"]["index"]])


def extend(rows, packet, config):
    methods = config["methods"][:-len(ADDED)]
    for j, arm in enumerate(ADDED):
        methods = methods + [arm]
        packet, order = tables.add_option(rows, dict(methods=methods, order=config["order"]+j), packet, arm)
    assert methods == config["methods"]
    return packet, order


def packet():
    openings, config = roster()
    rows, _, base, _ = assisted64.packet()
    stats = dict(combined=0., limited=0., rank=0., n=len(rows), draws=DRAWS)
    mass = []
    for i, (prompt, choice) in enumerate(zip(openings, rows, strict=True)):
        old, row = load_case(i, prompt, config)
        assert choice["prompt"] == prompt and choice["original"] == old["outputs"]["original"]
        scores = read(WORK / f"ranked/{i:03}.json")
        check_ranked(scores, prompt, old, row)
        choice.update(selections(old, row, scores))
        for k in ("combined", "limited"):
            stats[k] += row[k]["seconds"]
        stats["rank"] += scores["seconds"]
        mass.extend(row["combined"]["mass"])
    stats["mean_top_mass"] = sum(mass)/len(mass)
    shared = extend(rows, base[0], config)
    freeze(WORK / "masked.json", shared[0])
    freeze(WORK / "combined.json", rows)
    freeze(WORK / "cost.json", stats)
    print("All choices", len(rows), sum(len(r["endings"]) for r in shared[0]))
    return rows, config, shared, base[0]


def score():
    rows, config, shared, prior = packet()
    items = tables.score(WORK, rows, config, shared=shared)
    tables.preserve_sheet(PRIOR / "grades.csv", tables.project_votes(shared[0], prior, items))
    assisted64.score()
    for base, full in zip(read(PRIOR / "report.json")["items"], items, strict=True):
        assert all(full["ratings"][k] == v for k, v in base["ratings"].items())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    actions = dict(reserve=reserve, generate=generate, rank=rank, packet=packet, score=score)
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="phase", required=True)
    spec = modes.add_parser("reserve")
    spec.add_argument("--weight", required=True, type=float)
    spec.add_argument("--bias", required=True, type=float)
    spec.add_argument("--guard", required=True, type=float)
    spec.add_argument("--prefill", action="store_true")
    for key in actions.keys() - {"reserve"}:
        modes.add_parser(key)
    opt = cli.parse_args()
    if opt.phase == "reserve":
        reserve(opt)
    else:
        actions[opt.phase]()
