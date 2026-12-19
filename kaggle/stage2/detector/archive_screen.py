"""Apply a text-only selector to the 83 remaining short cases from the 512-story archive.

The packet builder only copies a subset of archived text and scores. On Colab
the selector reads candidate texts, openings and old model scores. It never
receives the separate assisted control, reference, other openings or grades.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
ROOT = STAGE.parents[1]
PREVIOUS = ROOT / "results/draftfree/2026-12-18"
LOCAL = ROOT / "results/draftfree/2026-12-19"
WORK = LOCAL / "archive-screen"
ADAPTER = LOCAL / "detector/output/detector.pt"
sys.path.insert(0, str(STAGE))
sys.path.insert(0, str(ROOT / "src"))
from readings import freeze, grade, mask, read

ORDER = 75417
METHODS = ("joint", "skywork", "detected", "base_mix", "mix", "assisted")
CONTRASTS = (("mix", "skywork"), ("mix", "base_mix"), ("detected", "joint"),
             ("mix", "assisted"), ("joint", "assisted"), ("skywork", "assisted"))


def fingerprint():
    return {name: sha256((HERE / name).read_bytes()).hexdigest()
            for name in ("archive_screen.py", "readings.py", "token_detector.py")}


def pack():
    meta = read(PREVIOUS / "matched/design.json")
    prior = ("ai-review/ai-review.json", "ai-screens/extra/ratings.json",
             "ai-pool/report.json", "matched/report.json")
    blocked = {item["story"] - 1 for file in prior for item in read(PREVIOUS / file)["items"]}
    assert len(blocked) == 236
    eligible = sorted(set(meta["eligible"]) - blocked)
    assert len(eligible) == 83 and not blocked.intersection(eligible)
    random.Random(41477).shuffle(eligible)
    original = PREVIOUS / "confirmation/output"
    gen = read(original / "confirm-final.json")
    text = read(original / "confirm-extra-final.json")
    control = read(PREVIOUS / "matched/assisted.json")
    assert len(gen) == len(text) == len(control) == 512
    rows, assisted = [], []
    for index in eligible:
        item, scores, extra = gen[index], text[index], control[index]
        assert item["prompt"] == scores["prompt"] == extra["prompt"]
        joint = item["objectives"]["joint"]
        candidates = item["candidates"]
        assert len(candidates) == len(joint) == len(scores["scores"]) == 32
        assert sorted(scores["pool"]) == list(range(32))
        reward = [0.] * 32
        for k, v in zip(scores["pool"], scores["scores"], strict=True):
            reward[k] = v
        assert item["selected"] == candidates[max(range(32), key=joint.__getitem__)]
        assert scores["verified"] == candidates[max(range(32), key=reward.__getitem__)]
        rows.append(dict(story=index + 1, prompt=item["prompt"], candidates=candidates,
                         joint=joint, reward=reward, old_reward_winner=scores["index"]))
        assisted.append(dict(story=index + 1, prompt=extra["prompt"], assisted=extra["fused_5"]))
    freeze(WORK / "inputs.json", rows)
    freeze(WORK / "controls.json", assisted)
    freeze(WORK / "plan.json", dict(stories=[i + 1 for i in eligible], methods=METHODS,
           contrasts=CONTRASTS, order=ORDER, source=fingerprint(),
           inputs=sha256((WORK / "inputs.json").read_bytes()).hexdigest(),
           controls=sha256((WORK / "controls.json").read_bytes()).hexdigest(),
           scope="All 83 previously ungraded short cases in the old confirmation archive. "
                 "Primary outcome is the plausible rate for mix minus Skywork. "
                 "This completed-text ranking experiment is exploratory."))
    print("Packed", len(rows), "openings. Plan", sha256((WORK / "plan.json").read_bytes()).hexdigest())


def data():
    plan = read(WORK / "plan.json")
    assert plan["source"] == fingerprint()
    assert plan["inputs"] == sha256((WORK / "inputs.json").read_bytes()).hexdigest()
    rows = read(WORK / "inputs.json")
    assert [r["story"] for r in rows] == plan["stories"] and len(rows) == 83
    return rows


def standardize(values):
    return (values - values.mean()) / values.std(correction=0).clamp_min(1.e-5)


def select(item, tok, frozen, detector):
    import torch
    from token_detector import token_logits, penalty
    x = tok([item["prompt"]] * 32, return_tensors="pt", truncation=True, max_length=32).input_ids
    y = tok(item["candidates"], add_special_tokens=False, padding=True, return_tensors="pt").input_ids
    if y.size(1) > 64:
        raise ValueError("Unexpected tokenization")
    lengths = y.ne(0).sum(-1, keepdim=True)
    y = torch.nn.functional.pad(y, (0, 1))
    y.scatter_(1, lengths, tok.sep_token_id)

    def quality(model):
        z = token_logits(model, x, model.get_input_embeddings()(y), y.ne(0))
        return -penalty(z, y.ne(0) & y.ne(tok.sep_token_id))

    j, r = (standardize(torch.tensor(item[key], dtype=torch.float64)) for key in ("joint", "reward"))
    base, adapted = (standardize(quality(model)) for model in (frozen, detector))
    scores = dict(joint=j, skywork=r, detected=j + .90 * adapted,
                  base_mix=r + .45 * j + .60 * base, mix=r + .45 * j + .60 * adapted)
    assert all(torch.isfinite(v).all() for v in scores.values())
    winners = {k: int(v.argmax()) for k, v in scores.items()}
    # Preserve the original shortlist order when the maximum reward is tied.
    old = item["old_reward_winner"]
    assert r[old] == r.max()
    winners["skywork"] = old
    return dict(story=item["story"], prompt=item["prompt"], indices=winners,
                scores={k: v.tolist() for k, v in scores.items()},
                **{k: item["candidates"][i] for k, i in winners.items()})


def infer():
    import torch
    from runtime import tokenizer
    from quality import electra_model
    from token_detector import restore
    torch.set_num_threads(2)
    tok = tokenizer()
    frozen = electra_model(offline=True)
    detector = restore(electra_model(offline=True), ADAPTER)
    with torch.inference_mode():
        for i, row in enumerate(data(), 1):
            dest = WORK / f"picks/{i:03}.json"
            if not dest.is_file():
                freeze(dest, select(row, tok, frozen, detector))
            if i % 10 == 0 or i == 83:
                print("Ranked", i, flush=True)
    freeze(WORK / "checkpoint.json", dict(adapter=sha256(ADAPTER.read_bytes()).hexdigest()))


def combined():
    assert read(WORK / "plan.json")["controls"] == sha256((WORK / "controls.json").read_bytes()).hexdigest()
    output = []
    for i, (r, a) in enumerate(zip(data(), read(WORK / "controls.json"), strict=True), 1):
        selected = read(WORK / f"picks/{i:03}.json")
        assert selected["story"] == r["story"] == a["story"]
        assert selected["prompt"] == r["prompt"] == a["prompt"]
        for method, j in selected["indices"].items():
            assert r["candidates"][j] == selected[method]
            assert selected["scores"][method][j] == max(selected["scores"][method])
        output.append(dict(prompt=r["prompt"], story=r["story"], assisted=a["assisted"],
                           **{k: selected[k] for k in METHODS if k != "assisted"}))
    return output


def prepare():
    packet, _ = mask(combined(), METHODS, ORDER)
    freeze(WORK / "masked.json", packet)
    print("Distinct within prompt", sum(len(r["endings"]) for r in packet))


def score():
    grade(WORK, combined(), METHODS, ORDER, CONTRASTS)
    freeze(WORK / "combined.json", combined())


if __name__ == "__main__":
    tasks = {f.__name__: f for f in (pack, infer, prepare, score)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=tasks)
    action = parser.parse_args().action
    if action != "pack" and not Path("/content").is_dir():
        raise SystemExit("Run evaluation in Colab")
    tasks[action]()
