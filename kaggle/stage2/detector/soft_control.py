"""Same-weight frozen ELECTRA control on the new 96 openings, before decoding.

Use the original Stage 1 inputs. Double-check the original score and every
candidate before the additional comparison can join the masked reading.
"""
import argparse
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import torch
import study
from branch_study import CACHE, WORK as EXTRA, restore
from parallel import text_from_ids
from quality import score_features, score
from readings import freeze, read
from receipts import digest
from revision import readout, DETECTOR_WEIGHT

WORK = study.TODAY / "soft-control"
ORDER = 835973
METHODS = ["original", "detected", "revision", "branches", "reference", "emphasis"]
CONTRASTS = [["detected", "emphasis"], ["emphasis", "original"], ["revision", "emphasis"]]


def design():
    return dict(n=study.N, seed=study.SEED, weight=DETECTOR_WEIGHT, order=ORDER,
                methods=METHODS, contrasts=CONTRASTS, study=digest(study.WORK / "design.json"),
                branches=digest(EXTRA / "design.json"), source=digest(Path(__file__)),
                scope="Secondary control fixed after the archival screen and before the new sample. "
                      "Compare trained against frozen extra detector penalty at weight 0.90, "
                      "on the same thirty-two pre-decode distributions. Reuse grades by exact text.")


def reserve():
    if not (WORK / "design.json").exists() and any((study.WORK / "cases").glob("*.json")):
        raise ValueError("Cannot reserve this study after generation has begun")
    assert DETECTOR_WEIGHT == .90 and len(study.prompts()) == 96
    freeze(WORK / "design.json", design())
    print("Weight control", digest(WORK / "design.json"), flush=True)


def ranking(features):
    """The same terms used by the original selector with a second, fixed weight."""
    original = score(features, "joint")
    cost = 3. * features["odd_mean"] + .5 * features["odd_peak"] + 2. * features["odd_rate"]
    extra = original - DETECTOR_WEIGHT * cost
    if not torch.isfinite(extra).all():
        raise ValueError("Non-finite score")
    return original, cost, extra


@torch.inference_mode()
def choose(pipe, state):
    state.check()
    start = time.monotonic()
    x, lengths = state.x, state.lengths
    logits = readout(pipe, x, state.vectors, lengths)
    features = score_features(x, logits, lengths, pipe.judge, pipe.electra)
    original, cost, extra = ranking(features)
    i, j = int(original.argmax()), int(extra.argmax())
    # Rendering occurs only after both choices have been made.
    words = [text_from_ids(pipe.tok, ids, n) for ids, n in
             zip(logits.argmax(-1).tolist(), lengths.sum(-1).tolist(), strict=True)]
    return dict(primary=original.tolist(), penalty=cost.tolist(), scores=extra.tolist(),
                original=i, emphasis=j, words=words, seconds=time.monotonic() - start)


def check(result, case):
    assert result["seed"] == case["seed"] and result["words"] == case["original_pool"]
    assert result["primary"] == case["scores"]["original"] and result["original"] == case["indices"]["original"]
    scores = torch.tensor(result["primary"]) - DETECTOR_WEIGHT * torch.tensor(result["penalty"])
    assert scores.tolist() == result["scores"] and int(scores.argmax()) == result["emphasis"]


def infer():
    assert design() == read(WORK / "design.json")
    roster = study.prompts()
    pipe, _ = study.pipeline()
    for i, prompt in enumerate(roster):
        target = WORK / f"cases/{i:03}.json"
        seed = study.SEED + 100003 * i
        if not target.exists():
            state = restore(CACHE / f"{i:03}.pt", pipe, prompt, seed)
            result = dict(seed=seed, **choose(pipe, state))
            check(result, read(study.WORK / f"cases/{i:03}.json"))
            freeze(target, result)
            print("Controlled", i + 1, "of", len(roster), round(result["seconds"], 2), flush=True)
        check(read(target), read(study.WORK / f"cases/{i:03}.json"))


if __name__ == "__main__":
    if not __debug__ or not Path("/content").is_dir():
        raise SystemExit("Use the prepared private Colab CPU")
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reserve", "infer"))
    (reserve if parser.parse_args().phase == "reserve" else infer)()
