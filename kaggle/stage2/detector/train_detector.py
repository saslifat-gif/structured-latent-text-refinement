"""Single time-bounded private Kaggle T4 job. Never runs an optimizer on the Mac."""
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from datasets import load_dataset
from transformers import BertConfig, BertForMaskedLM, BertTokenizerFast

from continuous import BERT, REV, EmbeddingPrior, autocast
from quality import ELECTRA, ELECTRA_REV, electra_model
from stories import DATA, REVISION, digest, prepare, split
from token_detector import (PRIOR_SHA, RANK, attach, factors, paired_logits,
                            paired_loss, penalty, synthetic)

SEED = 719264
BATCH = 32
STEPS = 3200
STOP_SECONDS = 810
START = float(os.environ.get("DF_START", time.monotonic()))


def elapsed():
    return time.monotonic() - START


def log(*values):
    print(f"{elapsed():.1f}s", *values, flush=True)


def load_teacher(path, device):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PRIOR_SHA:
            raise ValueError("Event prior does not match the frozen protocol")
    data = torch.load(path, weights_only=True, map_location="cpu")
    assert data["config"]["bert"] == REV and data["config"]["data"] == REVISION
    prior = EmbeddingPrior(BertForMaskedLM(BertConfig.from_pretrained(BERT, revision=REV)))
    prior.load_state_dict(data["prior"], strict=True)
    return prior.requires_grad_(False).eval().to(device), data["config"]["splits"]


@torch.no_grad()
def validation_cases(prior, dev, batch_size=32):
    batches = []
    # Freeze the teacher draws once. Compare base and adapter against identical negatives.
    for rate, omit in ((.10, False), (.26, True)):
        for start in range(0, len(dev[0]), batch_size):
            x, y, lengths = (v[start:start + batch_size] for v in dev)
            altered, active, stop = synthetic(prior, x, y, lengths, rate=rate, omit_second=omit)
            batches.append((x, y, altered, active, stop))
    return batches


@torch.no_grad()
def validate(detector, batches):
    part = []
    for x, y, altered, active, stop in batches:
        with autocast(x.device):
            clean, noisy = paired_logits(detector, x, y, altered, active, stop)
        changed = y != altered
        usable = changed.any(1)
        idx = noisy.masked_fill(~active, -torch.inf).argmax(1, keepdim=True)
        hit = changed.gather(1, idx).flatten()
        gap = penalty(noisy, active) - penalty(clean, active)
        nll = torch.nn.functional.binary_cross_entropy_with_logits(
            noisy, changed.float(), reduction="none")
        part.append(torch.stack((usable.sum(), hit.sum(), ((gap > 0) & usable).sum(),
                                 active.sum(), (nll * active).sum(), changed.sum(),
                                 ((clean > 0) & active).sum())))
    used, top, preferred, total, loss, changed, fp = torch.stack(part).sum(0).tolist()
    if not (used > 0 and total > 0 and math.isfinite(loss)):
        raise ValueError("Invalid corruption benchmark")
    return dict(altered_stories=int(used), marked_tokens=int(changed), total_tokens=int(total),
                located=int(top), top1=top / used, preferred=int(preferred),
                intact_win_rate=preferred / used, nll=loss / total, clean_false_positive=fp / total)


def save(detector, config, measurements):
    # Replace only after the entire new checkpoint has reached disk.
    params = {k: v.detach().cpu() for k, v in factors(detector).items()}
    assert all(torch.isfinite(w).all() for w in params.values())
    torch.save(dict(adapter=params, config=config), "detector.tmp")
    os.replace("detector.tmp", "detector.pt")
    report = dict(config=config, benchmark=measurements, seconds=round(elapsed(), 2))
    Path("summary.tmp").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    os.replace("summary.tmp", "summary.json")


def main():
    if (not Path("/kaggle/input").is_dir() or not torch.cuda.is_available()
            or "DF_START" not in os.environ or "T4" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("Run only in the bounded private Kaggle T4 notebook")
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    device = torch.device("cuda:0")
    log(torch.__version__, torch.cuda.get_device_name(0))
    path, = Path("/kaggle/input").rglob("events.pt")
    prior, splits = load_teacher(path, device)
    tok = BertTokenizerFast.from_pretrained(BERT, revision=REV)
    assert tok.get_vocab() == BertTokenizerFast.from_pretrained(ELECTRA, revision=ELECTRA_REV).get_vocab()
    detector = electra_model().to(device)
    held, rows = split(load_dataset(DATA, revision=REVISION))
    assert {k: digest(v) for k, v in held.items()} == splits
    log("Teacher and splits verified")
    train = tuple(v.to(device) for v in prepare(tok, rows, held))
    assert len(train[0]) == 76908
    dev = tuple(v.to(device) for v in prepare(tok, held["dev"], {"pilot": held["pilot"]}))
    batches = validation_cases(prior, dev)
    metrics = {"base": validate(detector, batches)}
    log("Development corruption baseline", metrics["base"])
    detector = attach(detector).eval()
    params = list(factors(detector).values())
    assert {id(p) for p in params} == {id(p) for p in detector.parameters() if p.requires_grad}
    assert not any(p.requires_grad for p in prior.parameters())
    assert math.isclose(validate(detector, batches)["nll"], metrics["base"]["nll"],
                        rel_tol=.0002, abs_tol=1.e-5)
    config = dict(model=ELECTRA, revision=ELECTRA_REV, prior_sha256=PRIOR_SHA, rank=RANK,
                  data=REVISION, seed=SEED, splits=splits, train=len(train[0]), dev=len(dev[0]),
                  batch=BATCH, parameters=sum(p.numel() for p in params),
                  selection="last finite checkpoint before the fixed step or time limit")
    log("Trainable adapter parameters", config["parameters"])
    optimizer = torch.optim.AdamW(params, lr=0., weight_decay=.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=512)
    running = torch.zeros((), device=device)
    last = 0
    skipped = 0
    for i in range(1, STEPS + 1):
        if elapsed() >= STOP_SECONDS:
            break
        index = torch.randint(len(train[0]), (BATCH,), device=device)
        x, y, lengths = [v[index] for v in train]
        altered, active, stop = synthetic(prior, x, y, lengths)
        lr = .00022 * min(1., i / 160.) * (.12 + .88 * math.cos(math.pi * .5 * i / STEPS)**2)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        # Keep dropout off so the only difference between paired inputs is the substitution.
        with autocast(device):
            clean, noisy = paired_logits(detector, x, y, altered, active, stop)
        loss = paired_loss(clean, noisy, y != altered, active)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.)
        previous = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < previous)
        running += loss.detach()
        last = i
        if i % 100 == 0:
            log("Step", i, "mean loss", float(running / 100), "skipped", skipped)
            if not torch.isfinite(running):
                raise ValueError("Nonfinite training loss")
            running.zero_()
        if i == 100 or i % 800 == 0:
            metrics[str(i)] = validate(detector, batches)
            save(detector, dict(config, steps=i, skipped=skipped), metrics)
            log("Checkpoint", i, metrics[str(i)])
    if last <= skipped:
        raise RuntimeError("No optimizer update within the time budget")
    metrics[str(last)] = validate(detector, batches)
    save(detector, dict(config, steps=last, skipped=skipped), metrics)
    log("Final saved", last, metrics[str(last)])


if __name__ == "__main__":
    main()
