"""Fixed ROCStories continuation split and training-only sentence layouts."""
import hashlib
import json
import re

import torch

from continuous import SEQ, SEP

DATA = "mintujupally/ROCStories"
REVISION = "db6629716bd11c0d45bcb2fddc1b4bd6c35d8faa"
PILOT_HASH = "cd439df9c06df433089312016700a084e04b54809c05bf9d616fc3fc191549f7"


def human_rows(dataset, seen, limit=None):
    for row in dataset.shuffle(seed=1337, keep_in_memory=True):
        parts = re.split(r"(?<=[.!?])\s+", " ".join(row["text"].split()))
        if len(parts) != 5:
            continue
        p = " ".join(parts[:2])
        if p.lower() in seen:
            continue
        seen.add(p.lower())
        yield p, " ".join(parts[2:])
        if limit is not None:
            limit -= 1
            if limit == 0:
                return


def split(data):
    seen = set()
    validation = list(human_rows(data["test"], seen, 128+128+512))
    assert hashlib.sha256(json.dumps(validation[:128]).encode()).hexdigest() == PILOT_HASH
    assert len(validation) == 768
    return dict(pilot=validation[:128], dev=validation[128:256],
                confirm=validation[256:]), list(human_rows(data["train"], seen))


def prompt_ids(tok, prompts):
    return tok(list(prompts), padding="max_length", truncation=True, max_length=SEQ,
               return_tensors="pt").input_ids


def prepare(tok, train, held_out):
    banned = {tuple(row) for row in prompt_ids(tok,[p for rows in held_out.values() for p,_ in rows]).tolist()}
    # Only the three whole training sentences supply the supervised length labels.
    prompts, suffixes, layouts = [], [], []
    for offset in range(0,len(train),4096):
        rows = train[offset:offset+4096]
        endings = [re.split(r"(?<=[.!?])\s+", r) for _, r in rows]
        parts = tok([s for ss in endings for s in ss],add_special_tokens=False).input_ids
        xs = prompt_ids(tok, [p for p,_ in rows]).tolist()
        for j, (x, sentences) in enumerate(zip(xs, endings)):
            toks = parts[j*3:j*3+3]
            lens = [len(t) for t in toks]
            if min(lens) < 3 or max(lens) > 22 or sum(lens)>47 or tuple(x) in banned:
                continue
            if sentences[-1][-1] not in ".!?":
                continue
            prompts.append(x)
            suffixes.append(sum(toks, [])+[SEP]+[0]*(47-sum(lens)))
            layouts.append(lens)
    x, y, lengths = (torch.tensor(z,dtype=torch.long) for z in (prompts, suffixes, layouts))
    assert (y.ne(0).sum(1)==lengths.sum(1)+1).all()
    assert y.gather(1,lengths.sum(1,keepdim=True)).eq(SEP).all()
    return x,y,lengths


def digest(items):
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()
