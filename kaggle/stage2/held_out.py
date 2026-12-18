"""Prepare independent baseline continuations for a locked split, without any target context."""
import argparse
import json
from pathlib import Path
import torch
from datasets import Dataset, load_dataset

from sample import Generator
from stories import DATA, REVISION, digest, human_rows, prompt_ids, split
from runtime import OUT, tokenizer

EXPECTED = {"pilot":"cd439df9c06df433089312016700a084e04b54809c05bf9d616fc3fc191549f7",
            "dev":"da99c578965f5b67e17ba2176ec9570c0f331e66d92a673600afa90eca47bb4a",
            "confirm":"68df801a36116a5d2dbc8929a0219b7f77984282d6f793a76c46929ab3baf8c2"}


def corpus():
    path = Path.home()/".cache/huggingface/datasets/mintujupally___roc_stories/default/0.0.0"/REVISION
    if path.is_dir():
        return {k:Dataset.from_file(str(path/f"roc_stories-{k}.arrow")) for k in ("train","test")}
    return load_dataset(DATA,revision=REVISION)


def checked_splits():
    data = corpus()
    held, _ = split(data)
    assert {k:digest(v) for k,v in held.items()} == EXPECTED
    tok = tokenizer()
    def key(rows):
        return set(map(tuple,prompt_ids(tok,[p for p,r in rows]).tolist()))
    original = list(human_rows(data["train"],set(p.lower() for p,_ in held["pilot"]),16000))
    assert digest(original) == "47bf532c771d738f91de0bcbfba66459fa6c681a7d0cce93478a8fe6ada10d97"
    seen = key(original)
    for name, group in held.items():
        ids = key(group)
        assert len(ids)==len(group) and not ids.intersection(seen), name
        seen.update(ids)
    return held


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=list(EXPECTED),default="confirm")
    parser.add_argument("--models",nargs="+",default=["gaussian","conditional"])
    parser.add_argument("--batch-size",type=int,default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    pairs = checked_splits()[args.split]
    prompts = [p for p,_ in pairs]
    output = OUT/args.split
    output.mkdir(parents=True,exist_ok=True)
    records = [{"prompt":p} for p in prompts]
    for name in args.models:
        generator = Generator(name)
        for i in range(0,len(prompts),args.batch_size):
            completions = generator.sample(prompts[i:i+args.batch_size],seed=72+i)
            for j,g in enumerate(completions):
                records[i+j][name] = g
        del generator
        print(args.split,name,len(records),"generated",flush=True)
    # Attach the references only after all calls to the sampling interface.
    for record, (p,ref) in zip(records,pairs):
        assert record["prompt"]==p
        record.update(reference=ref)
    (output/("local-"+"-".join(args.models)+".json")).write_text(json.dumps(records,indent=2))


if __name__ == "__main__":
    main()
