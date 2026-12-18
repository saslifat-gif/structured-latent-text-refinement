"""One CPU development comparison on the same 32 prompts and candidates. Inference only."""
import json
import random
import time
import torch

from demo import pipeline
from runtime import OUT
from compare_outputs import verify_rows
from screen import plan
from consistency import prediction_head
from selection import run_batch
from held_out import checked_splits


def main():
    torch.set_num_threads(4)
    dev=checked_splits()["dev"]
    used={i for label in ("sampling","base","pace","compare_overlap") for i in plan(label)[1]}
    ids=sorted(set(range(128))-used)
    assert len(ids)==32
    rng=random.Random(82219)
    folder=OUT/"ai-screens/consistency"
    folder.mkdir(exist_ok=True,parents=True)
    pipe=pipeline(32,"blend",method="overlap",original=True)
    pipe.prediction_head=prediction_head(pipe.encoder,offline=True)
    config=dict(method="overlap",draws=32,weight=14,selection="masked")
    samples=[]
    for n,ix in enumerate(ids,1):
        filename=folder/f"dev-{ix:03d}.json"
        prompt=dev[ix][0]
        if not filename.exists():
            start=time.monotonic()
            row,=run_batch(pipe,pipe.reader,[prompt],offset=ix,seed=8671,audit=True,**config)
            verify_rows([row],config)
            filename.write_text(json.dumps(row,allow_nan=False))
            print(n,len(ids),round(time.monotonic()-start,2),flush=True)
        else:
            row=json.loads(filename.read_text())
            assert row["prompt"]==prompt
            verify_rows([row],config)
        choices=rng.sample(["joint32","clarity32","masked32"],3)
        samples.append(dict(opening=prompt,**{a:row[b] for a,b in zip("ABC",choices)}))
    (folder/"masked.json").write_text(json.dumps(samples,indent=2))


if __name__=="__main__":
    main()
