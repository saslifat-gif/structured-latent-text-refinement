"""Development-only readout study. Models and splits are identical across settings."""
from dataclasses import asdict
from pathlib import Path
import json
import time
from datasets import load_dataset

from fusion import check_fusion,POLICIES
from stories import DATA,REVISION,digest,human_rows
from rank_run import assemble,log,START


def main():
    pipe,meta=assemble()
    data=load_dataset(DATA,revision=REVISION,split="test")
    examples=list(human_rows(data,set(),256))[128:]
    assert digest(examples)==meta["splits"]["dev"]
    seed,draws,levels=8671,16,[0,14,32]
    methods=["base","varied","narrative","warm","moderate"]
    protocol=dict(**meta,methods={},seed=seed,draws=draws,levels=levels,split="dev")
    prompts=[p for p,_ in examples]
    for method in methods:
        start=time.monotonic()
        rows=[]
        counts={w:[0,0] for w in levels}
        for i in range(0,len(prompts),2):
            outputs,checks=check_fusion(pipe,prompts[i:i+2],method,seed,i,draws,levels)
            rows.extend(outputs)
            for w,(miss,all_tokens) in checks.items():
                counts[w][0]+=miss
                counts[w][1]+=all_tokens
            if i==0 or len(rows)%64==0:
                log(method,len(rows))
        elapsed=time.monotonic()-start
        for row,(p,r) in zip(rows,examples):
            assert row["prompt"]==p
            row["reference"]=r
        protocol["methods"][method]=dict(elapsed=elapsed,recipe=asdict(POLICIES[method]),drift=counts)
        log(method,"diagnostic counts",counts)
        Path(f"dev-{method}.json").write_text(json.dumps(rows,indent=1,allow_nan=False))
        Path("dev-protocol.json").write_text(json.dumps(protocol,indent=2))
        if time.monotonic()-START>770:
            break
    log("done")


if __name__=="__main__":
    main()
