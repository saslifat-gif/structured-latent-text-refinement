"""Run a development sweep or a single locked confirmation. References are only attached afterwards."""
import time
import statistics
import json
from dataclasses import asdict
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import BertModel

from fusion import POLICIES
from rank_run import DEVICE, START, log, assemble, get_model
from reader import Reader
from selection import run_batch
from stories import DATA, REVISION, digest, human_rows


def load_all():
    pipe,meta=assemble()
    ckpt,meta["reader_sha256"]=get_model("reader.pt")
    for k in ("splits","generator_sha256","judge_sha256"):
        assert meta[k]==ckpt["config"][k], k
    reader=Reader(BertModel(pipe.encoder.config))
    reader.load_state_dict(ckpt["reader"],strict=True)
    reader.eval().requires_grad_(False).to(DEVICE)
    return pipe,reader,meta


def benchmark(pipe,reader,prompts,settings):
    """Compare single-prompt latency after model loading, excluding audit/evaluation overhead."""
    perf={"device":torch.cuda.get_device_name(),"runs":{}}
    for name,cfg in settings["configs"].items():
        perf["runs"][name]={}
        for k in (1,4,16,32):
            if k>cfg["draws"]:
                continue
            params=dict(cfg,draws=k)
            milliseconds=[]
            for j in range(6):
                torch.cuda.synchronize()
                start=time.monotonic()
                run_batch(pipe,reader,[prompts[j]],offset=j,seed=settings["seed"],audit=False,
                          ablation=False,modes=(cfg["selection"],),**params)
                torch.cuda.synchronize()
                if j:
                    milliseconds.append(1000*(time.monotonic()-start))
            perf["runs"][name][k]={"ms":milliseconds,"median_ms":statistics.median(milliseconds)}
            log("latency",name,k,round(statistics.median(milliseconds),2))
    Path("latency.json").write_text(json.dumps(perf,indent=2))


def experiment(settings):
    pipe,reader,meta=load_all()
    if settings.get("context_check"):
        from consistency import prediction_head
        pipe.prediction_head=prediction_head(pipe.encoder)
    if settings.get("adapted"):
        state,meta["events_sha256"]=get_model("events.pt")
        for key in ("splits","generator_sha256","judge_sha256","reader_sha256"):
            assert state["config"][key]==meta[key]
        pipe.prior.load_state_dict(state["prior"],strict=True)
        assert torch.equal(pipe.prior.net.get_input_embeddings().weight,pipe.encoder.get_input_embeddings().weight)
        meta["update_steps"]=state["config"]["update_steps"]
        del state
    dataset=load_dataset(DATA,revision=REVISION,split="test")
    split=settings["split"]
    assert split in ("dev","confirm")
    if split=="confirm":
        assert len(settings["configs"])==1 and settings.get("locked")
    a,b=(128,256) if split=="dev" else (256,768)
    examples=list(human_rows(dataset,set(),b))[a:b]
    assert digest(examples)==meta["splits"][split]
    meta.update(settings=settings,timing={},recipes={},split_hash=digest(examples))
    prompts=[p for p,_ in examples]
    log("ready",split,len(prompts))
    pages={}
    for name,cfg in settings["configs"].items():
        if settings.get("adapt_before")==name:
            assert split=="dev" and not settings.get("adapted")
            from train_events import adapt
            adapt(pipe,meta)
            torch.cuda.empty_cache()
        meta["recipes"][name]=asdict(POLICIES[cfg["method"]])
        size=max(1,32//cfg["draws"])
        assert size*cfg["draws"]<=32
        results=[]
        torch.cuda.synchronize()
        start=time.monotonic()
        for i in range(0,len(prompts),size):
            outputs=run_batch(pipe,reader,prompts[i:i+size],offset=i,seed=settings["seed"],
                              audit=True,ablation=split=="confirm",**cfg)
            results.extend(outputs)
            if i==0 or len(results)%64==0:
                log(name,len(results),"/",len(prompts))
        torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        assert len(results)==len(examples)
        if settings.get("shortlist",0):
            from verifier import contenders
            pages[name]=[contenders(r["prompt"],r["candidates"],r["objectives"]["blend"],
                                    settings["shortlist"]) for r in results]
        for r,(p,ref) in zip(results,examples):
            assert r["prompt"]==p
            assert all(r[key]==r["candidates"][idx] for key,idx in r["indices"].items())
            r["reference"]=ref
        meta["timing"][name]=dict(stories=len(results),seconds=elapsed,
                                  ms_per_story=1000*elapsed/len(results))
        Path(f"{split}-{name}.json").write_text(json.dumps(results,allow_nan=False))
        if settings.get("adapt_before"):
            meta["settings"]={**settings,"configs":{k:settings["configs"][k] for k in meta["timing"]}}
        Path(f"{split}-protocol.json").write_text(json.dumps(meta,indent=2))
        log("finished",name,round(elapsed,1))
        if time.monotonic()-START>settings["soft_cap"]:
            break
    if (split=="dev" or settings.get("locked")) and time.monotonic()-START+110<settings["soft_cap"]:
        timing={**settings,"configs":{k:v for k,v in meta["settings"]["configs"].items() if k!="pre_overlap"}}
        benchmark(pipe,reader,prompts,timing)
    if pages and time.monotonic()-START<settings["soft_cap"]:
        # All primary results are already on disk before the optional secondary comparison.
        del pipe,reader
        torch.cuda.empty_cache()
        from verifier import compare_files
        try:
            compare_files(pages,split,DEVICE,log)
        except Exception as err:
            # Preserve the completed pre-decoding comparison if the optional public
            # classifier fails to load. The downstream verifier requires every file.
            log("secondary classifier unavailable",type(err).__name__)
            Path("secondary-error.json").write_text(json.dumps({"error":type(err).__name__}))
            import traceback
            traceback.print_exc()
    log("done")
