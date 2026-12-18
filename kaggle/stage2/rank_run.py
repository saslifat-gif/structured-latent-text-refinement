"""Development sweep or independent confirmation. Both use only completed private checkpoints."""
from pathlib import Path
from dataclasses import asdict
import json
import os
import time
import hashlib

import torch
from datasets import Dataset,load_dataset
from transformers import BertConfig,BertForMaskedLM,BertModel,BertTokenizerFast
from continuous import BERT, REV, EmbeddingPrior, LocalFlow
from quality import ELECTRA, ELECTRA_REV, StoryJudge, electra_model
from parallel import Pipeline, RECIPES
from stories import DATA, REVISION, digest, human_rows
from train_continuous import frozen_models

CHECK = os.getenv("CHECK_ONLY")=="1"
DEVICE = torch.device("cpu" if CHECK else "cuda")
START = time.monotonic()
ROOT = Path("/kaggle/input")
torch.set_num_threads(4)
torch.manual_seed(305)


def log(*args):
    print(f"{time.monotonic()-START:6.1f}s",*args,flush=True)


def get_model(filename):
    file, = list(ROOT.rglob(filename))
    with file.open("rb") as stream:
        sha = hashlib.file_digest(stream,"sha256").hexdigest()
    log(filename,sha)
    data = torch.load(file, weights_only=True,map_location="cpu")
    assert data["config"]["bert"]==REV and data["config"]["data"]==REVISION
    return data,sha


def assemble():
    assert CHECK or torch.cuda.is_available()
    frozen_path = Path(os.environ["CHECKPOINT"]) if CHECK else next(ROOT.rglob("stage1_rocstories_768_best.pt"))
    enc,dec = frozen_models(frozen_path)
    tok = BertTokenizerFast.from_pretrained(BERT,revision=REV)
    electra_tok = BertTokenizerFast.from_pretrained(ELECTRA,revision=ELECTRA_REV)
    assert tok.get_vocab()==electra_tok.get_vocab()
    meta = dict(bert=REV,electra=ELECTRA_REV,rocstories=REVISION)
    if CHECK:
        prior = EmbeddingPrior()
        bridge = LocalFlow()
        judge = StoryJudge()
    else:
        # Both classification and generation are frozen. No test-time optimizer or adaptation.
        gen,meta["generator_sha256"] = get_model("continuous.pt")
        prior = EmbeddingPrior(BertForMaskedLM(BertConfig.from_pretrained(BERT,revision=REV)))
        prior.load_state_dict(gen["prior"],strict=True)
        bridge = LocalFlow()
        bridge.load_state_dict(gen["flow"],strict=True)
        meta["splits"] = gen["config"]["splits"]
        del gen
        state,meta["judge_sha256"] = get_model("judge.pt")
        assert meta["splits"] == state["config"]["splits"]
        judge = StoryJudge(BertModel(BertConfig.from_pretrained(BERT,revision=REV)))
        judge.load_state_dict(state["judge"],strict=True)
        del state
    electra=electra_model()
    for net in (prior,bridge,judge,electra):
        net.requires_grad_(False).eval().to(DEVICE)
    assert torch.equal(judge.bert.get_input_embeddings().weight,enc.get_input_embeddings().weight)
    assert torch.equal(prior.net.get_input_embeddings().weight,enc.get_input_embeddings().weight)
    return Pipeline(tok,enc,dec,prior,bridge,judge,electra),meta


def sample_rows(pipeline,prompts,*,seed,recipe,draws,trace):
    limit=max(1,32//draws) if not CHECK else 2
    rows=[]
    if not CHECK:
        torch.cuda.synchronize()
    start=time.monotonic()
    for i in range(0,len(prompts),limit):
        batch=pipeline.predict(prompts[i:i+limit],seed=seed,offset=i,draws=draws,recipe=recipe,audit=trace)
        rows.extend(batch)
        if i==0 or len(rows)%64==0:
            log(recipe,"prompts",len(rows),"/",len(prompts),"candidates",draws)
    if not CHECK:
        torch.cuda.synchronize()
    return rows, time.monotonic()-start


def experiment(settings):
    pipe,metadata=assemble()
    split=settings["split"]
    assert split in ("dev","confirm","pilot")
    if CHECK:
        source=Dataset.from_file(os.environ["test"])
    else:
        source=load_dataset(DATA,revision=REVISION,split="test")
    left,right={"dev":(128,256),"pilot":(0,128),"confirm":(256,768)}[split]
    pairs=list(human_rows(source,set(),right))[left:right]
    if CHECK:
        pairs=pairs[:2]
    else:
        assert digest(pairs)==metadata["splits"][split]
    log("input checks complete",split,len(pairs))
    prompts=[p for p,_ in pairs]
    metadata.update(protocol=settings,split_hash=digest(pairs),timing={},
                    recipes={k:asdict(RECIPES[k]) for k in settings["methods"]})
    for method,draws in settings["methods"].items():
        rows,seconds=sample_rows(pipe,prompts,seed=settings["seed"],recipe=method,
                                 draws=draws,trace=settings["trace"])
        assert len(rows)==len(pairs)
        # The generator and selector only receive prompts, never the endings.
        for row,(p,r) in zip(rows,pairs):
            assert row["prompt"]==p
            row["reference"]=r
        metadata["timing"][method]=dict(seconds=seconds,examples=len(rows),
                                        ms_per_story=1000*seconds/len(rows))
        Path(f"{split}-{method}.json").write_text(json.dumps(rows,indent=1,allow_nan=False))
        Path(f"{split}-protocol.json").write_text(json.dumps(metadata,indent=2))
        log("completed",method,round(seconds,2),"s")
        if not CHECK and time.monotonic()-START>settings["soft_cap"]:
            log("stopping between methods at the runtime cap")
            break
    log("done",split)
