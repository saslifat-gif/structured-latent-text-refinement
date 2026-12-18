"""Private Kaggle run. Local CHECK_ONLY executes a dry pass and never steps an optimizer."""
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import BertTokenizerFast, BertModel, BertConfig

import parallel_decoder as pd
from continuous import (BERT, REV, SEQ, SEP, EmbeddingPrior, LocalFlow, autocast, encode_prompt,
                        encode_state, decode_logits)
from stories import DATA, REVISION, prepare, split, digest, prompt_ids

CHECK = os.environ.get("CHECK_ONLY")=="1"
DEVICE = torch.device("cpu" if CHECK else "cuda")
BATCH = 2 if CHECK else 48
PRIOR_STEPS = 1 if CHECK else 9000
BRIDGE_STEPS = 1 if CHECK else 1600
VALID_BATCH = 2 if CHECK else 16
START = time.monotonic()
random.seed(1337)
torch.manual_seed(1337)
torch.set_num_threads(4)
assert CHECK or torch.cuda.is_available()


def log(*values):
    print(f"{time.monotonic()-START:6.1f}s", *values, flush=True)


def frozen_models(path):
    with path.open("rb") as file:
        assert hashlib.file_digest(file,"sha256").hexdigest() == "e6a386917aabffe6daeff2a4e1112b4febe5cc12062192c2232ced1ea2beb173"
    state = torch.load(path,map_location="cpu",weights_only=True)
    assert (state["latent_dim"],state["max_length"]) == (768,64)
    enc = BertModel.from_pretrained(BERT,revision=REV)
    # Stage 1 overwrites every decoder tensor, so do not fetch a second BERT checkpoint.
    pd.cached_from_pretrained = lambda cls, **kwargs: enc.config if cls is BertConfig else BertModel(kwargs["config"])
    dec = pd.ParallelDecoder(768)
    dec.load_state_dict(state["decoder"],strict=True)
    return [m.eval().requires_grad_(False).to(DEVICE) for m in (enc,dec)]


def training_loop(net, dataset, steps, is_prior):
    name = "prior" if is_prior else "local flow"
    x,y,lens = dataset
    if is_prior:
        groups = [dict(params=[p for p in net.net.parameters() if p.requires_grad], peak=4e-5),
                  dict(params=list(net.style.parameters())+list(net.lengths.parameters()), peak=4e-4)]
    else:
        groups = [dict(params=list(net.parameters()), peak=1.5e-4)]
    optimizer = torch.optim.AdamW(groups,lr=0.,weight_decay=.01, fused=not CHECK)
    scaler = torch.amp.GradScaler("cuda", enabled=not CHECK, init_scale=1024)
    stats = torch.zeros(2,device=DEVICE)
    count = 0
    net.train()
    warmup = min(350, max(1,steps//10))
    for i in range(1,steps+1):
        ix = torch.randint(len(x), (BATCH if is_prior else min(BATCH,24),), device=DEVICE)
        x0, y0, l0 = x[ix], y[ix], lens[ix]
        ratio = min(1.,i/warmup)*(.15+.85*math.cos(math.pi*.5*i/steps)**2)
        for group in optimizer.param_groups:
            group["lr"] = group["peak"]*ratio
        optimizer.zero_grad(set_to_none=True)
        with autocast(DEVICE):
            if is_prior:
                loss, info = net.objective(x0,y0,l0)
            else:
                loss, info = net.objective(x0,y0,l0,encoder,decoder)
        if not CHECK:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scaler.step(optimizer)
            scaler.update()
        else:
            assert torch.isfinite(loss)
            assert all(p.grad is None for p in net.parameters())
        stats += info
        count += 1
        if i==1 or i%250==0 or i==steps:
            log(name,i, [round(v,5) for v in (stats/count).tolist()], "scale",scaler.get_scale())
            assert torch.isfinite(stats).all()
            count = 0
            stats.zero_()
        if is_prior and not CHECK and i in (1000,3000,6000,9000):
            model.eval()
            demo = generate([p for p,_ in held_out["dev"][:4]], seed=91, steps=18)
            log("dev", [{"p":s["prompt"],"g":s["generated"]} for s in demo[:2]])
            model.train()
        # Stay well inside the private session cap even on a slower GPU.
        if not CHECK and i%100 == 0 and time.monotonic()-START > (2320 if is_prior else 2600):
            log("runtime cap",name,i)
            break
    net.eval()
    return i


def readout(values, lens):
    ids = values.argmax(-1).tolist()
    text = []
    for row, n in zip(ids,lens.sum(-1).tolist()):
        body = row[:n]
        if SEP in body:
            body = body[:body.index(SEP)]
        text.append(tokenizer.decode(body,skip_special_tokens=True))
    return text,[row[n] == SEP for row,n in zip(ids,lens.sum(-1).tolist())]


@torch.inference_mode()
def generate(prompts, seed=72, strength=1., **settings):
    """All sampling is prompt-only. No reference lookup, copying or reranking."""
    x = prompt_ids(tokenizer,prompts).to(DEVICE)
    emb, lengths = model.sample(x,seed=seed,**settings)
    c = encode_prompt(x,encoder,decoder)
    z = encode_state(x,emb,lengths,encoder,decoder)
    raw, _ = readout(decode_logits(c,z,decoder), lengths)
    final = bridge(c,z,strength=strength)
    words, stopped = readout(decode_logits(c,final,decoder), lengths)
    return [dict(prompt=p, generated=g, prior_only=r, layout=l, stopped_at_plan=s)
            for p,g,r,l,s in zip(prompts,words,raw,lengths.tolist(),stopped)]


def sample_set(name, rows, probes=False):
    samples = []
    for start in range(0,len(rows),VALID_BATCH):
        group = rows[start:start+VALID_BATCH]
        prompts = [p for p,_ in group]
        seed = 72 + start
        selected = generate(prompts, seed=seed)
        if probes:
            alternatives = dict(shuffled_prompt_output=generate(prompts[-1:]+prompts[:-1],seed=seed),
                                second_seed=generate(prompts,seed=seed+1111),
                                unguided=generate(prompts,seed=seed,guidance=1.),
                                fast=generate(prompts, seed=seed,steps=8),
                                no_layout=generate(prompts,seed=seed,layout_signal=False))
            for label, row in alternatives.items():
                for rec, candidate in zip(selected, row):
                    rec[label] = candidate["generated"]
        for result, (_, ref) in zip(selected, group):
            result.update(reference=ref)
        samples.extend(selected)
    Path("samples-"+name+".json").write_text(json.dumps(samples,indent=2))
    log(name, len(rows), "stopped at predicted length",sum(r["stopped_at_plan"] for r in samples),
        "first", samples[0]["generated"])


def cpu_weights(model):
    return {k:v.cpu() for k,v in model.state_dict().items()}


if __name__ == "__main__":
    log("device", str(DEVICE) if CHECK else torch.cuda.get_device_name())
    checkpoint = Path(os.environ["CHECKPOINT"]) if CHECK else next(Path("/kaggle/input").rglob("stage1_rocstories_768_best.pt"))
    tokenizer = BertTokenizerFast.from_pretrained(BERT,revision=REV)
    assert tokenizer.vocab_size==30522
    encoder,decoder = frozen_models(checkpoint)
    model = EmbeddingPrior().to(DEVICE)
    bridge = LocalFlow().to(DEVICE).eval()
    assert torch.equal(encoder.get_input_embeddings().weight, model.net.get_input_embeddings().weight)
    if CHECK:
        from datasets import Dataset
        corpus = {s:Dataset.from_file(os.environ[s]) for s in ("train","test")}
    else:
        corpus = load_dataset(DATA,revision=REVISION)
    held_out, train = split(corpus)
    train_data = tuple(t.to(DEVICE) for t in prepare(tokenizer,train[:128] if CHECK else train,held_out))
    x, y, lens = train_data
    selected = lens.sum(-1)<32
    bridge_data = (x[selected],y[selected,:32].contiguous(),lens[selected])
    log("n train",len(x),"n local flow",len(bridge_data[0]),"sets",list(held_out))
    metadata = dict(bert=REV,data=REVISION,train=len(x),bridge=len(bridge_data[0]),
                    splits={k:digest(v) for k,v in held_out.items()},seed=1337)
    metadata["prior_steps"] = training_loop(model,train_data,PRIOR_STEPS,True)
    metadata["flow_steps"] = training_loop(bridge,bridge_data,BRIDGE_STEPS,False)
    if not CHECK:
        torch.save(dict(prior=cpu_weights(model),flow=cpu_weights(bridge),config=metadata),"continuous.pt")
    Path("run.json").write_text(json.dumps(metadata,indent=2))
    sample_set("dev",held_out["dev"][:2] if CHECK else held_out["dev"],probes=False)
    sample_set("pilot",held_out["pilot"][:2] if CHECK else held_out["pilot"], probes=True)
    # The 512 disjoint prompts remain unused until the generation recipe is frozen.
    log("done")
