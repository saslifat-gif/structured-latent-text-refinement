"""Secondary score-only comparison on completed candidates. This module has no generator."""
import json
import math
from pathlib import Path
import re
import time

import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer

MODEL="Skywork/Skywork-Reward-V2-Qwen3-1.7B"
REV="e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc"
QUERY=("Continue the following short story in exactly three short sentences. "
       "Keep the same people and facts. Show a believable sequence of events with a natural ending. "
       "Use ordinary English, avoid repeating phrases, and write only the continuation.\n\n")


def contenders(prompt,candidates,values,limit):
    if not prompt.strip() or len(candidates)!=len(values) or not 1<=limit<=len(values):
        raise ValueError("Invalid candidate list.")
    order=sorted(range(len(values)),key=lambda j:-values[j])[:limit]
    return dict(prompt=prompt,pool=order,words=[candidates[i] for i in order],soft=[values[i] for i in order])


def formalize(tokenizer,prompt,candidate):
    # Normalizing spaces only affects classification. Returned candidates are always byte-identical.
    text=re.sub(r"(?<=\w)\s*'\s*(?=\w)","'",candidate)
    messages=[dict(role="user",content=QUERY+prompt),dict(role="assistant",content=text)]
    context=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
    if tokenizer.bos_token and context.startswith(tokenizer.bos_token):
        context=context[len(tokenizer.bos_token):]
    return context


def load(device,offline=False):
    opts=dict(revision=REV,local_files_only=offline,trust_remote_code=False)
    tok=AutoTokenizer.from_pretrained(MODEL,**opts)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    tok.padding_side="right"
    dtype=torch.float16 if torch.device(device).type=="cuda" else torch.float32
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,**opts,num_labels=1,
            use_safetensors=True,dtype=dtype,attn_implementation="sdpa")
    model.config.pad_token_id=tok.pad_token_id
    model.config.use_cache=False
    return tok,model.to(device).requires_grad_(False).eval()


@torch.inference_mode()
def classify(tok,model,items,batch=32,log=None):
    strings=[formalize(tok,group["prompt"],t) for group in items for t in group["words"]]
    order=sorted(range(len(strings)),key=lambda j:len(strings[j]))
    rewards=[None]*len(strings)
    device=next(model.parameters()).device
    for start in range(0,len(strings),batch):
        ids=order[start:start+batch]
        enc=tok([strings[j] for j in ids],return_tensors="pt",padding=True,truncation=False).to(device)
        if enc.input_ids.size(1)>384:
            raise ValueError("Unexpectedly long candidate.")
        logits=model(**enc).logits.float().flatten().cpu().tolist()
        if len(logits)!=len(ids) or not all(math.isfinite(x) for x in logits):
            raise ValueError("Invalid classifier outputs.")
        for j,value in zip(ids,logits):
            rewards[j]=value
        if log and (start==0 or (start+len(ids))%512==0):
            log("classified",start+len(ids),"/",len(strings))
    return rewards


def choose(items,scores):
    if len(scores)!=sum(len(r["pool"]) for r in items):
        raise ValueError("Exactly one score is required per candidate.")
    out=[]
    cursor=0
    for r in items:
        size=len(r["pool"])
        sub=scores[cursor:cursor+size]
        cursor+=size
        choice=max(range(size),key=sub.__getitem__)
        out.append(dict(prompt=r["prompt"],pool=r["pool"],scores=sub,index=r["pool"][choice],
                        verified=r["words"][choice]))
        if size>8:
            small=max(range(8),key=sub.__getitem__)
            out[-1].update(index8=r["pool"][small],verified8=r["words"][small])
    return out


def compare_files(pages,split,device,log):
    start=time.monotonic()
    tok,model=load(device)
    log("classifier ready")
    meta=dict(model=MODEL,revision=REV,query=QUERY,seconds_to_load=time.monotonic()-start,timing={})
    for name,items in pages.items():
        start=time.monotonic()
        scores=classify(tok,model,items,log=log)
        final=choose(items,scores)
        meta["timing"][name]=dict(n=len(items),candidates=len(scores),seconds=time.monotonic()-start)
        Path(f"{split}-extra-{name}.json").write_text(json.dumps(final,allow_nan=False))
        Path(f"{split}-extra-protocol.json").write_text(json.dumps(meta,indent=2))
        log("classifier complete",name)
