"""Diagnose whether a readout preserves a name or numeral already in the prompt and prior.

A name need never be mentioned. This check is conditional on a literal match
in the diagnostic nearest-vector projection, computed after generation.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

NER="dslim/bert-base-NER"
REV="d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc"
WORDS=re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*|[0-9]+(?:st|nd|rd|th)?",re.I)
NUM=re.compile(r"[0-9]+(?:st|nd|rd|th)?",re.I)


def tokens(s):
    return set(WORDS.findall(s.lower()))


@torch.inference_mode()
def prompt_terms(prompts):
    tok=AutoTokenizer.from_pretrained(NER,revision=REV,local_files_only=True)
    model=AutoModelForTokenClassification.from_pretrained(NER,revision=REV,local_files_only=True,
                    use_safetensors=True).requires_grad_(False).eval()
    person=[i for i,name in model.config.id2label.items() if name.endswith("-PER")]
    assert person
    terms=[]
    for left in range(0,len(prompts),16):
        batch=prompts[left:left+16]
        x=tok(batch,padding=True,return_tensors="pt",return_offsets_mapping=True)
        spans=x.pop("offset_mapping").tolist()
        scores=model(**x).logits.float().softmax(-1)[:,:,person].sum(-1).tolist()
        for p,parts,prob in zip(batch,spans,scores):
            tags={"name":set(),"number":set()}
            for m in WORDS.finditer(p):
                w=m.group()
                if NUM.fullmatch(w):
                    tags["number"].add(w.lower())
                    continue
                inside=[v for (a,b),v in zip(parts,prob) if a<m.end() and b>m.start()]
                if len(w)>1 and inside and sum(inside)/len(inside)>.7:
                    tags["name"].add(w.lower())
            terms.append({k:sorted(v) for k,v in tags.items()})
    return terms


def evaluate(rows,terms,labels):
    examples=[]
    counts={}
    for key in ("name","number","both"):
        counts[key]=dict(mentioned=0,prompts=0,projected=0,kept={k:0 for k in labels},lost={k:0 for k in labels})
    for i,(r,item) in enumerate(zip(rows,terms),1):
        base=tokens(r["nearest"])
        for kind in counts:
            tags=set(item[kind]) if kind!="both" else set(item["name"]+item["number"])
            present=base & tags
            c=counts[kind]
            c["mentioned"]+=len(tags)
            c["projected"]+=len(present)
            c["prompts"]+=int(bool(present))
            if not present:
                continue
            changes={}
            for k in labels:
                missing=sorted(present-tokens(r[k]))
                c["kept"][k]+=len(present)-len(missing)
                c["lost"][k]+=len(missing)
                if missing:
                    changes[k]=missing
            if kind=="both" and changes:
                examples.append(dict(story=i,prompt=r["prompt"],nearest=r["nearest"],missing=changes,
                                     **{k:r[k] for k in labels}))
    return dict(model=NER,revision=REV,threshold=.7,n=len(rows),counts=counts,losses=examples)


def run(source,folder,labels):
    rows=json.loads(source.read_text())
    prompts=[r["prompt"] for r in rows]
    assert len(set(prompts))==len(prompts)
    key=sha256(json.dumps([prompts,REV]).encode()).hexdigest()
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/("terms-"+key[:12]+".json")
    if not path.exists():
        path.write_text(json.dumps(prompt_terms(prompts),indent=1))
    result=evaluate(rows,json.loads(path.read_text()),labels)
    (folder/(source.stem+"-details.json")).write_text(json.dumps(result,indent=1))
    print(source.name,result["counts"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files",type=Path,nargs="+")
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--labels",nargs="+",default=["raw","flow","contextual"])
    options=ap.parse_args()
    torch.set_num_threads(4)
    for file in options.files:
        run(file,options.out,options.labels)
