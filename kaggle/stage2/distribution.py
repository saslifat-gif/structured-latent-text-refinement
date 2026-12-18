"""Held-out distribution checks using the project's text metrics and GPT-2 Large MAUVE.
Only completed output strings enter this offline script. No prompt or reference enters generation.
"""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/draftfree/2026-12-18"
sys.path[:0] = [str(OUT/".evaluation-libs"),str(ROOT)]
os.environ.update(HF_HUB_OFFLINE="1",USE_TF="0",TOKENIZERS_PARALLELISM="false",
                  OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="2")
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
import mauve
import faiss
from threadpoolctl import threadpool_limits
from evaluate import clean
from eval_text_metrics import compute_text_metrics

MODEL = "openai-community/gpt2-large"
REV = "32b71b12589c2f8d625668d2335a01cac3249519"


class Extractor:
    def __init__(self, path):
        self.path = path
        self.path.mkdir(parents=True,exist_ok=True)
        self.model = None
        self.cache = {}

    @torch.inference_mode()
    def __call__(self,texts,batch=16):
        items = [t for t in texts if t]
        key = sha256(json.dumps([REV,items]).encode()).hexdigest()
        path = self.path/(key+".npy")
        if path.exists():
            features=np.load(path,allow_pickle=False)
            assert features.shape==(len(items),1280)
            for txt,v in zip(items,features):
                self.cache[txt]=v
            return features
        if self.model is None:
            self.tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
            self.model=AutoModel.from_pretrained(MODEL,revision=REV,local_files_only=True,
                        use_safetensors=True,pad_token_id=self.tok.eos_token_id).requires_grad_(False).eval()
        missing=list(dict.fromkeys(s for s in items if s not in self.cache))
        if missing:
            tokens=self.tok(missing,truncation=True,max_length=128).input_ids
            order=sorted(range(len(tokens)), key=lambda i:len(tokens[i]))
            for start in range(0,len(order),batch):
                ii=order[start:start+batch]
                ids=[torch.tensor(tokens[i]) for i in ii]
                size=torch.tensor([len(seq) for seq in ids])
                x=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=0)
                keep=torch.arange(x.shape[1])[None]<size[:,None]
                out=self.model(input_ids=x,attention_mask=keep.long(),use_cache=False)
                feat=out.last_hidden_state[torch.arange(len(ii)),size-1].cpu().numpy()
                assert np.isfinite(feat).all()
                for j,v in zip(ii,feat):
                    self.cache[missing[j]]=v.copy()
        result=np.stack([self.cache[t] for t in items])
        np.save(path,result,allow_pickle=False)
        return result


def measure(source,keys,seeds):
    tables=json.loads((source/"review.json").read_text())
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(2)
    texts={key:[clean(r["text"]) for r in rows] for key,rows in tables.items()}
    embed=Extractor(OUT/".mauve-features")
    ref=embed(texts["reference"])
    print("Encoded reference",ref.shape,flush=True)
    results={}
    meta={"model":MODEL,"revision":REV,"max_tokens":128,"seeds":seeds,
          "preprocessing":"Case-fold, normalize apostrophes, drop empty strings from MAUVE only. Score endings alone.",
          "reference":"Full human continuation","summary":results}
    for name in keys or texts.keys():
        values=texts[name]
        metrics=compute_text_metrics(values,include_mauve=False)
        summary={k:v for k,v in metrics.items() if v is not None}
        vectors=embed(values)
        scores=[]
        with threadpool_limits(limits=1):
            for seed in seeds:
                result=mauve.compute_mauve(p_features=vectors,q_features=ref,seed=seed,verbose=False)
                scores.append(float(result.mauve))
        results[name]=dict(**summary,n=len(vectors),num_buckets=result.num_buckets,
                           mauve=float(np.mean(scores)),stdev=float(np.std(scores)),
                           min_mauve=min(scores),max_mauve=max(scores),scores=scores)
        print(name,results[name],flush=True)
        (source/"distribution.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        with (source/"distribution.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=["method",*results[name]])
            writer.writeheader()
            for k,v in results.items():
                writer.writerow(dict(method=k,**v))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,default=[25,53,91])
    parser.add_argument("--keys",nargs="+")
    args=parser.parse_args()
    measure(args.source,args.keys,args.seeds)
