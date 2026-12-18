"""Offline diagnostics for the locked comparison. No candidate is selected using these measures."""
from collections import Counter
from hashlib import sha256
import json
import math
import re

import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
from details import REV, WORDS
from evaluate import clean,embeddings,DEFAULT_EMB
from study_eval import OUT,LOCAL_MINI
from runtime import tokenizer

METHODS=("selected","single","verified","verified8","draft_3","draft_5","gaussian","conditional","reference")
ROOT=OUT/"final-scores"


def strip_terms(text,terms):
    banned=set(terms["name"]+terms["number"])
    text=clean(text)
    return " ".join(WORDS.sub(lambda m:" " if m.group(0) in banned else m.group(0),text).split())


def identify(sim,near):
    mine=sim.diag()[:,None]
    others=sim[~torch.eye(len(sim),dtype=torch.bool)].reshape(len(sim),-1)
    return {"first":int((mine>others.max(1,keepdim=True).values).sum()),
            "pairwise":float((mine>others).float().mean()),
            "beats_nine_nearest":float((mine>sim.gather(1,near)).all(1).float().mean()),
            "mean_similarity":float(mine.mean())}


def matching(tables,terms):
    """Classify source among all 512, then against nine similar openings. Strict wins only."""
    prompts=[r["prompt"] for r in tables["selected"]]
    model_path=str(LOCAL_MINI) if LOCAL_MINI.exists() else DEFAULT_EMB
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    net=AutoModel.from_pretrained(model_path,local_files_only=True).eval().requires_grad_(False)
    summary={}
    for mask in [False,True]:
        def embed(raw):
            texts=[strip_terms(t,c) if mask else clean(t) for t,c in zip(raw,terms,strict=True)]
            return embeddings(net,tok,texts,"cpu",32)
        anchors=embed(prompts)
        near=(anchors@anchors.T).fill_diagonal_(-10).topk(9,1).indices
        group={}
        for k in METHODS:
            r=tables[k]
            assert [x["prompt"] for x in r]==prompts
            stats=identify(embed([item["text"] for item in r])@anchors.T,near)
            if not mask:
                assert abs(stats["pairwise"]-np.mean([x["semantic_win"] for x in r]))<2e-4
            group[k]=stats
        summary["without_prompt_terms" if mask else "full"]=group
    return summary


def diversity_and_width(tables):
    tok=tokenizer()
    lengths=lambda texts:list(map(len,tok(texts,add_special_tokens=False).input_ids))
    prompt_len=lengths([r["prompt"] for r in tables["selected"]])
    ref_len=lengths([r["text"] for r in tables["reference"]])
    info=dict(prompt_over_30=sum(n>30 for n in prompt_len),answer_over_31=sum(n>31 for n in ref_len),
              answer_over_64=sum(n>64 for n in ref_len),subset_both_fit=sum(x<=30 and y<=31 for x,y in zip(prompt_len,ref_len)),
              data={})
    for k in METHODS:
        rows=tables[k]
        subset=[r for x,y,r in zip(prompt_len,ref_len,rows,strict=True) if x<=30 and y<=31]
        text=[clean(r["text"]) for r in rows]
        # Distinct stories can still repeat a short final sentence across prompts.
        endings=[re.split(r"(?<=[.!?])\s+",t)[-1] for t in text if t]
        last=Counter(endings)
        info["data"][k]=dict(same_last_sentence_as_other=sum(n for n in last.values() if n>1),
                             unique_last_sentences=len(last),short_subset={a:sum(r[a] for r in subset)
                             for a in ("repeated_bigram","repeated_4","prompt_5gram","three_ends")},
                             most_frequent_last=last.most_common(4))
    return info


def contrast(tables):
    answer={}
    for a,b in [("single","selected"),("no_support","selected"),("no_flow","selected"),
                ("unadjusted_prior","no_support"),("unadjusted_prior","no_flow"),("nearest","selected"),
                ("rerank_no_flow","selected"),("rerank_no_support","selected"),
                ("selected","verified"),("verified8","verified"),("best4","selected"),("best8","selected"),("best16","selected")]:
        both=list(zip(tables[a],tables[b],strict=True))
        changed=[i for i,(x,y) in enumerate(both,1) if x["text"]!=y["text"]]
        transitions={}
        for key in ("repeated_bigram","repeated_4","prompt_5gram","three_ends","training_8"):
            safer=[x[key] and not y[key] for x,y in both]
            added=[y[key] and not x[key] for x,y in both]
            transitions[key]=dict(removed=sum(safer),added=sum(added))
        answer[a+"_to_"+b]=dict(changed=len(changed),ids=changed,transitions=transitions)
    return answer


def mechanism():
    rows=json.loads((OUT/"confirmation/output/confirm-final.json").read_text())
    fields=rows[0]["slot_counts"]
    counts={k:sum(r["slot_counts"][k] for r in rows) for k in fields}
    counts["cosine_mean"]=counts.pop("cosine_sum")/counts["active"]
    counts["changed_winners"]={path:sum(r["indices"]["selected"]!=r["reselected"][path]["index"] for r in rows)
                               for path in ("no_flow","no_support")}
    return counts


def pairs(a,b):
    """Paired difference in binary ratings and two-sided exact McNemar test."""
    d=np.array(a,dtype=np.int16)-np.array(b,dtype=np.int16)
    plus=int((d>0).sum())
    minus=int((d<0).sum())
    n=plus+minus
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(plus,minus)+1))/2**n)
    sim=np.random.default_rng(2049).choice(d,size=(20000,len(d))).mean(1)
    return dict(total=len(a),only_first=plus,only_second=minus,both=int(np.logical_and(a,b).sum()),
                neither=int((np.logical_not(np.logical_or(a,b))).sum()),difference=float(d.mean()),
                paired_bootstrap_95=np.percentile(sim,[2.5,97.5]).tolist(),exact_two_sided=p)


def review():
    primary=json.loads((OUT/"ai-review/ai-review.json").read_text())["items"]
    secondary=json.loads((OUT/"ai-screens/extra/ratings.json").read_text())["items"]
    assert len(primary)==len(secondary)==64
    assert not {r["story"] for r in primary}&{r["story"] for r in secondary}
    per={}
    for name,a,b,rows in (("vs_first","selected","single",primary),("vs_draft","selected","draft_3",primary),
                          ("extra_vs_selected","verified","selected",secondary),
                          ("extra_vs_eight","verified","verified8",secondary),
                          ("eight_vs_selected","verified8","selected",secondary)):
        per[name]=pairs(*[[r["ratings"][k]>=2 for r in rows] for k in (a,b)])
    return per


def main():
    torch.set_num_threads(4)
    tables=json.loads((ROOT/"review.json").read_text())
    ps=[r["prompt"] for r in tables["selected"]]
    assert len(set(ps))==512
    key=sha256(json.dumps([ps,REV]).encode()).hexdigest()
    terms=json.loads((ROOT/("terms-"+key[:12]+".json")).read_text())
    result=dict(description="Offline diagnostics. Names and numerals tagged from each opening are stripped literally from both strings in one sensitivity check. The nine nearest negatives are computed in that same condition.",
                width=diversity_and_width(tables),changes=contrast(tables),retrieval=matching(tables,terms),
                slot_counts=mechanism())
    if (OUT/"ai-review/ai-review.json").exists() and (OUT/"ai-screens/extra/ratings.json").exists():
        result["ratings"]=review()
    (ROOT/"diagnostics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("Wrote",ROOT/"diagnostics.json")


if __name__=="__main__":
    main()
