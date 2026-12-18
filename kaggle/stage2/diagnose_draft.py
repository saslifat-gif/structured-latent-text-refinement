"""Separate answer-assisted diagnostic of the original DraftPrior.

Match train_draft_prior.py's protected-word dropout and 0.7 latent mixing. Compare
isolated prefixes, draft-derived context, and the training-style true-suffix prefix.
The last row is an oracle. All rows receive reference-derived drafts.
"""
import argparse
import json
import random
from pathlib import Path

from runtime import frozen,tokenizer,decode,OUT,STAGE1
from draft_controls import load_control,pack_prompt_suffix_inputs,logits
import torch

PUNCT = set(".,;:!?-()'"+'"')


def drop_words(tokens,drop,tok,seed):
    rng = random.Random(seed)
    body = []
    for i in tokens.tolist():
        if i in tok.all_special_ids:
            continue
        t = tok.convert_ids_to_tokens(i).removeprefix("##")
        keep = t in PUNCT or any(c.isdigit() for c in t) or len(t)>=6 and t.isalpha()
        if keep or rng.random()>=drop/100:
            body.append(i)
    return body+[0]*(len(tokens)-len(body))


@torch.inference_mode()
def compare(records,width,drop,stage1,tok,all_modes):
    enc,dec = frozen(stage1,slots=width)
    prior,alpha = load_control(drop,width)
    label = f"d{drop:02}_w{width}"
    sums = {}
    rng = torch.Generator().manual_seed(72)

    def encode(ids):
        return dec.compress(enc(ids,attention_mask=ids.ne(0).long()).last_hidden_state)

    for i in range(0,len(records),16):
        rows = records[i:i+16]
        x = [r["prompt"] for r in rows]
        y = [r["reference"] for r in rows]
        packed = pack_prompt_suffix_inputs(tok,x,y,width,width)["input_ids"]
        target = packed[:,width:]
        draft = torch.tensor([drop_words(r,drop,tok,42+i+j) for j,r in enumerate(target)])
        draft_mask = draft.ne(0)
        z = encode(torch.cat((packed[:,:width],draft),1))
        source = z[:,width:]
        mix = alpha*source + (1.-alpha**2)**.5*(torch.randn(source.shape,generator=rng)*.28-.003)
        pos = torch.arange(width,2*width,dtype=torch.float32)[None].expand(len(rows),-1)/(2*width-1)
        level = source.new_full((len(rows),),alpha)
        cases = {"draft_context":(z[:,:width],draft_mask)}
        if all_modes:
            isolated = encode(packed[:,:width])
            exact = encode(packed)[:,:width]
            zero_pad = isolated*packed[:,:width].ne(0).unsqueeze(-1)
            cases.update(isolated=(isolated,draft_mask),
                         isolated_full_no_mask=(isolated,None),
                         isolated_zero_with_mask=(zero_pad,draft_mask),
                         isolated_no_mask=(zero_pad,None),
                         true_context=(exact,draft_mask),
                         training_oracle=(exact,target.ne(0)))
        for j,record in enumerate(rows):
            record[label+"_input"] = decode(tok,draft[j])
        for key,(prefix,mask) in cases.items():
            tag = f"{label}_{key}"
            start = mix if mask is None else mix*mask.unsqueeze(-1)
            pred = prior(start,prefix,level,pos,mask)
            values = logits(dec,prefix,pred)
            ids = values.argmax(-1)
            valid = target.ne(0)
            probs = values.softmax(-1).gather(-1,target[...,None]).squeeze(-1)
            hits, count, prob = sums.get(tag,(0,0,0.))
            sums[tag] = (hits+int(((ids==target)&valid).sum()),count+int(valid.sum()),
                         prob+float(probs[valid].sum()))
            cap = (draft_mask if mask is None else mask).sum(1)
            for r,p,n in zip(rows,ids,cap):
                r[tag] = decode(tok,p,n)
    stats={label:dict(top1=h/c,target_probability=p/c,tokens=c) for label,(h,c,p) in sums.items()}
    print(json.dumps(stats),flush=True)
    return stats


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=OUT/"gaussian/output/samples-1500.json")
    ap.add_argument("--output",type=Path,default=OUT/"assisted")
    ap.add_argument("--stage1-64",type=Path)
    ap.add_argument("--ablate",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(4)
    records=[{"prompt":r["prompt"],"reference":r["reference"]} for r in json.loads(args.source.read_text())]
    tok=tokenizer()
    stats=compare(records,32,5,STAGE1,tok,args.ablate)
    if args.stage1_64:
        stats.update(compare(records,64,3,args.stage1_64,tok,args.ablate))
        stats.update(compare(records,64,0,args.stage1_64,tok,False))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"drafts.json").write_text(json.dumps(records,indent=2))
    (args.output/"reconstruction.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
