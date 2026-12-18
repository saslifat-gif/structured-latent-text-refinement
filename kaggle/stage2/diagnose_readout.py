"""Attribution on development prompts. Nearest-vector tokens are an offline diagnostic only."""
import json
from collections import Counter

from runtime import OUT
from sample import Generator
from stories import prompt_ids
from continuous import SEQ, layout, encode_prompt, decode_logits
from parallel import RECIPES, fixed_noise, spaced_prior, text_from_ids
import torch
from torch.nn.functional import normalize


@torch.inference_mode()
def probe(g,prompts,offset,draws,kind):
    p=prompt_ids(g.tok,prompts)
    x=p.repeat_interleave(draws,dim=0)
    eps=fixed_noise(8671,offset,len(prompts),draws,x.device)
    cfg=RECIPES[kind]
    if cfg.method=="original":
        state,lens=g.prior.sample(x,steps=cfg.steps,noise=eps,temperature=cfg.temperature,guidance=cfg.guidance)
    else:
        state,lens=spaced_prior(g.prior,x,eps,cfg)
    context=encode_prompt(p,g.encoder,g.decoder).repeat_interleave(draws,0)
    valid,stop,_=layout(lens,SEQ)
    mask=torch.cat((x.ne(0),valid|stop),1)
    words=g.encoder.get_input_embeddings()
    both=torch.cat((words(x),state),1)
    h=g.encoder(inputs_embeds=both,attention_mask=mask.long()).last_hidden_state
    c,z=g.decoder.compress(h).chunk(2,dim=1)
    end=g.bridge(context,z)
    heads=dict(raw=decode_logits(context,z,g.decoder).argmax(-1),
               flow=decode_logits(context,end,g.decoder).argmax(-1),
               contextual=decode_logits(c,end,g.decoder).argmax(-1))
    # The diagnostic projection comes last. Its token IDs cannot affect any head.
    near=normalize(state,dim=-1)@normalize(words.weight,dim=-1).T
    similarity,source=near.max(-1)
    heads["nearest"]=source
    outputs=[]
    for j,size in enumerate(lens.sum(-1).tolist()):
        record={name:text_from_ids(g.tok,vec[j].tolist(),size) for name,vec in heads.items()}
        record.update(prompt=prompts[j//draws],story=1+offset+j//draws,sample=1+j%draws,length=size,
                      cosine=float(similarity[j,:size].mean()),method=kind,
                      changed={k:int((v[j,:size]!=source[j,:size]).sum()) for k,v in heads.items()})
        outputs.append(record)
    return outputs


def main():
    torch.set_num_threads(4)
    folder=OUT/"readout-dev"
    folder.mkdir(exist_ok=True)
    g=Generator()
    table=json.loads((OUT/"study/output/dev-spaced.json").read_text())
    prompts=[row["prompt"] for row in table]
    special=[]
    summaries={}
    for kind in ("base","spaced","steady","strong","fast"):
        rows=probe(g,[prompts[13]],13,16,kind)
        special.extend(rows)
        (folder/"birthday.json").write_text(json.dumps(special,indent=1))
        print(kind,Counter((k,s) for row in rows for k in ("nearest","flow","contextual")
                           for s in ("4th","40th") if s in row[k].split()),flush=True)
    for kind in ("base","spaced"):
        rows=[]
        for i in range(0,len(prompts),8):
            rows.extend(probe(g,prompts[i:i+8],i,1,kind))
        total=sum(r["length"] for r in rows)
        summaries[kind]=dict(tokens=total,stories=len(rows),mean_nearest_cosine=sum(r["cosine"] for r in rows)/len(rows),
            differing_tokens={k:sum(r["changed"][k] for r in rows) for k in ("raw","flow","contextual")},
            differing_rows={k:sum(r["nearest"]!=r[k] for r in rows) for k in ("raw","flow","contextual")},
            changed_by_flow=sum(r["flow"]!=r["raw"] for r in rows))
        (folder/(kind+".json")).write_text(json.dumps(rows,indent=1))
        (folder/"summary.json").write_text(json.dumps(summaries,indent=2))
        print(kind,summaries[kind],flush=True)


if __name__=="__main__":
    main()
