"""A single, prompt-only inference path shared by Kaggle confirmation and the Mac demo."""
import torch
from torch.nn.functional import normalize

from fusion import project
from parallel import text_from_ids
from quality import score_features, score, SoftReadout

POLICIES=("joint","blend","reader","detail","coherence","fluency")


def expected_pairs(logits,lengths):
    """Expected count of repeated adjacent pairs under independent soft slot marginals."""
    s=SoftReadout.from_logits(logits,lengths)
    ix=s.indices
    p=s.probability
    equal=((ix[:,:,None,:,None]==ix[:,None,:,None,:])*
           (p[:,:,None,:,None]*p[:,None,:,None,:])).sum((-1,-2))
    equal*=s.content[:,:,None]&s.content[:,None,:]
    return (equal[:,:-1,:-1]*equal[:,1:,1:]).triu(1).sum((1,2))


def objectives(features,modes):
    out={}
    for mode in modes:
        if mode in ("coherence","fluency","joint","structure"):
            out[mode]=score(features,mode)
        elif mode=="reader":
            out[mode]=score(features,"structure")+features["preference"]
        elif mode=="clarity":
            out[mode]=(score(features,"joint")+.10*features["syntax"]
                       +.92*features["confidence"]-.45*features["pair_repeat"])
        elif mode=="masked":
            from consistency import masked_score
            out[mode]=masked_score(features)
        elif mode=="blend":
            out[mode]=score(features,"joint")+.70*features["preference"]
        elif mode=="detail":
            # Encourage a new event without abandoning the opening or repeating long strings.
            out[mode]=(score(features,"joint")+.60*features["preference"]
                       +.15*features["order"]+.10*features["syntax"]-.52*features["pair_repeat"])
        else:
            raise ValueError(f"Unknown selection policy {mode}")
    return out


def shortlist(scores,rows,draws):
    if draws<1 or rows<1:
        raise ValueError("At least one candidate is required.")
    indices={"single":[0]*rows}
    for key,vector in scores.items():
        if not torch.isfinite(vector).all():
            raise ValueError("Selection requires finite scores.")
        values=vector.view(rows,draws)
        for k in sorted({4,8,16,32,draws}):
            if k<=draws:
                indices[f"{key}{k}"]=values[:,:k].argmax(-1).tolist()
    return indices


@torch.inference_mode()
def run_batch(pipe,reader,prompts,*,method,seed,offset,draws,weight,selection,
              modes=None,ablation=False,audit=False):
    """Read only prompts, model objects and scalar settings. No text is fed back after selection."""
    if modes is None:
        modes=POLICIES if reader is not None else ("joint","coherence","fluency")
        from events import PLANS
        if method in PLANS:
            modes=(*modes,"clarity")
        if getattr(pipe,"prediction_head",None) is not None:
            modes=(*modes,"masked")
    if draws>1 and selection not in modes:
        raise ValueError("Selection rule missing from the requested modes.")
    projection=project(pipe,prompts,method,seed,offset,draws,ablation)
    x,lens=projection.prompt_ids,projection.lengths
    logits=projection.logits(weight)
    def rank(values,rules):
        if draws==1:
            return {}
        f=score_features(x,values,lens,pipe.judge,pipe.electra)
        if any(m in rules for m in ("blend","detail","reader")):
            if reader is None:
                raise ValueError("A trained reader is required for this rule.")
            f["preference"]=reader.from_logits(x,values,lens)
        if "clarity" in rules:
            if projection.confidence is None:
                raise ValueError("The clarity selector requires a sentence schedule.")
            f["confidence"]=projection.confidence
        if "masked" in rules:
            from consistency import support
            f["context_support"]=support(pipe.encoder,pipe.prediction_head,x,values,lens)
        if any(m in rules for m in ("detail","clarity","masked")):
            f["pair_repeat"]=expected_pairs(values,lens)
        return objectives(f,rules)

    scores=rank(logits,modes)
    picks=shortlist(scores,len(prompts),draws)
    chosen=selection+str(draws) if draws>1 else "single"
    picks["selected"]=picks[chosen]
    changes={}
    if ablation and draws>1:
        paths={"no_flow":projection.without_flow.float().add(projection.support,alpha=weight),
               "no_support":projection.decoder}
        for key,values in paths.items():
            alt=rank(values,(selection,))
            winners=shortlist(alt,len(prompts),draws)[chosen]
            changes[key]={"values":values,"winners":winners,"scores":alt[selection].view(-1,draws).tolist()}
    # No token readout above this line. Diagnostic competitors and alternate heads are
    # materialized only after all rankings and candidate identities are immutable.
    sizes=lens.sum(-1).tolist()
    decoded=logits.argmax(-1)
    ids=decoded.tolist()
    if ablation:
        for data in changes.values():
            data["tokens"]=data.pop("values").argmax(-1).tolist()
        index=torch.tensor([i*draws+j for i,j in enumerate(picks["selected"])],device=x.device)
        raw=projection.decoder[index]
        support=projection.support[index]
        start=projection.without_flow[index]
        # Diagnostic applies the full cosine projection even for ambiguous slots whose
        # confidence multiplier was zero. It cannot change the selected story.
        table=pipe.encoder.get_input_embeddings().weight
        cosine=normalize(projection.vectors[index].float(),dim=-1) @ normalize(table.float(),dim=-1).T
        stats={"selected":decoded[index],"no_support":raw.argmax(-1),
               "no_flow":start.float().add(support,alpha=weight).argmax(-1),
               "unadjusted_prior":start.argmax(-1),"nearest":cosine.argmax(-1)}
        active=torch.arange(raw.shape[1],device=x.device)[None,:]<lens[index].sum(-1,keepdim=True)
        counts={k:(((v!=stats["selected"])&active).sum(-1)).tolist() for k,v in stats.items()}
        counts["raw_flow_effect"]=((stats["unadjusted_prior"]!=stats["no_support"])&active).sum(-1).tolist()
        cos_sum=(cosine.amax(-1)*active).sum(-1).tolist()
        diagnostics={k:v.tolist() for k,v in stats.items() if k!="selected"}
    results=[]
    for i,p in enumerate(prompts):
        a=i*draws
        ix={k:v[i] for k,v in picks.items()}
        needed=range(draws) if audit else set(ix.values())
        candidates={j:text_from_ids(pipe.tok,ids[a+j],sizes[a+j]) for j in needed}
        row=dict(prompt=p,indices=ix)
        row.update({key:candidates[j] for key,j in ix.items()})
        if ablation:
            n=sizes[a+ix["selected"]]
            row.update({k:text_from_ids(pipe.tok,values[i],n) for k,values in diagnostics.items()})
            row["slot_counts"]=dict(active=n,cosine_sum=cos_sum[i],**{k:v[i] for k,v in counts.items()})
            row["reselected"]={}
            for key,data in changes.items():
                j=data["winners"][i]
                texts=[text_from_ids(pipe.tok,data["tokens"][a+q],sizes[a+q]) for q in range(draws)]
                assert texts[ix["selected"]]==row[key]
                row["rerank_"+key]=texts[j]
                row["reselected"][key]=dict(index=j,scores=data["scores"][i],candidates=texts)
        if audit:
            row.update(candidates=[candidates[j] for j in range(draws)],
                       objectives={k:values[a:a+draws].tolist() for k,values in scores.items()},
                       plans=lens[a:a+draws].tolist())
        results.append(row)
    return results
