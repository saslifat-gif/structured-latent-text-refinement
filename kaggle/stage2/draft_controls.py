"""Answer-assisted controls only. Generation code never calls this module.

Same two-sentence prompts, paper-era 32-slot and optional 64-slot checkpoints.
Original benchmark word-drop corruption, not the training curriculum. For the
32-slot control we also run the local joint checkpoint with four flow steps.
Use deterministic argmax and the observed draft length to avoid padding artifacts.
"""
import argparse
import json
import sys
from pathlib import Path

from runtime import ROOT, MODEL_DIR, OUT, STAGE1, freeze, frozen, tokenizer, weights, decode

import torch
from huggingface_hub import hf_hub_download
from stage2_riemannian import DenoisingPrior, FlowNet, MetricNet, AuxTokenHead, natural_velocity

sys.path.insert(0, str(ROOT))
from benchmark_rocstories import corrupt_synthetic_draft, pack_prompt_suffix_inputs, fixed_suffix_reference

DRAFT_REPO = "lifatsastain/structured-latent-text-refinement"
DRAFT_REV = "dec3742437bd72097e8d007315779a84bfc061fb"
FLOW_PATH = MODEL_DIR/"stage2_conditional_flow_decoder_joint_best_rocstories_768.pt"


def load_control(drop, width):
    suffix = "_drop%02d"%drop if drop else ""
    path = hf_hub_download(DRAFT_REPO, f"draft_prior_rocstories_768{suffix}_best.pt",
                            revision=DRAFT_REV, local_files_only=True)
    ck = weights(path)
    assert ck["prompt_len"] == width and ck["max_seq_len"] == width*2
    assert ck["validation_drop_prob"] == drop/100
    prior = DenoisingPrior(ck["latent_dim"], ck["denoising_hidden_dim"],
                           ck["denoising_layers"], ck["denoising_heads"])
    prior.load_state_dict(ck["denoising_prior"])
    return freeze(prior), ck["draft_alpha"]


def load_joint(encoder, decoder):
    ck = weights(FLOW_PATH)
    assert ck["prompt_len"]==32 and ck["draft_prior_path"].endswith("_drop05_best.pt")
    encoder.load_state_dict({k.removeprefix("bert."):v for k,v in ck["encoder"].items()})
    decoder.load_state_dict(ck["decoder"])
    flow = FlowNet(768,ck["flow_hidden_dim"],ck["flow_depth"])
    metric = MetricNet(768,ck["metric_hidden_dim"],ck["metric_log_bound"])
    aux = AuxTokenHead(ck["flow_hidden_dim"])
    for net,key in ((flow,"flow_net"),(metric,"metric_net"),(aux,"aux_token_head")):
        net.load_state_dict({k.removeprefix("_orig_mod."):v for k,v in ck[key].items()})
        freeze(net)
    return flow,metric,aux,ck["aux_logit_fusion_beta"],ck["flow_refine_scale"]


def logits(decoder, prefix, z):
    h = decoder.bert(inputs_embeds=decoder.project_up(torch.cat((prefix,z),1))).last_hidden_state
    return decoder.to_logits(h[:,prefix.shape[1]:])


@torch.inference_mode()
def assisted(rows,tok,width,drop,stage1,original_flow=False):
    encoder,decoder = frozen(stage1,slots=width)
    prior,alpha = load_control(drop,width)
    if original_flow:
        flow,metric,aux,beta,strength = load_joint(encoder,decoder)
    noise = torch.Generator().manual_seed(72)
    name = f"draft{drop:02}_w{width}" + ("_joint" if original_flow else "")
    for i in range(0,len(rows),16):
        group = rows[i:i+16]
        prompts = [row["prompt"] for row in group]
        ref = [fixed_suffix_reference(row,tok,width) for row in group]
        drafts = [corrupt_synthetic_draft(text,42+i+j,drop/100) if drop else text
                  for j,text in enumerate(ref)]
        pack = pack_prompt_suffix_inputs(tok,prompts,drafts,width,width)
        ids,mask = pack["input_ids"],pack["attention_mask"]
        n = mask[:,width:].sum(1)
        x,attn = ids[:,:width],mask[:,:width]
        raw_prefix = decoder.compress(encoder(x,attention_mask=attn).last_hidden_state)
        c = raw_prefix*attn.unsqueeze(-1)
        z = decoder.compress(encoder(ids,attention_mask=mask).last_hidden_state)[:,width:]
        pos = torch.arange(width,width*2,dtype=torch.float32)[None].expand(len(group),-1)/(width*2-1)
        start = alpha*z+(1-alpha**2)**.5*(torch.randn(z.shape,generator=noise)*.28-.003)
        estimate = prior(start,c,z.new_full((len(group),),alpha),pos)
        if original_flow:
            for step in range(4):
                v,_ = natural_velocity(flow,metric,estimate,pos.new_full(pos.shape,step/4),c,pos)
                estimate = estimate+strength*v/4
            estimate = (estimate-estimate.mean())*(.28/estimate.std().clamp_min(1e-6))-.003
            _, h = flow(estimate,torch.ones_like(pos),raw_prefix,pos,return_hidden=True)
            y = (logits(decoder,raw_prefix,estimate)+beta*aux(h)).argmax(-1)
        else:
            y = logits(decoder,c,estimate).argmax(-1)
        for row,draft,prediction,cap in zip(group,drafts,y,n):
            row[name+"_input"] = draft
            row[name] = decode(tok,prediction,cap)
    print(name,len(rows),rows[0][name],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=OUT/"gaussian/output/samples-1500.json")
    parser.add_argument("--out",type=Path,default=OUT/"controls.json")
    parser.add_argument("--stage1-64",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = [dict(prompt=r["prompt"],reference=r["reference"]) for r in json.loads(args.source.read_text())]
    tok = tokenizer()
    assisted(rows,tok,32,5,STAGE1)
    assisted(rows,tok,32,5,STAGE1,True)
    if args.stage1_64:
        for drop in (0,3):
            assisted(rows,tok,64,drop,args.stage1_64)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
