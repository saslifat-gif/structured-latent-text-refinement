"""Frozen BERT masked pseudo-likelihood on a soft readout. No word is rewritten."""
import torch
from transformers import BertForMaskedLM
from continuous import BERT,REV,MASK,autocast
from quality import SoftReadout,sequence_inputs,score


def prediction_head(encoder,offline=False):
    original=BertForMaskedLM.from_pretrained(BERT,revision=REV,local_files_only=offline)
    # BERT's pretrained token prediction head reads the original frozen encoder features.
    # The pooler is unused. Share the complete vocabulary with the frozen encoder.
    device=next(encoder.parameters()).device
    table=encoder.get_input_embeddings().weight
    assert torch.equal(original.get_input_embeddings().weight,table.cpu())
    head=original.cls.eval().requires_grad_(False)
    head.predictions.decoder.weight=table
    return head.to(device)


@torch.inference_mode()
def support(encoder,head,x,logits,lengths,groups=5):
    """Hide each active position once. Score the top-eight probability distribution in place."""
    if not 2<=groups<=10:
        raise ValueError("Choose between two and ten mask groups.")
    s=SoftReadout.from_logits(logits,lengths)
    table=encoder.get_input_embeddings()
    word=s.embed(table)
    mask=table.weight[MASK]
    pos=torch.arange(word.shape[1],device=x.device)[None,:]
    ll=torch.zeros_like(s.content,dtype=torch.float32)
    for group in range(groups):
        hidden=s.content&(pos%groups==group)
        embedded=torch.where(hidden.unsqueeze(-1),mask,word)
        inputs=sequence_inputs(table,x,embedded,s.content|s.stop)
        with autocast(x.device):
            h=encoder(**inputs).last_hidden_state[:,x.shape[1]:]
            z=head(h[hidden])
        logp=z.float().log_softmax(-1).gather(1,s.indices[hidden])
        ll[hidden]=(s.probability[hidden]*logp).sum(-1)
    average=ll.sum(-1)/s.content.sum(-1).clamp_min(1)
    worst=ll.topk(4,largest=False).values.mean(-1)
    return .80*average+.20*worst


def masked_score(features):
    return score(features,"joint")+1.10*features["context_support"]-.52*features["pair_repeat"]
