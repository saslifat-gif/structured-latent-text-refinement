"""Reference-free selection over model states. Only the selected candidate is returned.

A trained coherence classifier sees a prompt and a *soft* suffix. A separate,
frozen ELECTRA model checks for contextually unlikely words. Neither can propose
or replace words. GPT-2, MiniLM, references and retrieval systems are absent here.
"""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F
from transformers import BertModel, ElectraForPreTraining

from continuous import BERT, REV, SEP, SEQ, autocast, layout

ELECTRA = "google/electra-base-discriminator"
ELECTRA_REV = "1ae76a97c7e84a4e640876a07453fccd636f0667"


def sequence_inputs(word_table, x, suffix, span, separator=True):
    keep = x.ne(0) if separator else x.ne(0) & x.ne(SEP)
    attention = torch.cat((keep,span),1)
    segments = torch.cat((torch.zeros_like(x),span.long()),1) if separator else torch.zeros_like(attention,dtype=torch.long)
    return dict(inputs_embeds=torch.cat((word_table(x),suffix),1),
                attention_mask=attention.long(),
                token_type_ids=segments,
                position_ids=(attention.long().cumsum(-1)-1).clamp_min(0))


def corrupt(x,y,lens,word_table,kind):
    """Training-only negatives. Preserve plausible boundaries and length cues."""
    b,width = y.shape
    pos = torch.arange(width,device=y.device)[None]
    size = lens.sum(-1,keepdim=True)
    # Half the unrelated prompts are selected from similar prompts in this batch.
    pool = word_table(x)
    avg = (pool*x.gt(103).unsqueeze(-1)).sum(1)/x.gt(103).sum(1,keepdim=True).clamp_min(1)
    normed = F.normalize(avg-avg.mean(0),dim=-1)
    sim = normed @ normed.T
    sim.fill_diagonal_(-1e4)
    near = sim.argmax(1)
    other = torch.where(torch.rand(b,device=y.device)<.50,near,torch.arange(b,device=y.device).roll(1))
    negatives = x[other]
    # Replace the final sentence with a different ending. Keep exactly one terminal SEP.
    offset = lens[:,:2].sum(1,keepdim=True)
    offset2 = offset[other]
    splice = torch.where(pos<offset,y,y[other].gather(1,(pos-offset+offset2).clamp(0,width-1)))
    splice_size = offset+lens[other,-1:]
    splice = splice.masked_fill(pos>splice_size,0)
    over = (splice_size>=width).squeeze(1)
    kind = torch.where((kind==2)&over,1,kind)
    new_x = torch.where((kind==1)[:,None],negatives,x)
    new_y = torch.where((kind==2)[:,None],splice,y)
    # Transpose two neighboring sentences without shuffling within a sentence.
    last = torch.rand((b,1),device=y.device)<.5
    start = torch.where(last,lens[:,:1],0)
    mid = torch.where(last,offset,lens[:,:1])
    end = torch.where(last,size,offset)
    idx = torch.where((pos>=start)&(pos<end),torch.where(pos<start+end-mid,pos+mid-start,pos-end+mid),pos)
    new_y = torch.where((kind==3)[:,None],y.gather(1,idx),new_y)
    # Corrupt a word or two in the middle. No padding, SEP, or punctuation sentinels added.
    u = torch.rand(y.shape,device=y.device).masked_fill((pos>=size)|y.lt(1020),2.)
    touched = (u<.06)|(u==u.min(1,keepdim=True).values)
    randpos = (torch.rand(y.shape,device=y.device)*size[other]).long()
    donor = y[other].gather(1,randpos)
    neighbor = y.gather(1,(pos-1).clamp_min(0).expand_as(y))
    replacements = torch.where((torch.rand_like(u)<.45)&(neighbor>=1020),neighbor,donor)
    new_y = torch.where((kind==4)[:,None]&touched&(u<2),replacements,new_y)
    return new_x,new_y,kind


class StoryJudge(nn.Module):
    """Class 0 is authentic, 1 wrong prompt, 2 wrong ending, 3 reordering, 4 broken words."""
    def __init__(self, bert=None):
        super().__init__()
        self.bert = bert if bert is not None else BertModel.from_pretrained(BERT,revision=REV)
        self.bert.get_input_embeddings().requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(.1),nn.Linear(768,5))

    def forward(self, x, suffix, span):
        inp = sequence_inputs(self.bert.get_input_embeddings(),x,suffix,span)
        return self.head(self.bert(**inp).last_hidden_state[:,0]).float()

    def examples(self, x, y, lengths):
        table = self.bert.get_input_embeddings()
        kind = torch.randint(0,8,(len(x),),device=x.device).sub(3).clamp_min(0)
        a,b,k = corrupt(x,y,lengths,table,kind)
        return a,b,k

    def objective(self,x,y,lengths):
        table = self.bert.get_input_embeddings()
        a,b,k = self.examples(x,y,lengths)
        raw = table(b)
        mix = .3*torch.rand((*y.shape,1),device=x.device)**4
        suffix = torch.lerp(raw,table(b.roll(1,0)),mix*b.gt(103).unsqueeze(-1))
        logits = self(a,suffix,b.ne(0))
        loss = F.cross_entropy(logits,k)
        return loss, torch.stack((loss.detach(),(logits.detach().argmax(-1)==k).float().mean()))


@dataclass
class SoftReadout:
    indices: torch.Tensor
    probability: torch.Tensor
    content: torch.Tensor
    stop: torch.Tensor
    lengths: torch.Tensor

    @classmethod
    def from_logits(cls, logits, lengths):
        # A soft projection into either evaluator's embedding basis, no discrete text pass.
        v,ix = logits.topk(8,-1)
        content,sep,_ = layout(lengths,SEQ)
        return cls(ix,(v.float()/.4).softmax(-1),content,sep,lengths)

    def embed(self, table):
        mixture = (self.probability.unsqueeze(-1)*table(self.indices)).sum(-2)
        return torch.where(self.content.unsqueeze(-1),mixture,table(self.stop.long()*SEP))

    def matching_mass(self, wanted):
        return ((self.indices==wanted)*self.probability).sum(-1)

    def hand_checks(self,x):
        # Expected agreement of two independent draws from the two slots' posteriors.
        c = self.content
        p = self.probability
        ix = self.indices
        repeated = ((ix[:,:,None,:,None] == ix[:,None,:,None,:])*
                    (p[:,:,None,:,None]*p[:,None,:,None,:])).sum((-1,-2))
        repeated *= c[:,:,None]&c[:,None,:]
        adjacent = repeated.diagonal(offset=1,dim1=1,dim2=2).sum(-1)
        triples = (repeated[:,:-2,:-2]*repeated[:,1:-1,1:-1]*repeated[:,2:,2:]).triu(1).sum((1,2))
        overlap = ((ix[:,:,None,:]==x[:,None,:,None])*p[:,:,None,:]).sum(-1)*c.unsqueeze(-1)
        copies = (overlap[:,:-3,:-3]*overlap[:,1:-2,1:-2]*
                  overlap[:,2:-1,2:-1]*overlap[:,3:,3:]).sum((1,2))
        # IDs for period, exclamation and question mark in the pinned uncased vocabulary.
        terminal = self.matching_mass(1012)+self.matching_mass(999)+self.matching_mass(1029)
        ends = self.lengths.cumsum(-1)-1
        bad_boundary = 3-terminal.gather(1,ends).sum(1)
        special = (((ix<999)*p).sum(-1)*c).sum(-1)
        return dict(adj=adjacent, repeat3=triples, copy4=copies, boundary=bad_boundary, special=special)


def electra_model(offline=False):
    return ElectraForPreTraining.from_pretrained(ELECTRA,revision=ELECTRA_REV,local_files_only=offline,
                                                weights_only=True).eval().requires_grad_(False)


def electra_stats(net, x, emb, content, stop):
    args = sequence_inputs(net.get_input_embeddings(),x,emb,content|stop,separator=False)
    logits = net(**args).logits[:,x.shape[1]:].float()
    real_nll = F.softplus(logits)*content
    count = content.sum(-1).clamp_min(1)
    return dict(odd_mean=real_nll.sum(-1)/count,
                odd_peak=real_nll.topk(3,dim=-1).values.mean(-1),
                odd_rate=(logits.sigmoid()*content).sum(-1)/count)


@torch.no_grad()
def score_features(x, logits, lengths, judge, electra):
    soft = SoftReadout.from_logits(logits,lengths)
    features = soft.hand_checks(x)
    with autocast(x.device):
        if judge is not None:
            h = judge(x,soft.embed(judge.bert.get_input_embeddings()),soft.content|soft.stop)
            odds = h[:,:1]-h[:,1:]
            features.update(real=h[:,0]-h[:,1:].logsumexp(1),match=odds[:,0],
                            consistent=odds[:,1],order=odds[:,2],syntax=odds[:,3])
        if electra is not None:
            features.update(electra_stats(electra,x,soft.embed(electra.get_input_embeddings()),
                                          soft.content, soft.stop))
    return features


def score(f,mode="joint"):
    """All scales fixed without looking at the 512 confirmation outcomes."""
    penalty = (2.7*f["adj"] + 1.6*f["repeat3"] + .85*f["copy4"] +
               1.4*f["boundary"] + 3.*f["special"])
    if mode=="structure":
        return -penalty
    result = -penalty
    if mode in ("joint","fluency"):
        result = result - 3.*f["odd_mean"] - .5*f["odd_peak"] - 2.*f["odd_rate"]
    if mode in ("joint","coherence"):
        result = result + .42*f["real"] + .22*f["match"] + .10*f["consistent"]
    return result
