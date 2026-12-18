"""A preference model for same-prompt human vs machine continuations.
Training uses only ROCStories training rows. This network returns one score per candidate.
"""
import torch
from torch import nn
from torch.nn import functional as F

from quality import sequence_inputs, SoftReadout
from continuous import autocast


class Reader(nn.Module):
    def __init__(self,bert):
        super().__init__()
        self.bert=bert
        self.bert.get_input_embeddings().requires_grad_(False)
        if self.bert.pooler is not None:
            self.bert.pooler.requires_grad_(False)
        self.head=nn.Sequential(nn.Dropout(.1), nn.Linear(768,1))

    def forward(self,x,embedding,active):
        args=sequence_inputs(self.bert.get_input_embeddings(),x,embedding,active)
        features=self.bert(**args).last_hidden_state[:,0]
        return self.head(features).float().squeeze(-1)

    def compare(self,x,positive,negative,jitter=False):
        table=self.bert.get_input_embeddings()
        y=torch.cat((positive,negative))
        vec=table(y)
        if jitter:
            # Identical noise for both classes. No discriminator cue from the posterior temperature.
            noise=.2*torch.rand((*y.shape,1),device=x.device)**4
            vec=torch.lerp(vec,table(y.roll(1,0)),noise*y.gt(103).unsqueeze(-1))
        plus,minus=self(x.repeat(2,1),vec,y.ne(0)).chunk(2)
        gap=plus-minus
        loss=F.softplus(-gap).mean()+.25*(F.softplus(-plus).mean()+F.softplus(minus).mean())
        return loss,torch.stack((loss.detach(),(gap.detach()>0).float().mean(),gap.detach().mean()))

    def from_logits(self,x,logits,lengths):
        soft=SoftReadout.from_logits(logits,lengths)
        with autocast(x.device):
            return self(x,soft.embed(self.bert.get_input_embeddings()),soft.content|soft.stop)
