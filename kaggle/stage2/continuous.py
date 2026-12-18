"""A prompt-only prior in continuous BERT embedding space, then a local metric flow.

The prior never receives a draft. During inference no token IDs for generated words
are selected, passed to another model or used to re-tokenize a continuation. The
denoising state is a convex mixture of vectors, including a small posterior floor.
Top-k indexes address the embedding table. Only the final decoder produces text.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F
from transformers import BertForMaskedLM

from stage2_riemannian import FlowNet, MetricNet, natural_velocity

BERT = "google-bert/bert-base-uncased"
REV = "86b5e0934494bd15c9632b12f734a8a67f723594"
SEP, MASK, SEQ = 102, 103, 32


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def layout(lengths, width):
    """Compute attention span and sentence position codes. No words or punctuation are set."""
    idx = torch.arange(width, device=lengths.device)[None, :, None]
    end = lengths.cumsum(-1)[:, None, :]
    begin = end - lengths[:, None, :]
    codes = torch.arange(3, device=lengths.device) * 3 + 1
    pos = codes + (idx > begin).long() + (idx == end-1).long()
    marking = torch.where((idx >= begin) & (idx < end), pos, 0).sum(-1)
    size = lengths.sum(-1, keepdim=True)
    return idx[..., 0] < size, idx[..., 0] == size, marking


def length_grid():
    axis = torch.arange(5, 15)
    choices = torch.cartesian_prod(axis, axis, axis)
    return choices[(choices.sum(1) <= 31) & (choices.sum(1) >= 20)]


class EmbeddingPrior(nn.Module):
    def __init__(self, bert=None):
        super().__init__()
        self.net = bert if bert is not None else BertForMaskedLM.from_pretrained(BERT, revision=REV)
        self.net.get_input_embeddings().requires_grad_(False)  # shared coordinates with frozen Stage 1
        self.style = nn.Embedding(10, 768, padding_idx=0)
        nn.init.normal_(self.style.weight, std=.003)
        nn.init.zeros_(self.style.weight[0])
        self.lengths = nn.Sequential(nn.LayerNorm(768), nn.Linear(768,192), nn.GELU(),
                                     nn.Dropout(.15), nn.Linear(192,3*23))
        self.register_buffer("grid", length_grid(), persistent=False)

    def embed(self, x):
        return self.net.get_input_embeddings()(x)

    def length_scores(self, x):
        # Encoded independently of the suffix and its attention mask, also during training.
        p = self.embed(x)
        features = (p*x.ne(0).unsqueeze(-1)).sum(1) / x.ne(0).sum(1, keepdim=True)
        return self.lengths(features).reshape(len(x), 3, 23)

    def choose_lengths(self, x, quantile):
        scores = self.length_scores(x).float()
        weights = sum(scores[:, j, self.grid[:, j]] for j in range(3))
        choice = (weights.softmax(-1).cumsum(-1) < quantile).sum(-1)
        return self.grid[choice.clamp_max(len(self.grid)-1)]

    def features(self, x, state, active, marking):
        attn = torch.cat((x.ne(0), active), 1)
        emb = torch.cat((self.embed(x), state+self.style(marking)), 1)
        positions = (attn.long().cumsum(1)-1).clamp_min(0)
        # Training and inference both use a packed two-segment context.
        segments = torch.cat((torch.zeros_like(x), torch.ones_like(marking)), 1)
        r = self.net.bert(inputs_embeds=emb, attention_mask=attn.long(),
                          position_ids=positions, token_type_ids=segments)
        return r.last_hidden_state[:, x.size(1):]

    def objective(self, x, y, lengths):
        b, width = y.shape
        device = y.device
        content, sep, code = layout(lengths, width)
        u = torch.rand((b,1), device=device)
        rates = torch.where(u < .10, 1., (u-.1)/.9).clamp_min(.05)
        scores = torch.rand(y.shape, device=device)
        # At least one active masked word per training story.
        first = scores.masked_fill(~content, 2.).min(-1, keepdim=True).values
        hidden = (scores <= torch.maximum(rates, first)) & content
        emb = self.embed(y)
        other = self.embed(y.roll(1,0))
        jitter = .13*torch.rand((b,width,1), device=device)**2
        visible = emb + jitter*(other-emb)
        mask_state = self.embed(torch.full_like(y,MASK))
        state = torch.where(hidden.unsqueeze(2), mask_state, visible)
        # Classifier-free context dropout. The separate length head always sees the real prompt.
        blank = torch.rand((b,1), device=device) < .12
        x_in = x.masked_fill(blank & x.ne(101) & x.ne(SEP), 0)
        code = code.masked_fill(torch.rand((b,1),device=device) < .10, 0)
        h = self.features(x_in, state, content|sep, code)
        logits = self.net.cls(h[hidden])
        losses = F.cross_entropy(logits.float(), y[hidden], reduction="none")
        counts = hidden.sum(-1, keepdim=True).expand_as(y)[hidden]
        mlm = (losses/counts).sum()/b
        lens = F.cross_entropy(self.length_scores(x).float().flatten(0,1), lengths.flatten())
        return mlm+.10*lens, torch.stack((mlm.detach(), lens.detach()))

    @torch.no_grad()
    def sample(self, x, seed=72, steps=18, temperature=.86, guidance=1.25,
               relaxation=.18, layout_signal=True, use_length=True, noise=None):
        """Generate 32 continuous vectors. This function accepts no story ending or target mask."""
        assert not self.training and 1 <= steps <= 31 and relaxation > 0
        device, b, k = x.device, len(x), 48
        generator = torch.Generator(device=device).manual_seed(seed)
        if noise is None:
            noise = torch.rand((b, SEQ, k+2), generator=generator, device=device)
        assert noise.shape == (b, SEQ, k+2)
        lengths = self.choose_lengths(x, noise[:, 0, -1:])
        if not use_length:
            lengths = torch.tensor([9,9,9], device=device).expand(b, -1)
        content, sep, code = layout(lengths, SEQ)
        if not layout_signal:
            code = torch.zeros_like(code)
        state = self.embed(torch.where(content, MASK, torch.where(sep, SEP, 0)))
        gumbel = -torch.log(-torch.log(noise[:, :, :k].clamp(1e-6, 1-1e-6)))
        uncond = x.masked_fill(x.ne(101) & x.ne(SEP), 0)
        remaining = content.clone()
        n = content.sum(-1, keepdim=True)
        for i in range(steps):
            with autocast(device):
                if guidance != 1.:
                    z = self.features(torch.cat((x,uncond)), state.repeat(2,1,1),
                                      (content|sep).repeat(2,1), code.repeat(2,1))
                    cond, base = self.net.cls(z).chunk(2)
                    scores = torch.lerp(base, cond, guidance)
                else:
                    scores = self.net.cls(self.features(x, state, content|sep, code))
            # Limited vocabulary support for a smooth posterior. No hard word commitment.
            scores[..., :999] = -1e4
            values, indices = scores.topk(k, dim=-1)
            values = values.float()
            post = (values/temperature).softmax(-1)
            draw = ((values/temperature + gumbel)/relaxation).softmax(-1)
            weights = .96*draw + .04*post
            proposal = (weights.unsqueeze(-1)*self.embed(indices)).sum(-2)
            confidence = (weights*post).sum(-1).clamp_min(1e-8).log()
            confidence = confidence + .25*noise[:, :, -2]
            # Advance many positions as a group, with the same noise under a shuffled prompt.
            needed = (n*(i+1)+steps-1)//steps - (content & ~remaining).sum(-1,keepdim=True)
            rank = confidence.masked_fill(~remaining, -1e9).argsort(descending=True).argsort()
            accept = (rank < needed) & remaining
            state = torch.where(accept.unsqueeze(2), proposal, state)
            remaining = remaining & ~accept
        assert not remaining.any()
        return state, lengths


def encode_prompt(x, encoder, decoder):
    return decoder.compress(encoder(input_ids=x, attention_mask=x.ne(0).long()).last_hidden_state
                            ) * x.ne(0).unsqueeze(-1)


def encode_state(x, embedding, lengths, encoder, decoder):
    content, sep, _ = layout(lengths, SEQ)
    mask = torch.cat((x.ne(0), content | sep), dim=1)
    vectors = torch.cat((encoder.get_input_embeddings()(x), embedding), dim=1)
    h = encoder(inputs_embeds=vectors, attention_mask=mask.long()).last_hidden_state
    return decoder.compress(h[:, SEQ:])


def decode_logits(c, z, decoder):
    # Same as ParallelDecoder.decode_from_latent, skipping the unused prompt output projection.
    h = decoder.bert(inputs_embeds=decoder.project_up(torch.cat((c,z),1))).last_hidden_state
    return decoder.to_logits(h[:, SEQ:])


class LocalFlow(nn.Module):
    """Small covector updates via the unchanged FlowNet, MetricNet and natural velocity."""
    def __init__(self):
        super().__init__()
        self.flow = FlowNet(768, hidden_dim=256, depth=3)
        self.metric = MetricNet(768, hidden_dim=192)

    def velocity(self, c, z, t):
        pos = torch.linspace(0,1,SEQ,device=z.device)[None].expand(len(c),-1)
        return natural_velocity(self.flow, self.metric, z, t.expand_as(pos), c, pos)

    def forward(self, c, z, strength=1., steps=2):
        for i in range(steps):
            v, _ = self.velocity(c,z,z.new_full((len(c),1),i/steps))
            z = z + strength*v/steps
        return z

    def objective(self, x, y, lengths, encoder, decoder):
        with torch.no_grad():
            content, sep, _ = layout(lengths,SEQ)
            word = encoder.get_input_embeddings()
            clean = word(y)
            mix = torch.rand((*y.shape,1),device=x.device)**4 * .42 * content.unsqueeze(2)
            emb = clean + mix*(word(y.roll(1,0))-clean)
            c = encode_prompt(x,encoder,decoder).float()
            end = encode_state(x,clean,lengths,encoder,decoder).float()
            start = encode_state(x,emb,lengths,encoder,decoder).float()
        t = torch.rand((len(x),1),device=x.device)
        z = torch.lerp(start,end,t.unsqueeze(-1))
        v,g = self.velocity(c,z,t)
        weight = torch.where(content|sep,1.,.05)
        fm = (((v.float()-(end-start))*g.float().detach()).square().mean(-1)*weight).sum()/weight.sum()
        pred = z + (1-t[:,:,None])*v
        logits = decode_logits(c,pred,decoder)
        ce = F.cross_entropy(logits.float().flatten(0,1), y.flatten(), ignore_index=0)
        return fm + .012*ce + .001*g.float().log().square().mean(), torch.stack((fm.detach(),ce.detach()))
