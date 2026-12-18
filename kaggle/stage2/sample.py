"""Offline draft-free inference. The entry point takes only a prompt, seed and sampling settings."""
import argparse
import json
import time
from pathlib import Path

from runtime import OUT, STAGE1, decode, freeze, frozen, tokenizer, weights

import torch
from transformers import BertForMaskedLM
from continuous import EmbeddingPrior, LocalFlow, encode_prompt, encode_state, decode_logits
from prior import ConditionalPrior
from stories import prompt_ids


class Generator:
    def __init__(self, kind="embedding", device="cpu", checkpoint=None, stage1=STAGE1):
        self.device = torch.device(device)
        self.kind = kind
        self.tok = tokenizer()
        self.encoder,self.decoder = frozen(stage1,self.device)
        self.bridge = LocalFlow()
        self.prior = None
        if kind == "embedding":
            saved = weights(checkpoint or OUT/"embedding/output/continuous.pt")
            self.prior = EmbeddingPrior(BertForMaskedLM(self.encoder.config))
            self.prior.load_state_dict(saved["prior"])
            self.bridge.load_state_dict(saved["flow"])
        else:
            if kind not in ("gaussian","conditional"):
                raise ValueError(kind)
            path = "pilot.pt" if kind == "gaussian" else "conditional.pt"
            saved = weights(checkpoint or OUT/kind/"output"/path)
            assert saved["step"]==1500
            self.bridge.flow.load_state_dict(saved["flow"])
            self.bridge.metric.load_state_dict(saved["metric"])
            if kind == "conditional":
                self.prior = ConditionalPrior()
                self.prior.load_state_dict(saved["prior"])
        if self.prior is not None:
            freeze(self.prior,self.device)
        freeze(self.bridge,self.device)

    @torch.inference_mode()
    def sample(self, prompts, seed=72, steps=None, temperature=None, guidance=1.25, strength=1.):
        if not prompts or not all(p.strip() for p in prompts):
            raise ValueError("Please give a story opening.")
        x = prompt_ids(self.tok,prompts).to(self.device)
        c = encode_prompt(x,self.encoder,self.decoder)
        caps = [None]*len(x)
        if self.kind == "embedding":
            emb,lens = self.prior.sample(x,seed=seed,steps=steps or 18,guidance=guidance,
                                         temperature=.86 if temperature is None else temperature)
            z = encode_state(x,emb,lens,self.encoder,self.decoder)
            z = self.bridge(c,z,strength=strength)
            caps = lens.sum(-1).tolist()
        else:
            rng = torch.Generator(device=self.device).manual_seed(seed)
            eps = torch.randn((len(x),32,768),device=self.device,generator=rng)
            tau = 1. if temperature is None else temperature
            z = self.prior.sample(c,eps,tau) if self.prior else eps*(.28*tau)
            z = self.bridge(c,z,strength=strength,steps=steps or 8)
        out = decode_logits(c,z,self.decoder).argmax(-1)
        return [decode(self.tok,row,n) for row,n in zip(out,caps)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="+", help="Quote each story opening as one argument.")
    parser.add_argument("--model",choices=("gaussian","conditional","embedding"),default="embedding")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--seed",type=int,default=72)
    parser.add_argument("--steps",type=int)
    parser.add_argument("--temperature",type=float)
    parser.add_argument("--guidance",type=float,default=1.25)
    parser.add_argument("--flow-strength",type=float,default=1.)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--stage1",type=Path,default=STAGE1)
    args = parser.parse_args()
    if args.temperature is not None and not .05 <= args.temperature <= 3:
        parser.error("Temperature must lie between 0.05 and 3.")
    if args.steps is not None and not 1 <= args.steps <= 31:
        parser.error("Steps must lie between 1 and 31.")
    torch.set_num_threads(4)
    generator = Generator(args.model,args.device,args.checkpoint,args.stage1)
    start = time.monotonic()
    continuations = generator.sample(args.prompt,args.seed,args.steps,args.temperature,
                                     args.guidance,args.flow_strength)
    seconds = time.monotonic()-start
    print(json.dumps({"model":args.model,"seed":args.seed,"inference_seconds":seconds,
                      "stories":[dict(prompt=p,generated=g) for p,g in zip(args.prompt,continuations)]},
                     indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
