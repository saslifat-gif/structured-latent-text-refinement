"""Bidirectional scoring of one aligned block with fixed public model weights.

The suffix is a 32-slot *soft* tensor. A read-only opening cache cannot
see it. All active suffix slots see all other active slots in the same pass.
The local Transformers implementation receives explicit attention matrices.
No Python source or chat templates from the model repository are executed.
"""
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import re

MODEL = "dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1"
REV = "60f77bba67ba94231c16f5fb29bc66c500b038f1"
FILES = {
    "config.json": "02494589af3c9284b381929c576e5865c8f026b5bfed4b9a08d1b38bd4b8623e",
    "tokenizer.json": "6d55810de1daf81d1d1259355b4b85810385022ab745be68029295935a4eacf0",
    "model.safetensors": "42c1388b9953fd6da4b2c7eef89283c24b084b6331d6a76b4447ee839525bb31",
}
WIDTH = 32
MASK = 151669
EOS = 151645


def paths(download=False):
    if not Path("/content").is_dir():
        raise RuntimeError("Use a hosted Colab CPU runtime")
    from huggingface_hub import hf_hub_download
    result = {}
    for name, sha in FILES.items():
        path = Path(hf_hub_download(MODEL, name, revision=REV, token=False, local_files_only=not download))
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("Wrong public model file: " + name)
        result[name] = path
    return result


def vocabulary(bert, qwen):
    """Pairs of indices with the same spelling after uncasing.

    Categories are output-initial, sentence-initial after a space and
    noninitial. Punctuation is handled separately by the length layout.
    A name or ordinary word can have two possible casings internally.
    """
    lookup = [[], [], []]
    for word, b in sorted(bert.items(), key=lambda item: item[1]):
        if not re.fullmatch("[a-z]+", word) or (len(word) == 1 and word not in ("a", "i")):
            continue
        capital = word.capitalize()
        for j, key in enumerate((capital, "Ġ" + capital)):
            if key in qwen:
                lookup[j].append((b, qwen[key]))
        for key in ("Ġ" + word, "Ġ" + capital):
            if key in qwen and (word != "i" or key == "ĠI"):
                lookup[2].append((b, qwen[key]))
    return lookup


def instruction(opening, prefill=False):
    if not opening.strip() or "<|" in opening or "|>" in opening:
        raise ValueError("Expected a plain story opening")
    if prefill:
        return ("<|im_start|>user\nWrite a realistic five-sentence story in simple English. "
                "Use short sentences and give the story a clear ending. "
                "Write just the story.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                + opening.strip())
    return ("<|im_start|>user\nFinish the following story with three short sentences. "
            "Continue the action and give it a clear ending. Write only the continuation in simple English.\n\n"
            + opening.strip() + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


@dataclass
class Prefix:
    keys: object
    length: int
    batch: int


class Block:
    def __init__(self, bert):
        files = paths()
        import torch
        from tokenizers import Tokenizer
        from safetensors import safe_open
        from transformers import Qwen3Config, Qwen3Model
        self.tok = Tokenizer.from_file(str(files["tokenizer.json"]))
        assert self.tok.token_to_id("<|mask|>") == MASK and self.tok.token_to_id("<|im_end|>") == EOS
        self.period = self.tok.token_to_id(".")
        assert bert["."] == 1012
        lookup = vocabulary(bert, self.tok.get_vocab())
        assert min(map(len, lookup)) > 1000
        self.vocab = [torch.tensor(v, dtype=torch.long).T.contiguous() for v in lookup]
        data = json.loads(files["config.json"].read_text())
        for k in ("auto_map", "model_type", "architectures", "dtype"):
            data.pop(k)
        config = Qwen3Config(**data)
        config._attn_implementation = "sdpa"
        assert config.num_hidden_layers == 28 and set(config.layer_types) == {"full_attention"}
        # Keep large embedding tables in their native dtype until lookup.
        with safe_open(files["model.safetensors"], framework="pt", device="cpu") as f:
            with torch.device("meta"):
                model = Qwen3Model(config)
            params = {}
            for k in model.state_dict():
                t = f.get_tensor("model." + k)
                params[k] = t if k == "embed_tokens.weight" else t.float()
            model.load_state_dict(params, strict=True, assign=True)
            # Non-persistent rotary buffers must be initialized on the CPU as well.
            model.rotary_emb = type(model.rotary_emb)(config, device=torch.device("cpu"))
            self.model = model.eval().requires_grad_(False)
            head = f.get_tensor("lm_head.weight") if "lm_head.weight" in f.keys() else params["embed_tokens.weight"]
            self.heads = [head[ix].float() for _, ix in self.vocab]
        assert not any(p.is_meta for p in list(model.parameters()) + list(model.buffers()))

    def embed(self, ids):
        return self.model.embed_tokens(ids).float()

    def prefix(self, opening, batch, prefill=False):
        import torch
        ids = torch.tensor([self.tok.encode(instruction(opening, prefill), add_special_tokens=False).ids])
        size = ids.size(1)
        assert size <= 256 and not ids.eq(MASK).any()
        # Equivalent to left padding until the suffix begins on a block boundary.
        group = (torch.arange(size) - size) // WIDTH
        allowed = group[:, None] >= group[None, :]
        mask = {"full_attention": allowed[None, None]}
        result = self.model(inputs_embeds=self.embed(ids), attention_mask=mask, use_cache=True)
        cache = result.past_key_values
        assert cache.get_seq_length() == size
        cache.batch_repeat_interleave(batch)
        return Prefix(cache, size, batch)

    def hidden(self, prefix, state, active):
        import torch
        if state.shape[:2] != (prefix.batch, WIDTH) or active.shape != state.shape[:2]:
            raise ValueError("The suffix must be exactly one 32-slot block")
        # No causal triangle in the open block. Active keys include the terminal symbol.
        allow = torch.nn.functional.pad(active.bool(), (prefix.length, 0), value=True)
        mask = {"full_attention": allow[:, None, None, :].expand(-1, 1, WIDTH, -1)}
        cache = prefix.keys
        assert cache.get_seq_length() == prefix.length
        try:
            result = self.model(inputs_embeds=state, attention_mask=mask,
                                past_key_values=cache, use_cache=False)
        finally:
            # Only opening keys may survive. No KV for a previous soft update is reused.
            cache.crop(prefix.length)
        return result.last_hidden_state.float()


if __name__ == "__main__":
    for name in paths(download=True):
        print("Verified", name)
