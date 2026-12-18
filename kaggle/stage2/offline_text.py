"""Memory-mapped CPU inference for the pinned optional Qwen3 reward classifier.

Use the original BF16 checkpoint as backing storage and compute in float32.
Converted matrices are temporary. The primary generator has no dependency on
this module. The Kaggle classifier and its prompt format stay frozen.
"""
import torch
from torch import nn
import torch.nn.functional as F


class FloatLinear(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = source.weight
        self.bias = source.bias
        self.in_features = source.in_features
        self.out_features = source.out_features

    def forward(self, x):
        bias = None if self.bias is None else self.bias.float()
        return F.linear(x.float(), self.weight.float(), bias)


class SelectedEmbedding(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = source.weight
        self.padding_idx = source.padding_idx
        self.num_embeddings = source.num_embeddings
        self.embedding_dim = source.embedding_dim
        assert source.max_norm is None

    def forward(self, ids):
        # Select rows first so unused vocabulary vectors never need conversion.
        return F.embedding(ids, self.weight, self.padding_idx).float()


def prepare_cpu(model):
    """Convert a loaded sequence classifier in-place. Do not use for training."""
    if model.config.model_type != "qwen3" or model.config.num_labels != 1:
        raise ValueError("Expected the single-output Qwen3 classifier.")
    model.requires_grad_(False)
    for parent in tuple(model.modules()):
        for key, layer in parent.named_children():
            if type(layer) is nn.Linear:
                setattr(parent, key, FloatLinear(layer))
            elif type(layer) is nn.Embedding:
                setattr(parent, key, SelectedEmbedding(layer))
        if not isinstance(parent, (nn.Linear, nn.Embedding)):
            for name, param in parent.named_parameters(recurse=False):
                if param.dtype != torch.float32:
                    # Float32 norm weights are small enough to keep resident.
                    setattr(parent, name, nn.Parameter(param.float(), requires_grad=False))
    assert all(t.device.type == "cpu" for t in (*model.parameters(), *model.buffers()))
    return model.eval()


def load_cpu():
    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    from verifier import MODEL, REV

    options = dict(revision=REV, local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(MODEL, **options)
    tok = AutoTokenizer.from_pretrained(MODEL, **options)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    config.pad_token_id = tok.pad_token_id
    config.use_cache = False
    file = hf_hub_download(MODEL, "model.safetensors", revision=REV, local_files_only=True)
    # Keep rotary buffers on CPU. Only the unloaded parameters live on meta.
    with init_empty_weights(include_buffers=False):
        model = AutoModelForSequenceClassification.from_config(
            config, trust_remote_code=False, attn_implementation="sdpa", dtype=torch.float32)
    weights = load_file(file, device="cpu")
    model.load_state_dict(weights, strict=True, assign=True)
    return tok, prepare_cpu(model)
