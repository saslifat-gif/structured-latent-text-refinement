"""Shared offline construction for the local generators and the positive controls."""
import os
from contextlib import redirect_stdout
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"results/draftfree/2026-12-18"
MODEL_DIR = ROOT.parent/"model"
STAGE1 = MODEL_DIR/"stage1_rocstories_768_best.pt"
os.environ.update(USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false",
                  SLTR_DATASET="rocstories", PROMPT_LEN="32", MAX_SEQ_LEN="64", LATENT_DIM="768")
sys.path.insert(0,str(ROOT/"src"))

import torch
from transformers import BertModel, BertConfig, BertTokenizerFast
with redirect_stdout(sys.stderr):
    import parallel_decoder as pd
from continuous import BERT, REV


def weights(path):
    return torch.load(path,weights_only=True,map_location="cpu",mmap=True)


def freeze(module, device="cpu"):
    return module.to(device).eval().requires_grad_(False)


def tokenizer():
    return BertTokenizerFast.from_pretrained(BERT,revision=REV,local_files_only=True)


def frozen(path=STAGE1, device="cpu", slots=32):
    encoder = BertModel.from_pretrained(BERT,revision=REV,local_files_only=True)
    original = pd.cached_from_pretrained
    try:
        pd.cached_from_pretrained = lambda cls, **kw: encoder.config if cls is BertConfig else BertModel(kw["config"])
        decoder = pd.ParallelDecoder(768)
    finally:
        pd.cached_from_pretrained = original
    ckpt = weights(path)
    assert ckpt["max_length"]==slots*2 and ckpt["latent_dim"]==768
    decoder.load_state_dict(ckpt["decoder"],strict=True)
    return freeze(encoder,device), freeze(decoder,device)


def decode(tok, values, cap=None):
    ids = values.tolist()
    if cap is not None:
        ids = ids[:int(cap)]
    if 102 in ids:
        ids = ids[:ids.index(102)]
    return tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
