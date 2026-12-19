"""Create a private, isolated dependency tree on a fresh Colab CPU runtime only."""
from pathlib import Path
import os
import subprocess
import sys

LIBS = ("transformers==4.57.6", "huggingface_hub==0.36.2", "tokenizers==0.22.2",
        "datasets==4.8.5", "accelerate==1.13.0", "safetensors==0.7.0")
MODELS = (
    ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594", "model.safetensors"),
    ("google/electra-base-discriminator", "1ae76a97c7e84a4e640876a07453fccd636f0667", "pytorch_model.bin"),
)


def provision(root):
    if not Path("/content").is_dir() or Path("/content") not in root.resolve().parents:
        raise RuntimeError("Requires a private Google Colab runtime")
    root.mkdir(parents=True, exist_ok=True)

    def install(subdir, packages, marker, *options):
        target = root / subdir
        if (target / marker).is_dir():
            return
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(target),
                        "--no-deps", "--upgrade", "--disable-pip-version-check", "-q",
                        *options, *packages], check=True)

    install("packages", LIBS, "transformers-4.57.6.dist-info")
    for subdir, pkg, version in (("pt", "torch", "2.11.0"), ("tv", "torchvision", "0.26.0")):
        install(subdir, (pkg + "==" + version + "+cpu",), f"{pkg}-{version}+cpu.dist-info",
                "--index-url", "https://download.pytorch.org/whl/cpu")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(root / k) for k in ("tv", "pt", "packages")),
               HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DOWNLOAD_TIMEOUT="90",
               HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false", USE_TF="0",
               USE_FLAX="0", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    code = """from huggingface_hub import snapshot_download
from transformers import BertModel, ElectraForPreTraining
import torch
assert torch.__version__.startswith("2.11.0+cpu")
for model, rev, weights in MODELS:
    snapshot_download(model, revision=rev, max_workers=3, allow_patterns=[
        weights, "config.json", "vocab.*", "tokenizer*", "special_tokens_map.json"])
    print("Ready", model, rev[:10])
"""
    subprocess.run([sys.executable, "-c", "MODELS = " + repr(MODELS) + "\n" + code],
                   env=env, check=True)
    return dict(env, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
