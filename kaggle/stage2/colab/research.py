"""Run one named evaluation phase in a prepared private Colab session.

Requires the five verified historical files, detector.pt, and the public
snapshots listed below. This command never starts a runtime or training job.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
ROOT = STAGE.parents[1]
OUT = ROOT / "results/draftfree/2026-12-18"
NOW = ROOT / "results/draftfree/2026-12-19"
PUBLIC = {
    "google-bert/bert-base-uncased": "86b5e0934494bd15c9632b12f734a8a67f723594",
    "google/electra-base-discriminator": "1ae76a97c7e84a4e640876a07453fccd636f0667",
    "openai-community/gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "Skywork/Skywork-Reward-V2-Qwen3-1.7B": "e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc",
}


def environment():
    if ROOT != Path("/content/df19/repo") or not __debug__:
        raise RuntimeError("Run the research phases in the prepared Colab checkout")
    return dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", USE_TF="0", USE_FLAX="0",
                HF_HUB_DISABLE_IMPLICIT_TOKEN="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
                PYTHONPATH=os.pathsep.join(str(ROOT.parent / k) for k in ("tv", "pt", "packages")))


def run(*args):
    subprocess.run([sys.executable, *args], check=True, env=environment(), cwd=ROOT)


def module(name, action):
    print("Starting", name, action, flush=True)
    run(str(STAGE / f"{name}.py"), action)


def invoke(name, action):
    print("Starting", name, action, flush=True)
    run("-c", f"import sys; sys.path.insert(0,'kaggle/stage2'); import torch, {name}; "
        f"torch.set_num_threads(2); {name}.{action}()")


def check():
    from transfer import assemble, FILES
    sys.path.insert(0, str(STAGE))
    from receipts import digest
    if len(assemble()) != len(FILES):
        raise RuntimeError("Install the historical private checkpoints first")
    adapter = NOW / "detector/output/detector.pt"
    assert digest(adapter) == "a3273cb91d74d42b71cec2a3567951d9515cbe0657fbfbead0903852a056a1cb"
    protocol = json.loads((OUT / "protocol.json").read_text())
    for filename, want in protocol["source_hashes"].items():
        assert digest(STAGE / filename) == want, filename
    for name, revision in PUBLIC.items():
        folder = Path.home() / ".cache/huggingface/hub" / ("models--" + name.replace("/", "--"))
        subdir = folder / "snapshots" / revision
        assert (subdir / "config.json").is_file(), name
        assert any((subdir / key).is_file() for key in ("pytorch_model.bin", "model.safetensors")), name
        if name.startswith(("openai-community/", "sentence-transformers/")):
            assert (folder / "refs/main").read_text().strip() == revision, name
    invoke("held_out", "checked_splits")
    print("Verified private models, protected sources, public revisions and old partitions")


def fresh():
    for action in ("infer", "verify", "prepare"):
        invoke("fresh", action)
    invoke("fresh_view", "evaluate")


def revision():
    if not (NOW / "revision/design.json").is_file():
        module("detector/study", "reserve")
    module("detector/branch_study", "reserve")
    module("detector/branch_study", "capture")
    # The unchanged driver validates every cached case and never replaces it.
    for action in ("infer", "prepare", "evaluate"):
        module("detector/study", action)
    if (NOW / "soft-control/design.json").is_file():
        control()


def control():
    module("detector/soft_control", "infer")


def branches():
    # A restored session can recreate only missing inputs by running 'capture'
    # first. A completed set of proposals never needs the temporary inputs.
    for action in ("infer", "prepare", "evaluate"):
        module("detector/branch_study", action)


def facts():
    invoke("grounding", "infer")


def archive():
    for action in ("infer", "prepare"):
        module("detector/archive_screen", action)


if __name__ == "__main__":
    tasks = {fn.__name__: fn for fn in (check, archive, fresh, revision, control, branches, facts)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=tasks)
    args = parser.parse_args()
    environment()
    tasks[args.phase]()
