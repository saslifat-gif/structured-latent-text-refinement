"""Run a private CPU session on Google Colab with existing DraftFree checkpoints."""
from pathlib import Path
import argparse
import json
import os
import sys


def main():
    if not Path("/content").is_dir():
        raise SystemExit("Use a Google Colab runtime for generation")
    stage = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(stage), str(stage / "detector"), str(stage / "diffusion")]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--draws", type=int, choices=(4, 8, 16, 32), default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--detector", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--extend", action="store_true", help="Compare 12 additional final-sentence proposals")
    modes.add_argument("--shared", action="store_true", help="Combine two parallel priors using aligned word scores")
    opt = parser.parse_args()
    if (opt.extend or opt.shared) and not opt.detector:
        parser.error("The requested comparison needs the trained detector")

    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    from demo import pipeline
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    pipe = pipeline(opt.draws, "joint", method="together")
    if not opt.prompt.strip() or len(pipe.tok.encode(opt.prompt, add_special_tokens=False)) > 30:
        raise ValueError("Use one or two short sentences of at most 30 word pieces.")
    if opt.detector:
        from quality import electra_model
        from token_detector import restore
        trained = restore(electra_model(offline=True), opt.detector)
        if opt.shared:
            from block_model import Block
            from shared_prior import Mix, run
            block = Block(pipe.tok.get_vocab())
            mixed = run(pipe, trained, block, opt.prompt, opt.seed, opt.draws, Mix(bias=1.2, copy_guard=1.))
            results = dict(first=mixed["pool"][0], shared=mixed["pool"][mixed["indices"]["joint"]],
                           shared_detector=mixed["pool"][mixed["indices"]["detected"]])
        elif opt.extend:
            from branches import run
            record = run(pipe, trained, opt.prompt, opt.seed, opt.draws)
            results = dict(first=record["old_pool"][0], **record["outputs"])
        else:
            from revision import run, check
            record = run(pipe, trained, opt.prompt, opt.seed, opt.draws)
            check(record, opt.prompt, opt.seed, opt.draws)
            results = dict(first=record["original_pool"][0], **record["outputs"])
    else:
        from selection import run_batch
        record, = run_batch(pipe, None, [opt.prompt], method="together", seed=opt.seed,
                            offset=0, draws=opt.draws, weight=14, selection="joint", modes=("joint",))
        results = dict(first=record["single"], original=record["selected"])
    print(json.dumps(results, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
