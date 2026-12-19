"""Development-only Colab smoke reading. No evaluation file or training example is opened."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "detector"), str(HERE.parent)]
EXAMPLES = [
    "Iris heard the doorbell. Her package had finally arrived.",
    "Mara's bike had a flat tire. She was late for work.",
    "A storm knocked out the lights. Ben was alone in the house.",
]


def main():
    if not __debug__ or not Path("/content").is_dir():
        raise SystemExit("Use the prepared private Colab research runtime")
    from block_model import Block
    from shared_prior import Mix, run
    import torch
    from study import pipeline
    cli = argparse.ArgumentParser()
    cli.add_argument("--draws", type=int, default=4)
    cli.add_argument("--weight", type=float, default=Mix.block_weight)
    cli.add_argument("--steps", type=int, default=Mix.steps)
    cli.add_argument("--bias", type=float, default=Mix.bias)
    cli.add_argument("--guard", type=float, default=Mix.copy_guard)
    cli.add_argument("--prefill", action="store_true", help="Use the two-sentence opening as the first two sentences")
    cli.add_argument("--count", type=int, default=len(EXAMPLES), choices=range(1, len(EXAMPLES) + 1))
    args = cli.parse_args()
    settings = Mix(block_weight=args.weight, steps=args.steps, bias=args.bias, copy_guard=args.guard,
                   prefill=args.prefill)
    torch.set_num_threads(2)
    pipe, detector = pipeline()
    block = Block(pipe.tok.get_vocab())
    print("Settings", asdict(settings), flush=True)
    for i, text in enumerate(EXAMPLES[:args.count]):
        result = run(pipe, detector, block, text, 42 + 100003*i, args.draws, settings)
        print("Development", i + 1, json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
