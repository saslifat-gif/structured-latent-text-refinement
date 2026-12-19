"""Build a private T4 notebook without touching the previous ten submissions."""
import ast
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
ROOT = STAGE.parents[1]
TARGET = ROOT / "results/draftfree/2026-12-19/detector/submission"
sys.path.insert(0, str(STAGE))
from build import build, pilot_modules

NAME = "draftfree-token-detector"
END = """import subprocess, sys, time
left = 950 - (time.monotonic() - float(os.environ['DF_START']))
if left <= 0:
    raise TimeoutError('No session budget left')
subprocess.run([sys.executable, '-u', 'train_detector.py'], check=True, timeout=left)
print('Completed bounded training in', round(time.monotonic() - float(os.environ['DF_START']), 1), 'seconds')
"""


def modules():
    # These two definitions are imported by continuous.py. No flow is initialized or trained.
    frozen = pilot_modules()
    result = {name: frozen[name] for name in ("stage2_config.py", "stage2_riemannian.py")}
    result.update({name: (STAGE / name).read_text()
                   for name in ("continuous.py", "quality.py", "stories.py")})
    result.update({name: (HERE / name).read_text()
                   for name in ("token_detector.py", "train_detector.py")})
    return result


def main():
    build(NAME, "DraftFree Token Detector", modules(), END, TARGET,
          sources=["lifatsas/draftfree-events"], dataset=False)
    path = TARGET / (NAME + ".ipynb")
    book = json.loads(path.read_text())
    first = book["cells"][1]
    first["source"][:0] = ["import time, os\n", "os.environ['DF_START'] = str(time.monotonic())\n"]
    ast.parse("".join(first["source"]))
    book["cells"][0]["source"] = [
        "# DraftFree token detector\n",
        "Private T4 training. The frozen event prior generates substitutions in training stories. ",
        "Only low-rank query and value updates to ELECTRA are saved. ",
        "The development corruption test measures detection, not generation quality. ",
        "The process stops training by 810 seconds and has a 950-second wall limit from cell one."
    ]
    path.write_text(json.dumps(book, indent=1) + "\n")
    meta = json.loads((TARGET / "kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["kernel_sources"] == ["lifatsas/draftfree-events"]
    assert meta["enable_gpu"] and not meta["dataset_sources"]
    print(path.relative_to(ROOT), len(book["cells"]), "cells")


if __name__ == "__main__":
    main()
