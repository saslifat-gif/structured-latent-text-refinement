"""Pack source, study inputs and machine outputs for recovery in a private session.

No ML imports, model files, credentials or notebook metadata. Run this in the
working checkout that contains the 2026-12-18 protocol and partial run.
"""
from hashlib import sha256
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT / "kaggle/stage2"
HISTORY = ROOT / "results/draftfree/2026-12-18"
WORK = ROOT / "results/draftfree/2026-12-19"


def members():
    yield ROOT / "benchmark_rocstories.py"
    yield ROOT / "eval_text_metrics.py"
    for name in ("stage2_config", "stage2_data", "stage2_riemannian", "parallel_decoder"):
        yield ROOT / f"src/{name}.py"
    yield from STAGE.glob("*.py")
    yield from (STAGE / "colab").glob("*.py")
    yield from (STAGE / "detector").glob("*.py")
    yield from (STAGE / "diffusion").glob("*.py")
    yield STAGE / "phrase_costs.txt"
    yield STAGE / "viewer.html"
    yield HISTORY / "protocol.json"
    for name in ("openings", "design", "assisted", "controls"):
        yield HISTORY / f"fresh/{name}.json"
    for subdir in ("generated", "scored"):
        yield from (HISTORY / "fresh" / subdir).glob("[0-9][0-9][0-9].json")
    yield from (HISTORY / "counterfactual").glob("pair-??-?.json")
    yield HISTORY / "counterfactual/results.json"
    for pattern in ("design.json", "??-?.json", "packet-??.json"):
        yield from (HISTORY / "fact-check").glob(pattern)
    for name in ("revision", "branches", "soft-control"):
        for pattern in ("design.json", "openings.json", "comparison.json", "cases/???.json"):
            yield from (WORK / name).glob(pattern)
    for name in ("design.json", "replay.json", "outputs.json", "receipt.json"):
        yield from (WORK / "assisted64").glob(name)
    for pattern in ("design.json", "cases/???.json", "ranked/???.json"):
        yield from (WORK / "mixed").glob(pattern)
    for name in ("plan", "scope", "inputs", "controls"):
        yield from (WORK / "archive-screen").glob(name + ".json")
    yield from (WORK / "archive-screen/picks").glob("???.json")


def pack():
    WORK.mkdir(exist_ok=True, parents=True)
    path = WORK / "private-recovery.zip"
    files = sorted(members())
    inventory = {}
    with zipfile.ZipFile(path.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as z:
        for file in files:
            if (file.resolve() != file or file.stat().st_size > 2_000_000
                    or file.suffix not in {".py", ".html", ".json", ".txt"}):
                raise ValueError(file)
            rel = file.relative_to(ROOT).as_posix()
            if rel in inventory or file.name in {"report.json", "grades.csv", "natural.json"}:
                raise ValueError(rel)
            data = file.read_bytes()
            inventory[rel] = sha256(data).hexdigest()
            z.writestr(rel, data)
        z.writestr("recovery-manifest.json", json.dumps(inventory, sort_keys=True))
    with zipfile.ZipFile(path.with_suffix(".tmp")) as z:
        assert len(z.namelist()) == len(inventory) + 1
        assert all(sha256(z.read(k)).hexdigest() == v for k,v in inventory.items())
    path.with_suffix(".tmp").replace(path)
    print(path.relative_to(ROOT), len(files), path.stat().st_size, sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    pack()
