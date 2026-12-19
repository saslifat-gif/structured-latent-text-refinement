"""Recover the Colab-only state cache without rerunning the original sampler.

The editor verifies byte digests only, with no torch import or deserialization.
The archive is private and distinct from both the source and record bundles.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/draftfree/2026-12-19/revision"
REMOTE = Path("/content/df19")
CACHE = REMOTE / "branch-inputs"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_range(start, stop):
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= 96 or stop - start > 16:
        raise ValueError("Choose a range of 1 to 16 complete cases")


def cases(start, stop):
    check_range(start, stop)
    design = (STUDY / "design.json").read_bytes()
    seed = json.loads(design)["seed"]
    metadata = {"first": start, "stop": stop, "design": digest(design), "cases": {}}
    for i in range(start, stop):
        row = (STUDY / f"cases/{i:03}.json").read_bytes()
        if json.loads(row)["seed"] != seed + 100003*i:
            raise ValueError("Wrong case seed")
        metadata["cases"][f"{i:03}.pt"] = digest(row)
    return metadata


def on_remote():
    if ROOT != REMOTE / "repo":
        raise RuntimeError("Create and restore model inputs only on Colab")


def pack(start, stop):
    on_remote()
    metadata = cases(start, stop)
    path = REMOTE / f"inputs-{start:03}-{stop:03}.zip"
    hashes = {}
    temp = path.with_suffix(".part")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_STORED) as z:
        for name in metadata["cases"]:
            p = CACHE / name
            if p.resolve() != p or not 1_000_000 <= p.stat().st_size < 4_000_000:
                raise ValueError("Check the Colab cache")
            data = p.read_bytes()
            hashes[name] = digest(data)
            z.writestr(name, data)
        z.writestr("manifest.json", json.dumps(dict(metadata, hashes=hashes), sort_keys=True))
    temp.replace(path)
    print(path.name, path.stat().st_size, digest(path.read_bytes()))


def verify(path, expected, restore=False):
    if restore:
        on_remote()
    if path.stat().st_size > 65_000_000 or digest(path.read_bytes()) != expected:
        raise ValueError("Unexpected archive length or digest")
    with zipfile.ZipFile(path) as z:
        if (len(z.namelist()) != len(set(z.namelist())) or len(z.namelist()) > 17
                or any(f.compress_type != zipfile.ZIP_STORED for f in z.infolist())
                or z.getinfo("manifest.json").file_size > 10_000):
            raise ValueError("Unexpected archive layout")
        meta = json.loads(z.read("manifest.json"))
        hashes = meta.pop("hashes")
        if meta != cases(meta["first"], meta["stop"]) or set(hashes) != set(meta["cases"]):
            raise ValueError("State records do not match the restored evaluation")
        if set(z.namelist()) != set(hashes) | {"manifest.json"}:
            raise ValueError("Invalid state list")
        for name, value in hashes.items():
            if not 1_000_000 <= z.getinfo(name).file_size < 4_000_000 or digest(z.read(name)) != value:
                raise ValueError(name)
            if restore:
                dest = CACHE / name
                if dest.resolve() != dest or (dest.exists() and digest(dest.read_bytes()) != value):
                    raise FileExistsError(name)
        if restore:
            CACHE.mkdir(exist_ok=True)
            for name in hashes:
                target = CACHE / name
                if not target.exists():
                    with target.open("xb") as f:
                        f.write(z.read(name))
    print("Recovered" if restore else "Verified", path.name, len(hashes), "state files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    backup = commands.add_parser("pack")
    backup.add_argument("start", type=int)
    backup.add_argument("stop", type=int)
    for name in ("verify", "restore"):
        command = commands.add_parser(name)
        command.add_argument("path", type=Path)
        command.add_argument("sha256")
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.start, args.stop)
    else:
        verify(args.path, args.sha256, args.action == "restore")
