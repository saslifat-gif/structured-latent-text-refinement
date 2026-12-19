"""Return only experiment records. Check every member before adding new files."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[3]
BASE = Path("results/draftfree")
FOLDERS = {"archive": BASE / "2026-12-19/archive-screen", "revision": BASE / "2026-12-19/revision",
           "branches": BASE / "2026-12-19/branches",
           "soft-control": BASE / "2026-12-19/soft-control",
           "assisted64": BASE / "2026-12-19/assisted64",
           "mixed": BASE / "2026-12-19/mixed",
           "fresh": BASE / "2026-12-18/fresh", "facts": BASE / "2026-12-18/fact-check"}
TYPES = {".csv", ".json"}
REMOTE = Path("/content/df19")


def eligible(rel, prefix):
    parts = PurePosixPath(rel)
    return (not parts.is_absolute() and not {"", ".", ".."}.intersection(rel.split("/"))
            and "\\" not in rel and parts.is_relative_to(prefix) and parts.suffix in TYPES
            and all(not p.startswith(".") for p in parts.parts))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def export(which):
    if ROOT != REMOTE / "repo":
        raise RuntimeError("Export from Colab only")
    prefix = FOLDERS[which]
    result = REMOTE / f"{which}-records.zip"
    checks = {}
    with zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted((ROOT / prefix).rglob("*")):
            rel = path.relative_to(ROOT).as_posix()
            if not eligible(rel, prefix) or not path.is_file() or path.is_symlink():
                continue
            data = path.read_bytes()
            if path.suffix == ".json":
                json.loads(data)
            checks[rel] = sha(data)
            z.writestr(rel, data)
        if not checks:
            raise ValueError("No records to export")
        z.writestr("manifest.json", json.dumps(checks, sort_keys=True))
    print(which, len(checks), result.stat().st_size, sha(result.read_bytes()))


def install(which, path, expected):
    if path.stat().st_size > 32_000_000 or sha(path.read_bytes()) != expected:
        raise ValueError("Unexpected result archive")
    prefix = FOLDERS[which]
    pending = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or sum(f.file_size for f in z.infolist()) > 60_000_000:
            raise ValueError("Invalid archive size or duplicate file")
        checks = json.loads(z.read("manifest.json"))
        if set(names) != set(checks) | {"manifest.json"}:
            raise ValueError("File list differs from manifest")
        for name, want in checks.items():
            if not eligible(name, prefix):
                raise ValueError(name)
            dest = ROOT / name
            if dest.resolve() != dest or not dest.resolve().is_relative_to(ROOT / prefix):
                raise ValueError(f"Outside experiment: {name}")
            data = z.read(name)
            if sha(data) != want:
                raise ValueError(name)
            if dest.exists():
                if sha(dest.read_bytes()) != want:
                    raise FileExistsError(f"Preserved differing local record: {name}")
            else:
                pending.append((dest, data))
    for dest, data in pending:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    print(which, len(checks), "verified,", len(pending), "added,", len(checks) - len(pending), "unchanged")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", choices=FOLDERS)
    ap.add_argument("--import-file", type=Path)
    ap.add_argument("--sha256")
    args = ap.parse_args()
    if args.import_file:
        install(args.study, args.import_file, args.sha256)
    else:
        export(args.study)
