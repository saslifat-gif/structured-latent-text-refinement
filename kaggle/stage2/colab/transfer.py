"""Bounded file copy from a local checkout to a private Colab CPU session.

No torch, local inference, model deserialization, account secrets or shared links.
Each upload uses the standard Colab CLI with the operator's existing login.
Run after extracting the minimal bundle under /content/df19/repo.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/draftfree/2026-12-18"
REMOTE = Path("/content/df19")
SIZE = 8 * 1024 * 1024
FILES = (
    (OUT / "embedding/output/continuous.pt", 572251453, "generator_sha256"),
    (OUT / "events/output/events.pt", 532686784, "events_sha256"),
    (OUT / "judge/output/judge.pt", 437996943, "judge_sha256"),
    (ROOT.parent / "model/stage1_rocstories_768_best.pt", 536627719, "stage1_sha256"),
    (OUT / "reader/output/reader.pt", 437991838, "reader_sha256"),
)


def parts(path, length):
    for offset in range(0, length, SIZE):
        yield f"{path.name}.part-{offset // SIZE:03}", offset, min(SIZE, length - offset)


def assemble():
    """Colab only. Validate every byte before allowing a checkpoint to be used."""
    if ROOT != REMOTE / "repo":
        raise RuntimeError("Assemble on Colab only")
    settings = json.loads((OUT / "protocol.json").read_text())
    settings.update(json.loads((OUT / "fresh/design.json").read_text()))
    complete = []
    for path, length, key in FILES:
        if path.exists():
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != settings[key]:
                    raise ValueError(f"Existing checkpoint differs: {path.name}")
            complete.append(path.name)
            continue
        pieces = list(parts(path, length))
        if any(not (REMOTE / p).is_file() or (REMOTE / p).stat().st_size != n for p, _, n in pieces):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".assembling")
        digest = hashlib.sha256()
        with tmp.open("wb") as dst:
            for p, _, n in pieces:
                chunk = (REMOTE / p).read_bytes()
                if len(chunk) != n:
                    raise ValueError(p)
                digest.update(chunk)
                dst.write(chunk)
        if digest.hexdigest() != settings[key]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        tmp.replace(path)
        complete.append(path.name)
    print("verified", json.dumps(complete))
    return complete


def inventory(session):
    settings = json.loads((OUT / "protocol.json").read_text())
    settings.update(json.loads((OUT / "fresh/design.json").read_text()))
    expected = [(str(Path("repo") / p.relative_to(ROOT) if p.is_relative_to(ROOT)
                     else p.relative_to(ROOT.parent)), size, settings[key])
                for p, size, key in FILES]
    # Installed checkpoints may have arrived directly from Kaggle without chunks.
    query = """def df_transfer_inventory(expected):
    from pathlib import Path
    import hashlib, json
    r = Path('/content/df19')
    assert (r/'repo/results/draftfree/2026-12-18/protocol.json').is_file()
    complete = []
    for rel, size, digest in expected:
        path = r / rel
        if not path.exists():
            continue
        with path.open('rb') as stream:
            if path.stat().st_size != size or hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError('Different checkpoint already installed: ' + path.name)
        complete.append(path.name)
    parts = {f.name:f.stat().st_size for f in r.glob('*.pt.part-???')}
    print('DF_PARTS ' + json.dumps([parts, complete]))
df_transfer_inventory(%r)
""" % expected
    result = subprocess.run(["colab", "--auth", "oauth2", "exec", "-s", session, "--timeout", "120"],
                            capture_output=True, text=True, input=query, timeout=150)
    if result.returncode:
        raise RuntimeError("Unable to read the Colab transfer directory")
    line, = [s for s in result.stdout.splitlines() if s.startswith("DF_PARTS ")]
    return json.loads(line[9:])


def send(session, workers, *, include_reader=True):
    if not re.fullmatch("[a-zA-Z0-9_-]+", session) or not shutil.which("colab"):
        raise ValueError("Use the installed Colab CLI and an existing session name")
    received, complete = inventory(session)
    for source, length, _ in FILES:
        if not include_reader and source.name == "reader.pt":
            continue
        if source.name in complete:
            print(source.name, "already verified on Colab", flush=True)
            continue
        if source.is_symlink() or source.stat().st_size != length:
            raise ValueError(f"Incorrect local checkpoint: {source.name}")
        todo = [(name, off, n) for name, off, n in parts(source, length) if received.get(name) != n]
        print(source.name, len(todo), "pieces remaining", flush=True)

        def put(entry):
            name, offset, expected = entry
            with tempfile.TemporaryDirectory() as folder:
                chunk = Path(folder) / name
                with source.open("rb") as src:
                    src.seek(offset)
                    if chunk.write_bytes(src.read(expected)) != expected:
                        raise EOFError(name)
                cmd = ["colab", "--auth", "oauth2", "upload", "-s", session, str(chunk), str(REMOTE / name)]
                for attempt in range(5):
                    try:
                        if subprocess.run(cmd, timeout=260, capture_output=True).returncode == 0:
                            return
                    except subprocess.TimeoutExpired:
                        pass
                    if attempt < 4:
                        time.sleep(2 ** attempt)
                raise RuntimeError(f"Resume transfer to retry {name}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(put, todo), 1):
                if i % 5 == 0 or i == len(todo):
                    print(source.name, i, "/", len(todo), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--send", metavar="SESSION")
    group.add_argument("--assemble", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = ap.parse_args()
    if args.assemble:
        if len(assemble()) != len(FILES):
            raise SystemExit("Some files are incomplete")
    else:
        send(args.send, args.workers)
