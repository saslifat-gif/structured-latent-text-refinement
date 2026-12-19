"""Lightweight terminal controls for a user-owned, already allocated Colab CPU session."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

from transfer import ROOT, OUT, send

WORK = ROOT / "results/draftfree/2026-12-19"
BOOK = WORK / "DraftFree-Colab.ipynb"


def cli(*args, src=None, timeout=120):
    result = subprocess.run(["colab", "--auth", "oauth2", *args], input=src, text=True,
                            capture_output=True, timeout=timeout)
    # An upstream error can include a temporary download query. Never echo query strings.
    for output in (result.stdout, result.stderr):
        if output:
            print(re.sub(r"https?://[^\s'\"]+", "[remote address]", output).strip(), flush=True)
    if result.returncode:
        raise SystemExit(f"Colab {args[0]} failed, status {result.returncode}")


def execute(session, src, timeout):
    cli("exec", "-s", session, "--timeout", str(timeout), src=src, timeout=timeout + 90)


def copy_models(session):
    """Explicit opt-in for copying the four private files plus the small trained detector."""
    paths = [OUT / "protocol.json", OUT / "fresh/design.json",
             Path(__file__).resolve().with_name("transfer.py"), WORK / "detector/output/detector.pt"]
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "model-index.zip"
        with zipfile.ZipFile(bundle, "w") as z:
            for path in paths:
                if path.is_symlink() or path.stat().st_size > 2_000_000:
                    raise ValueError(path)
                z.write(path, path.relative_to(ROOT))
        identity = sha256(bundle.read_bytes()).hexdigest()
        cli("upload", "-s", session, str(bundle), "/content/df-model-index.zip", timeout=240)
    execute(session, f"""from pathlib import Path
import hashlib, zipfile
df_index = Path('/content/df-model-index.zip')
assert hashlib.sha256(df_index.read_bytes()).hexdigest() == {identity!r}
df_root = Path('/content/df19/repo')
with zipfile.ZipFile(df_index) as packet:
    for rel in packet.namelist():
        dst = df_root / rel
        assert dst.resolve().is_relative_to(df_root)
        payload = packet.read(rel)
        if dst.exists():
            assert dst.read_bytes() == payload, 'An existing file differs: ' + rel
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open('xb') as target: target.write(payload)
""", 120)
    send(session, workers=2, include_reader=False)
    execute(session, """import runpy
done = runpy.run_path('/content/df19/repo/kaggle/stage2/colab/transfer.py')['assemble']()
assert len(set(done) - {'reader.pt'}) == 4, 'Incomplete model copy'
""", 360)


def prepare(session, copy):
    if copy:
        copy_models(session)
    fingerprint = sha256(BOOK.read_bytes()).hexdigest()
    name = "/content/df-lab-" + fingerprint[:12] + ".ipynb"
    cli("upload", "-s", session, str(BOOK), name)
    source = f"""from pathlib import Path
import hashlib, json
df_book = Path({name!r})
assert hashlib.sha256(df_book.read_bytes()).hexdigest() == {fingerprint!r}
df_engine = {{}}
df_cells = json.loads(df_book.read_bytes())['cells']
for df_c in df_cells[1:4]:
    exec(compile(''.join(df_c['source']), 'DraftFree-Colab.ipynb', 'exec'), df_engine)
df_engine['fingerprint'] = {fingerprint!r}
"""
    execute(session, source, 900)


def generate(args):
    config = dict(prompt=args.opening, draws=args.draws, seed=args.seed, original=args.original,
                  extend=args.extend, shared=args.shared)
    fingerprint = sha256(BOOK.read_bytes()).hexdigest()
    source = f"""import json, subprocess, sys
if globals().get('df_engine', {{}}).get('fingerprint') != {fingerprint!r}:
    raise RuntimeError('Prepare this session with the current notebook first.')
df_request = json.loads({json.dumps(config)!r})
df_cmd = [sys.executable, str(df_engine['stage']/'colab/infer.py'),
          '--prompt', df_request['prompt'], '--seed', str(df_request['seed']),
          '--draws', str(df_request['draws'])]
if df_engine['adapter'] and not df_request['original']:
    df_cmd += ['--detector', str(df_engine['adapter'])]
if df_request['extend']:
    if df_engine['adapter'] is None:
        raise ValueError('The extended comparison requires detector.pt in Colab')
    df_cmd.append('--extend')
if df_request['shared']:
    if df_engine['adapter'] is None:
        raise ValueError('The shared prior comparison requires detector.pt in Colab')
    df_engine['prepare_shared']()
    df_cmd.append('--shared')
df_proc = subprocess.run(df_cmd, cwd=df_engine['root'], env=df_engine['env'], capture_output=True, text=True)
if df_proc.returncode:
    raise RuntimeError(df_proc.stderr[-1300:])
for key, val in json.loads(df_proc.stdout.splitlines()[-1]).items():
    print(key.ljust(10), val)
"""
    execute(args.session, source, 2100 if args.shared else 1200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("prepare", help="Verify the existing runtime and weights")
    init.add_argument("--copy-files", action="store_true", help="Send missing private models in small pieces")
    tell = commands.add_parser("generate", help="Run generation only in the prepared Colab runtime")
    tell.add_argument("opening")
    tell.add_argument("--draws", type=int, choices=(4, 8, 16, 32), default=8)
    tell.add_argument("--seed", type=int, default=42)
    mode = tell.add_mutually_exclusive_group()
    mode.add_argument("--original", action="store_true")
    mode.add_argument("--extend", action="store_true", help="Compare 12 additional final-sentence proposals")
    mode.add_argument("--shared", action="store_true", help="Use the shared prior and fetch about 1.5 GB in Colab on first use")
    opts = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", opts.session):
        parser.error("Invalid session name")
    if opts.action == "prepare":
        prepare(opts.session, opts.copy_files)
    else:
        generate(opts)
