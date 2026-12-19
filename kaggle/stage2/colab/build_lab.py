"""Build one portable Colab notebook with auditable source, no weights or stories."""
import ast
from base64 import b64encode
from hashlib import sha256
import io
import json
from pathlib import Path
from textwrap import wrap
import zipfile

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
ROOT = STAGE.parents[1]
OUT = ROOT / "results/draftfree/2026-12-19"


def source():
    modules = ("runtime", "prior", "continuous", "verifier", "offline_text", "consistency",
               "demo", "events", "fusion", "parallel", "quality", "reader", "reconsider",
               "sample", "selection", "stories")
    paths = [STAGE / f"{n}.py" for n in modules]
    paths += [ROOT / "src" / f"{n}.py" for n in ("stage2_config", "stage2_riemannian", "parallel_decoder")]
    paths += [STAGE / "detector" / f"{n}.py" for n in ("revision", "token_detector", "branches")]
    paths += [STAGE / "diffusion" / f"{n}.py" for n in ("block_model", "shared_prior")]
    paths += [HERE / "environment.py", HERE / "infer.py"]
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as pack:
        for p in paths:
            text = p.read_text()
            ast.parse(text)
            if "/Users/" in text:
                raise ValueError(f"Machine-specific path in {p.name}")
            item = zipfile.ZipInfo(str(p.relative_to(ROOT)))
            pack.writestr(item, text.encode(), compress_type=zipfile.ZIP_DEFLATED)
        item = zipfile.ZipInfo("results/draftfree/2026-12-18/protocol.json")
        pack.writestr(item, (STAGE / "protocol.json").read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return stream.getvalue()


def build():
    cells = []

    def md(text):
        cells.append(dict(cell_type="markdown", metadata={}, source=text.strip().splitlines(True)))

    def cell(text, form=False):
        ast.parse(text)
        meta = {"cellView": "form"} if form else {}
        cells.append(dict(cell_type="code", metadata=meta, execution_count=None,
                          outputs=[], source=text.strip().splitlines(True)))

    receipt = json.loads((OUT / "detector/receipt.json").read_text())
    checkpoint = receipt["files_sha256"]["detector.pt"]
    data = source()
    script = "\n".join(wrap(b64encode(data).decode(), 96))
    md("""# DraftFree · Generate from an opening

Use a **hosted Colab CPU**. This notebook never trains. It uses two short sentences and random noise.
All methods use the same frozen Stage 1 and metric flow. The detector and its extensions are experimental.
Choose **Original** for the two baseline readings. **Soft revision** reconsiders up to two positions.
**Extra endings** samples 12 alternative last sentences and keeps the original options available.
**Shared prior** uses the same seeds and lengths to generate a different pool of options. It needs
`detector.pt` and downloads about 1.5 GB of [additional public weights](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1)
on its first use in Colab. Use eight draws for the matched comparison. Four draws make a shorter demo.

**Private files** · In Colab’s Files panel, upload the following checkpoints to `/content`.
A prepared CLI session can also use its existing verified copies. Run the setup cells once,
then edit the opening and run the last cell for each new story.

| File | Existing private source |
| --- | --- |
| `stage1_rocstories_768_best.pt` | ROCStories Stage 1, 32 suffix positions |
| `continuous.pt` | DraftFree Embedding Prior |
| `events.pt` | DraftFree Events |
| `judge.pt` | DraftFree Story Judge |
| `detector.pt` | Optional adapter from DraftFree Token Detector |

Neither credentials nor trained weights are embedded. The source is unpacked into
`/content/df19/lab/repo` for inspection. Public BERT and ELECTRA files are pinned by revision.
Closing a browser tab can leave a runtime allocated. Disconnect and delete the runtime when you finish.""")
    cell("""# @title 1 · Unpack the source
from pathlib import Path
import base64, hashlib, io, json, os, subprocess, sys, zipfile
from google.colab import runtime
base = Path('/content/df19')
lab = base / 'lab'
root = lab / 'repo'
stage = root / 'kaggle/stage2'
snapshot = base64.b64decode('''
""" + script + """
''')
assert hashlib.sha256(snapshot).hexdigest() == '""" + sha256(data).hexdigest() + """'
with zipfile.ZipFile(io.BytesIO(snapshot)) as z:
    for p in z.namelist():
        assert not Path(p).is_absolute() and '..' not in Path(p).parts
        assert p.endswith(('.py', 'protocol.json'))
    z.extractall(root)
    print('Unpacked', len(z.namelist()), 'source and configuration files')
""", True)
    cell("""# @title 2 · Prepare the pinned CPU environment
import runpy
env = runpy.run_path(str(stage/'colab/environment.py'))['provision'](base)
def prepare_shared():
    # Only this separate process can fetch public model files. No story is passed to it.
    source = stage/'diffusion/block_model.py'
    online = dict(env, HF_HUB_OFFLINE='0', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    status = subprocess.run([sys.executable, str(source)], cwd=root, env=online, capture_output=True)
    if status.returncode:
        raise RuntimeError('Could not fetch and verify the public shared-prior files in Colab.')
print('Ready for offline inference inside this Colab runtime')
""", True)
    cell("""# @title 3 · Verify your checkpoints
history = Path('results/draftfree/2026-12-18')
plan = json.loads((root/history/'protocol.json').read_text())
files = {
    'model/stage1_rocstories_768_best.pt': 'e6a386917aabffe6daeff2a4e1112b4febe5cc12062192c2232ced1ea2beb173',
    'repo/' + str(history) + '/embedding/output/continuous.pt': plan['generator_sha256'],
    'repo/' + str(history) + '/events/output/events.pt': plan['events_sha256'],
    'repo/' + str(history) + '/judge/output/judge.pt': plan['judge_sha256'],
    'repo/results/draftfree/2026-12-19/detector/output/detector.pt': '""" + checkpoint + """',
}
adapter = None
missing = []
for rel, expected in files.items():
    name = Path(rel).name
    src = next((f for f in (base/rel, Path('/content')/name, base/name) if f.is_file()), None)
    if src is None:
        if name != 'detector.pt':
            missing.append(name)
        continue
    with src.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError('Wrong checkpoint or incomplete file for ' + name)
    dst = lab/rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() and dst.resolve() != src.resolve():
        dst.unlink()
    if not dst.exists():
        dst.symlink_to(src.resolve())
    if dst.resolve() != src.resolve():
        raise FileExistsError(dst)
    if name == 'detector.pt':
        adapter = dst
    print('Verified', name)
if missing:
    raise FileNotFoundError('Complete the upload and run this cell again. Missing ' + ', '.join(missing))
print('Original model ready. Detector enabled' if adapter else 'Original model ready. Detector omitted')
""", True)
    cell("""# @title 4 · Write a short opening, then run
opening = "Iris heard the doorbell. Her package had finally arrived." # @param {type:"string"}
seed = 42 # @param {type:"integer"}
draws = 8 # @param [4, 8, 16, 32] {type:"raw"}
comparison = "Soft revision" # @param ["Original", "Soft revision", "Extra endings", "Shared prior"]
from IPython.display import HTML, display
from html import escape
if missing:
    raise RuntimeError('Run the checkpoint verification first.')
cmd = [sys.executable, str(stage/'colab/infer.py'), '--draws', str(draws),
       '--seed', str(seed), '--prompt', opening]
if comparison != "Original" and adapter:
    cmd.extend(['--detector', str(adapter)])
elif comparison != "Original":
    print("The optional detector is missing. Showing only the original choices.")
if comparison == "Extra endings" and adapter:
    cmd.append('--extend')
if comparison == "Shared prior" and adapter:
    print('Checking the public model files for the shared prior in Colab.')
    prepare_shared()
    cmd.append('--shared')
proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
if proc.returncode:
    raise RuntimeError(proc.stderr[-1100:])
stories = json.loads(proc.stdout.splitlines()[-1])
names = {'first':'First draw', 'original':'Original selector', 'detected':'Detector ranking',
         'revision':'Soft revision', 'branches':'With 12 extra endings',
         'shared':'Shared prior with original ranking', 'shared_detector':'Shared prior with detector ranking'}
blocks = ''.join('<p style="margin:18px 0"><b>' + names[k] + '</b><br>' + escape(t) + '</p>' for k,t in stories.items())
display(HTML('<article style="max-width:680px;font-size:16px;line-height:1.55"><h3>'
             + escape(opening) + '</h3>' + blocks + '</article>'))
""", True)
    book = dict(nbformat=4, nbformat_minor=4, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python")), cells=cells)
    file = OUT / "DraftFree-Colab.ipynb"
    file.write_text(json.dumps(book, indent=1, ensure_ascii=False) + "\n")
    print(file.relative_to(ROOT), file.stat().st_size, sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
