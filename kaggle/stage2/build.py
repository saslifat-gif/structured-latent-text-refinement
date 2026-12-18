"""Bundle scripts with the same frozen Stage 1 and metric implementation as the v2 pilot."""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def pilot_modules():
    cells = json.loads((BASE/"DraftFree.ipynb").read_text())["cells"]
    modules = {}
    for cell in cells:
        header, _, code = "".join(cell["source"]).partition("\n")
        if header.startswith("%%writefile "):
            modules[header.split()[-1]] = code
    assert set(modules) == {"parallel_decoder.py", "stage2_config.py", "stage2_riemannian.py"}
    return modules


def build(name, title, modules, code, directory, sources=(), dataset=True, gpu=True):
    directory.mkdir(parents=True, exist_ok=True)
    cells = [dict(cell_type="markdown", metadata={}, source=[f"# {title}\n",
             "Private ROCStories research. Generation gets only a prompt and random noise. "
             "Oracle and reference fields are evaluation controls."])]
    def cell(src):
        cells.append(dict(cell_type="code", metadata={}, source=src.splitlines(True),
                          outputs=[], execution_count=None))
    cell('import os\nos.environ.update(SLTR_DATASET="rocstories",PROMPT_LEN="32",MAX_SEQ_LEN="64",'
         'LATENT_DIM="768",USE_TF="0",USE_FLAX="0",TOKENIZERS_PARALLELISM="false")')
    for path, src in modules.items():
        ast.parse(src, filename=path)
        cell(f"%%writefile {path}\n"+src)
    ast.parse(code)
    cell(code)
    filename = name + ".ipynb"
    metadata = dict(id="lifatsas/"+name, title=title, code_file=filename, language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=gpu, enable_tpu=False,
                    enable_internet=True, dataset_sources=["lifatsas/rocstories-stage1-768-decoder"]
                    if dataset else [], kernel_sources=list(sources), competition_sources=[],
                    model_sources=[])
    notebook = dict(nbformat=4, nbformat_minor=4, metadata=dict(kernelspec=dict(name="python3",
                    display_name="Python 3", language="python")), cells=cells)
    for fname, obj in ((filename, notebook), ("kernel-metadata.json", metadata)):
        (directory/fname).write_text(json.dumps(obj, indent=1)+"\n")


def main():
    modules = pilot_modules()
    source = (BASE/"pilot.py").read_text()
    decode = next(node for node in ast.parse(source).body if getattr(node, "name", "") == "decode")
    modules["pilot_common.py"] = source.split("flow=FlowNet(")[0] + ast.get_source_segment(source, decode)
    assert "def logits" in modules["pilot_common.py"]
    modules["prior.py"] = (HERE/"prior.py").read_text()
    text = (HERE/"conditional.py").read_text()
    build("draftfree-conditional-prior", "DraftFree Conditional Prior", modules, text, HERE/"conditional")
    soft = pilot_modules()
    for name in ("continuous.py", "stories.py"):
        soft[name] = (HERE/name).read_text()
    build("draftfree-embedding-prior", "DraftFree Embedding Prior", soft,
          (HERE/"train_continuous.py").read_text(), HERE/"embedding")
    judge = {k:v for k,v in soft.items() if k!="parallel_decoder.py"}
    judge["quality.py"] = (HERE/"quality.py").read_text()
    build("draftfree-story-judge","DraftFree Story Judge",judge,
          (HERE/"train_judge.py").read_text(),HERE/"judge",dataset=False)


if __name__ == "__main__":
    main()
