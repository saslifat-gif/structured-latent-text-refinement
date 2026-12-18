"""Build or verify the private, code-only DraftFree research archive from the project root."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo

from receipts import HERE,OUT,cell_code,digest

ROOT=HERE.parents[1]
ZIP=OUT/"DraftFree-source.zip"
HEADER="DraftFree/"
SUPPLEMENTS={"matched":"matched.py","ai-mechanism":"mechanism_read.py"}
REQUIRED=[
    "kaggle/DraftFree.ipynb","kaggle/build.py","kaggle/pilot.py",
    "src/stage2_config.py","src/stage2_riemannian.py","src/parallel_decoder.py","src/stage2_data.py",
    "benchmark_rocstories.py","eval_text_metrics.py"
]


def file_list():
    files=[ROOT/f for f in REQUIRED]
    files.extend(p for p in HERE.iterdir() if p.suffix in {".py",".cjs",".md",".html",".txt"})
    for meta in HERE.glob("*/kernel-metadata.json"):
        info=json.loads(meta.read_text())
        assert info["is_private"] is True and info["id"].startswith("lifatsas/draftfree-")
        book=meta.parent/info["code_file"]
        assert book.parent==meta.parent and book.suffix==".ipynb"
        files.extend([book,meta])
    files.extend([OUT/"protocol.json",OUT/"run-receipts.json"])
    files.extend(OUT/folder/"design.json" for folder in SUPPLEMENTS)
    files.append(OUT/"fresh/design.json")
    return sorted(set(files))


def permitted(label,data):
    path=Path(label)
    assert not path.is_absolute() and ".." not in path.parts
    assert path.suffix in {".py",".cjs",".md",".html",".txt",".json",".ipynb"}
    assert path.suffix!=".json" or path.name in {"protocol.json","run-receipts.json","kernel-metadata.json","design.json"}
    if path.name=="design.json":
        assert path.parent.name in (*SUPPLEMENTS,"fresh")
        data_keys={"seed","indices","arms","sha256","n","source","eligible","steps",
                   "flow_sha256","stage1_sha256","script_sha256","protocol_sha256","scope"}
        design=json.loads(data)
        if path.parent.name=="fresh":
            data_keys.update({"pairs","prompts_sha256","order","discount","source_hashes"})
            assert all(type(i) is int and i>=768 for i in design["indices"])
        else:
            assert all(type(i) is int and 0<=i<512 for i in design["indices"])
        assert set(design)<=data_keys
    if path.suffix==".ipynb":
        assert all(not c.get("outputs") for c in json.loads(data)["cells"])
    if path.suffix==".py":
        compile(data,label,"exec")
    assert not re.search(rb"hf_[a-zA-Z0-9]{24,}|KGAT_[a-zA-Z0-9_-]{20,}|-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----",data)
    return True


def validate_inputs():
    lock=json.loads((OUT/"protocol.json").read_text())
    runs=json.loads((OUT/"run-receipts.json").read_text())
    assert runs["total_seconds"]<=runs["budget_seconds"]==10800
    assert {r["folder"] for r in runs["runs"]}=={p.parent.name for p in HERE.glob("*/kernel-metadata.json")}
    for r in runs["runs"]:
        base=HERE/r["folder"]
        book=base/json.loads((base/"kernel-metadata.json").read_text())["code_file"]
        assert r["is_private"] and r["code_sha256"]==sha256(json.dumps(cell_code(book)).encode()).hexdigest()
    for script,expected in lock["source_hashes"].items():
        assert digest(HERE/script)==expected,script
    for folder,filename,key in [("embedding","continuous.pt","generator"),("judge","judge.pt","judge"),
                                ("reader","reader.pt","reader")]:
        assert digest(OUT/folder/"output"/filename)==lock[key+"_sha256"]
    if lock["kaggle"].get("adapted"):
        assert digest(OUT/"events/output/events.pt")==lock["events_sha256"]
    used=set()
    for folder,script in SUPPLEMENTS.items():
        meta=json.loads((OUT/folder/"design.json").read_text())
        assert digest(HERE/script)==(meta.get("script_sha256") or meta["sha256"])
        indices=set(meta["indices"])
        assert used.isdisjoint(indices) and len(indices)==len(meta["indices"])
        used.update(indices)
    assert len(used)+lock["review"]["sample"]+lock["exploratory"]["sample"]+lock["pool_review"]["sample"]==512
    calibration=json.loads((OUT/"matched/design.json").read_text())
    assert calibration["protocol_sha256"]==digest(OUT/"protocol.json")
    assert calibration["stage1_sha256"]==digest(ROOT.parent/"model/stage1_rocstories_768_best.pt")
    assert calibration["flow_sha256"]==digest(ROOT.parent/"model/stage2_conditional_flow_decoder_joint_best_rocstories_768.pt")
    follow=json.loads((OUT/"fresh/design.json").read_text())
    assert len(set(follow["indices"]))==len(follow["indices"])==follow["n"]==96
    assert min(follow["indices"])>=768
    for key in ("flow_sha256","stage1_sha256","protocol_sha256"):
        assert follow[key]==calibration[key]
    for script,expected in follow["source_hashes"].items():
        assert digest(HERE/script)==expected,script
    assert digest(OUT/"events/output/dev-together.json")==json.loads((HERE/"phrase_costs.txt").read_text())["source"]


def verify(file):
    with ZipFile(file) as archive:
        assert archive.testzip() is None
        manifest=json.loads(archive.read(HEADER+"SHA256.json"))
        assert len(archive.namelist())==len(set(archive.namelist()))==len(manifest)+1
        assert all(x in manifest for x in REQUIRED)
        assert all(str((OUT/f/"design.json").relative_to(ROOT)) in manifest for f in SUPPLEMENTS)
        plan=str((OUT/"fresh/design.json").relative_to(ROOT))
        study=json.loads(archive.read(HEADER+plan))
        for filename,expected in study["source_hashes"].items():
            assert manifest["kaggle/stage2/"+filename]==expected
        for name,expected in manifest.items():
            data=archive.read(HEADER+name)
            assert permitted(name,data) and sha256(data).hexdigest()==expected,name
    print("Verified",len(manifest),"files.",file.name,digest(file))


def build():
    validate_inputs()
    temp=ZIP.with_suffix(".zip.tmp")
    paths=file_list()
    contents={}
    for p in paths:
        assert p.is_file() and not p.is_symlink() and p.stat().st_size<500_000
        name=p.relative_to(ROOT).as_posix()
        data=p.read_bytes()
        assert permitted(name,data)
        contents[name]=data
    contents["README.md"]=b"# DraftFree Stage 2\n\nStart with [the research guide](kaggle/stage2/README.md). The private notebooks are under kaggle/stage2. This archive includes the frozen settings and execution receipts. Model weights and datasets stay separate. Verify the ZIP with Python 3.11 and the command below.\n\n" + (
        b"    python kaggle/stage2/archive.py --check /path/to/DraftFree-source.zip\n")
    manifest={key:sha256(data).hexdigest() for key,data in contents.items()}
    contents["SHA256.json"]=(json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode()
    with ZipFile(temp,"w") as archive:
        for name,data in sorted(contents.items()):
            entry=ZipInfo(HEADER+name,date_time=(2026,12,18,0,0,0))
            entry.external_attr=0o100644<<16
            archive.writestr(entry,data,compress_type=ZIP_DEFLATED,compresslevel=9)
    verify(temp)
    temp.replace(ZIP)
    print(ZIP,ZIP.stat().st_size,"bytes")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",type=Path)
    args=parser.parse_args()
    if args.check:
        verify(args.check)
    else:
        build()
