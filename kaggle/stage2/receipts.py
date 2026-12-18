"""Audit private Kaggle copies and sum GPU-session time, including overlapping runs."""
import argparse
from hashlib import file_digest,sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"results/draftfree/2026-12-18"
LIMIT=3*3600


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def cell_code(path):
    cells=json.loads(path.read_text())["cells"]
    return ["".join(cell["source"]).strip() for cell in cells]


def verify(folder):
    local=HERE/folder
    cur=OUT/folder
    remote=cur/"remote"
    meta=json.loads((remote/"kernel-metadata.json").read_text())
    base=json.loads((local/"kernel-metadata.json").read_text())
    code=cell_code(local/base["code_file"])
    assert code==cell_code(remote/meta["code_file"]),folder
    assert meta["is_private"] is True and meta["id"].startswith("lifatsas/draftfree-")
    for name in ("id","kernel_sources","dataset_sources","enable_gpu","is_private","enable_internet"):
        assert meta[name]==base[name],(folder,name)
    assert meta["machine_shape"]=="NvidiaTeslaT4"
    log=cur/"output"/(base["id"].split("/")[1]+".log")
    lines=json.loads(log.read_text())
    seconds=max(float(line["time"]) for line in lines)
    payloads={path.name:digest(path) for path in sorted((cur/"output").iterdir())
              if path.suffix in (".json",".pt",".log")}
    return dict(id=meta["id"],kernel_id=meta["id_no"],is_private=True,accelerator=meta["machine_shape"],
                gpu_session_seconds=seconds,code_sha256=sha256(json.dumps(code).encode()).hexdigest(),
                folder=folder,image=meta["docker_image"],dataset_sources=meta["dataset_sources"],
                kernel_sources=meta["kernel_sources"],files_sha256=payloads)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="*")
    args=parser.parse_args()
    all_dirs=sorted(p.parent.name for p in HERE.glob("*/kernel-metadata.json"))
    runs=[verify(x) for x in args.folders or all_dirs]
    seconds=sum(r["gpu_session_seconds"] for r in runs)
    print("Sum of private session logs, seconds",round(seconds,2),"of",LIMIT,flush=True)
    assert seconds<LIMIT
    for rec in runs:
        print(rec["id"],"private",round(rec["gpu_session_seconds"],2))
    if not args.folders:
        data=dict(runs=runs,budget_seconds=LIMIT,total_seconds=seconds,
                  timing="Sum of final timestamps in Kaggle logs, including concurrent sessions separately. The earlier Gaussian pilot predates this work.")
        (OUT/"run-receipts.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
