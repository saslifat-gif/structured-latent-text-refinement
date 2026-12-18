"""Offline scoring with dispatch isolated from generation. Confirmation verifies the saved configuration."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from study_eval import OUT, run

NAMES=("joint","blend","reader","detail","coherence","fluency")


def load(path):
    return json.loads(Path(path).read_text())


def verify_rows(rows,config):
    count=config["draws"]
    for row in rows:
        assert len(row["candidates"])==len(row["plans"])==count
        assert all(len(lens)==3 and 20<=sum(lens)<=31 and min(lens)>=5 and max(lens)<=14
                   for lens in row["plans"])
        assert all(row[key]==row["candidates"][ix] for key,ix in row["indices"].items())
        assert row["indices"]["single"]==0
        for k,values in row["objectives"].items():
            assert len(values)==count and all(map(math.isfinite,values))
            for n in sorted({4,8,16,32,count}):
                if n>count:
                    continue
                expected=max(range(n),key=values.__getitem__)
                assert expected==row["indices"][k+str(n)]
        assert row["indices"]["selected"]==row["indices"][config["selection"]+str(count)]
        if "slot_counts" in row:
            slots=row["slot_counts"]
            assert slots["active"]==sum(row["plans"][row["indices"]["selected"]])
            assert slots["selected"]==0 and 0<=slots["nearest"]<=slots["active"]
            for path,alt in row["reselected"].items():
                assert len(alt["scores"])==len(alt["candidates"])==count
                assert all(map(math.isfinite,alt["scores"]))
                assert alt["index"]==max(range(count),key=alt["scores"].__getitem__)
                assert row[path]==alt["candidates"][row["indices"]["selected"]]
                assert row["rerank_"+path]==alt["candidates"][alt["index"]]


def checked(source,phase):
    meta=load(source/f"{phase}-protocol.json")
    settings=meta["settings"]
    assert settings["split"]==phase
    expected=128 if phase=="dev" else 512
    if phase=="confirm":
        lock=load(OUT/"protocol.json")
        assert lock["kaggle"]==settings and settings["locked"]
        for key in ("generator_sha256","judge_sha256","reader_sha256"):
            assert lock[key]==meta[key]
        assert lock["method_parameters"]==meta["recipes"]["final"]
        assert lock["confirm_split_sha256"]==meta["split_hash"]
        if settings.get("adapted"):
            assert lock["events_sha256"]==meta["events_sha256"]
    assert meta["split_hash"]==meta["splits"][phase]
    arms=[]
    for name in settings["configs"]:
        cfg=settings["configs"][name]
        fn=source/f"{phase}-{name}.json"
        rows=load(fn)
        assert len(rows)==expected
        pairs=[(row["prompt"],row["reference"]) for row in rows]
        assert sha256(json.dumps(pairs).encode()).hexdigest()==meta["split_hash"]
        verify_rows(rows,cfg)
        n=cfg["draws"]
        if phase=="dev":
            if settings.get("adapt_before"):
                keys=["single",*(k+str(n) for k in ("joint","blend","detail","clarity"))]
            else:
                keys=["single",*(k+str(n) for k in NAMES[:4]),"blend8","blend16"]
            arms.extend((name+"_"+k,fn,k) for k in dict.fromkeys(keys))
        else:
            mode=cfg["selection"]
            arms.append(("selected",fn,"selected"))
            arms.append(("single",fn,"single"))
            for k in (4,8,16):
                if k<n:
                    arms.append(("best"+str(k),fn,mode+str(k)))
            for rule in rows[0]["objectives"]:
                if rule!=mode:
                    arms.append(("alt_"+rule,fn,rule+str(n)))
            arms.extend([(key,fn,key) for key in ("no_support","no_flow","unadjusted_prior","nearest")])
            arms.extend([(key,fn,key) for key in ("rerank_no_flow","rerank_no_support")])
            gauss=OUT/"confirm/local-gaussian-conditional.json"
            arms.extend((k,gauss,k) for k in ("gaussian","conditional"))
            assisted=OUT/"confirm/assisted/drafts.json"
            arms.extend([("draft_5",assisted,"d05_w32_draft_context"),
                         ("draft_3",assisted,"d03_w64_draft_context"),
                         ("clean_draft",assisted,"d00_w64_draft_context")])
        if settings.get("shortlist",0):
            extra=source/f"{phase}-extra-{name}.json"
            verified=load(extra)
            assert len(verified)==len(rows)
            for final,row in zip(verified,rows):
                sorted_indices=sorted(range(n),key=lambda j:-row["objectives"]["blend"][j])
                assert final["pool"]==sorted_indices[:settings["shortlist"]]
                assert len(final["scores"])==settings["shortlist"] and all(map(math.isfinite,final["scores"]))
                winner=max(range(len(final["pool"])),key=final["scores"].__getitem__)
                assert final["index"]==final["pool"][winner]
                assert final["prompt"]==row["prompt"] and final["verified"]==row["candidates"][final["index"]]
                if settings["shortlist"]>8:
                    restricted=max(range(8),key=final["scores"].__getitem__)
                    assert final["index8"]==final["pool"][restricted]
                    assert final["verified8"]==row["candidates"][final["index8"]]
            arms.append((name+"_verified" if phase=="dev" else "verified",extra,"verified"))
            if settings["shortlist"]>8:
                arms.append((name+"_verified8" if phase=="dev" else "verified8",extra,"verified8"))
    arms.append(("reference",arms[0][1],"reference"))
    return arms


def readout(source):
    protocol=load(source/"dev-protocol.json")
    assert protocol["split"]=="dev"
    arms=[]
    for method in protocol["methods"]:
        filename=source/f"dev-{method}.json"
        data=load(filename)
        assert len(data)==128
        if method=="base":
            baseline=load(OUT/"study/output/dev-base.json")
            print("Base exact replication at zero weight",sum(a["single"]==b["w0_single"]
                  for a,b in zip(baseline,data)),"/ 128",flush=True)
        for weight in protocol["levels"]:
            for policy in ("single","joint"):
                key=f"w{weight}_{policy}"
                arms.append((method+"_"+key,filename,key))
    arms.append(("reference",arms[0][1],"reference"))
    return arms


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("readout","selection","events","confirmation"))
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    source=OUT/args.phase/"output"
    phase="confirm" if args.phase=="confirmation" else "dev"
    arms=readout(source) if args.phase=="readout" else checked(source,phase)
    folder=OUT/("final-scores" if phase=="confirm" else args.phase+"-scores")
    print("Validated",len(arms),"arms",flush=True)
    if not args.check_only:
        run(arms,folder,contrast="first" if phase=="confirm" else "none")


if __name__=="__main__":
    main()
