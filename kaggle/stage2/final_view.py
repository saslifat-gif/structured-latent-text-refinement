"""Build the held-out story comparison without requiring a server or network access."""
import json
from report import make,OUTPUT

RULES={
    "masked":("Masked word support","uses the frozen pretrained BERT head to check the surrounding context for five groups of positions in the soft readout"),
    "clarity":("Confidence + coherence","combines coherence, ELECTRA, the prior’s confidence at each update and a penalty for repeated word pairs"),
    "joint":("Coherence + fluency","combines the learned coherence scores, ELECTRA and the repetition checks"),
    "reader":("Reader only","uses the learned preference score and the repetition checks"),
    "blend":("Combined reader","adds the preference score to the coherence and fluency scores"),
    "detail":("Combined + repetition","uses both readers, ELECTRA and an additional repeated-pair penalty"),
    "coherence":("Coherence only","uses the original synthetic coherence classifier with structural checks"),
    "fluency":("ELECTRA only","uses ELECTRA scores and structural checks"),
}


def paired_prompts():
    from counterfactual import PAIRS, SEED
    root=OUTPUT/"counterfactual"
    info=root/"results.json"
    if not info.exists():
        return None
    review=json.loads(info.read_text())
    assert review["seed"]==SEED
    checks=OUTPUT/"fact-check"
    all_outputs=None
    if (checks/"report.json").is_file():
        from receipts import digest
        audit=json.loads((checks/"report.json").read_text())
        plan=json.loads((checks/"design.json").read_text())
        assert audit["design"]==digest(checks/"design.json")
        assert plan["pairs"]==digest(info) and len(audit["items"])==len(PAIRS)
        all_outputs=audit["items"]
    questions=[]
    for ix,(frame,a,b) in enumerate(PAIRS,1):
        rows=[json.loads((root/f"pair-{ix:02d}-{side}.json").read_text()) for side in range(2)]
        left,right=frame.split("{}")
        assert [r["prompt"] for r in rows]==[frame.format(a),frame.format(b)]
        assert rows[0]["seed"]==rows[1]["seed"]==SEED+(ix-1)*100003
        assert rows[0]["protocol"]==rows[1]["protocol"]
        data=dict(prefix=left,suffix=right,facts=[a,b],seed=rows[0]["seed"])
        for key in ("ending","first_draw"):
            item,=[r for r in review["items"] if r["method"]==key and r["pair"]==ix]
            texts=[r[key] for r in rows]
            assert item["endings"]==(texts if item["correct"]=="A" else texts[::-1])
            data[key]=dict(words=texts,read=item["result"])
        if all_outputs is not None:
            checked=all_outputs[ix-1]
            assert checked["pair"]==ix and checked["seed"]==rows[0]["seed"]
            choices=[]
            for j,side in enumerate(checked["sides"]):
                raw=json.loads((checks/f"{ix:02}-{j}.json").read_text())
                ids=raw["indices"]
                texts=raw["words"]
                assert raw["prompt"]==rows[j]["prompt"] and raw["seed"]==rows[j]["seed"]
                assert texts[0]==rows[j]["first_draw"] and texts[ids["joint"]]==rows[j]["ending"]
                assert len(texts)==len(side["labels"])==32 and side["key"]=="AB"[j]
                assert all(side["selected"][k]==side["labels"][pos] for k,pos in ids.items())
                choices.append(dict(text=texts,grade=side["labels"],indices=ids,usable=side["usable"]))
            data["pool"]=choices
            data["recovery"]=dict(words=[c["text"][c["indices"]["recovery"]] for c in choices])
        questions.append(data)
    result=dict(rows=questions,summary=review["summary"])
    if all_outputs is not None:
        result["audit"]=audit["summary"]
    return result


def insights():
    review=OUTPUT/"ai-review/ai-review.json"
    secondary=OUTPUT/"ai-screens/extra/ratings.json"
    if not (review.exists() and secondary.exists()):
        return None
    first=json.loads(review.read_text())
    second=json.loads(secondary.read_text())
    assert not {r["story"] for r in first["items"]}&{r["story"] for r in second["items"]}
    timing=json.loads((OUTPUT/"confirmation/output/latency.json").read_text())
    times=timing["runs"]["final"]
    result=dict(device=timing["device"],latency={k:round(v["median_ms"]) for k,v in times.items()},
                panels=[],cases={},grades={})
    for title,caption,group,arms in (
        ("Does the ending work?","The same 64 openings for all three methods. The draft control sees most of the real ending.",
         first,("single","selected","draft_3")),
        ("Does text ranking help?","A separate set of 64 openings. Both text selectors use the same classifier scores.",
         second,("selected","verified8","verified"))):
        counts={}
        for name in arms:
            grade=[r["ratings"][name] for r in group["items"]]
            passed=sum(v>=2 for v in grade)
            assert len(grade)==64 and group["summary"][name]["usable"]==passed
            counts[name]=dict(n=len(grade),usable=passed,natural=grade.count(3))
        result["panels"].append(dict(title=title,caption=caption,counts=counts))
        for r in group["items"]:
            result["grades"][str(r["story"])]=r["ratings"]
    for key,condition in [
        ("benefit",lambda g:g["selected"]>=2 and g["single"]<2),
        ("failure",lambda g:g["selected"]<2 and g["draft_3"]>=2),
        ("tie",lambda g:g["selected"]>=2 and g["draft_3"]>=2)]:
        result["cases"][key]=[r["story"] for r in first["items"] if condition(r["ratings"])]
    supplement=OUTPUT/"matched/report.json"
    complete=OUTPUT/"ai-pool/report.json"
    used={r["story"] for review in (first,second) for r in review["items"]}
    if supplement.exists():
        report=json.loads(supplement.read_text())
        matched=[r["story"] for r in report["items"]]
        assert len(set(matched))==len(matched)==96 and used.isdisjoint(matched)
        used.update(matched)
        result["cases"]["matched"]=matched
        for r in report["items"]:
            result["grades"][str(r["story"])]=r["ratings"]
        counts={}
        for key in ("selected","verified","draft_3","fused_5"):
            counts[key]={name:report["summary"][key][name] for name in ("n","usable","natural")}
            assert counts[key]["usable"]==sum(r["ratings"][key]>=2 for r in report["items"])
        result["panels"].append(dict(title="When both endings fit",counts=counts,
            caption="Supplementary check on 96 other openings. The full opening and human ending fit the shorter context. Both draft models receive a corrupted copy of the answer."))
    if complete.exists():
        report=json.loads(complete.read_text())
        pool_rows=report["items"]
        for r in pool_rows:
            result["grades"][str(r["story"])]=r["chosen"]
        assert len(pool_rows)==12 and used.isdisjoint(r["story"] for r in pool_rows)
        summary=report["summary"]
        result["cases"]["missed"]=[r["story"] for r in pool_rows if r["best"]>=2>r["chosen"]["selected"]]
        result["cases"]["pool"]=[r["story"] for r in pool_rows]
        counts={}
        for key in ("single","selected","verified8","verified"):
            choices=[r["chosen"][key] for r in pool_rows]
            counts[key]=dict(n=len(choices),usable=sum(v>=2 for v in choices),natural=choices.count(3))
        result["panels"].append(dict(title="Was a better choice available?",counts=counts,
            caption=f"All 32 candidates were read in random order for each of 12 further openings. {summary['any_usable']} pools contained a plausible ending. The primary selector missed one in {len(result['cases']['missed'])} pools."))
    diagnostic=OUTPUT/"ai-mechanism/report.json"
    if diagnostic.exists():
        audit=json.loads(diagnostic.read_text())
        others={r["story"] for r in audit["items"]}
        pool_ids=set(result["cases"].get("pool",[]))
        assert len(others)==276 and others.isdisjoint(used|pool_ids)
        assert used|pool_ids|others==set(range(1,513))
        result["contrast"]=dict(n=audit["openings"],rows={})
        for arm,stats in audit["contrasts"].items():
            changed=[r["story"] for r in audit["items"] if r["key"][arm]!=r["key"]["selected"]]
            assert len(changed)==stats["different_texts"]
            assert stats["higher"]+stats["lower"]+stats["tied"]==len(others)
            result["cases"]["audit_"+arm]=changed
            result["contrast"]["rows"][arm]={k:stats[k] for k in ("higher","lower","tied")}
    result["paired"]=paired_prompts()
    return result


def final_view():
    scores=OUTPUT/"final-scores"
    lock=json.loads((OUTPUT/"protocol.json").read_text())
    n=lock["draws"]
    rule=lock["selection"]
    method=lock["method_parameters"]
    note=RULES[rule][1]
    keys=["selected","single","draft_3","reference","verified","verified8","draft_5","clean_draft",
          "gaussian","conditional","best4","best8","best16","no_support","no_flow",
          "unadjusted_prior","nearest","rerank_no_flow","rerank_no_support"]
    updates={
        "selected":(f"Selected from {n}","Prompt only",f"The primary method {note}. It selects one continuous candidate before the final word decision."),
        "verified":("Text classifier · all","Text ranked",f"The optional Skywork sequence classifier scores all {n} finished endings. It selects an unchanged candidate. This uses additional computation and sees decoded text."),
        "verified8":("Text classifier · eight","Text ranked","The same scores are restricted to the eight highest combined-reader candidates. Only the eligible pool changes."),
        "no_support":("Original decoder scores","Control","Same winner and flow. Remove the extra word-embedding evidence at final readout. The selected index stays fixed."),
        "no_flow":("Without metric flow","Control","Keep the winner and the adjusted readout, and omit both flow steps. This isolates the readout effect at a fixed candidate."),
        "rerank_no_flow":("Rank without flow","Control","Remove both metric-flow steps for every candidate and run the original selection rule again. The winner can change."),
        "rerank_no_support":("Rank without adjustment","Control","Remove the extra word-embedding evidence for every candidate and run the original selection rule again. The winner can change."),
        "unadjusted_prior":("Unrefined decoder","Control","Same winner. Decode the initial Stage 1 latents without metric updates or additional embedding evidence."),
        "nearest":("Nearest vectors","Diagnostic","Project the winning internal word mixtures to their closest vocabulary vectors. This diagnostic is computed after selection, and never enters generation."),
    }
    for length in (4,8,16):
        updates[f"best{length}"]=(f"Selected from {length}","Prompt only",f"The primary selector gets only the first {length} candidates from the same ordered sample.")
    names=json.loads((scores/"scores.json").read_text())["summary"]
    for k,(label,desc) in RULES.items():
        if k==rule or "alt_"+k not in names:
            continue
        keys.append("alt_"+k)
        updates["alt_"+k]=(label,"Prompt only",f"This alternative selector {desc}. The {n} candidates are identical across rules.")
    assert set(names)==set(keys),(set(names)-set(keys),set(keys)-set(names))
    supplement=OUTPUT/"matched/scores"
    if (supplement/"review.json").exists():
        keys.insert(keys.index("draft_5"),"fused_5")
        updates["fused_5"]=("Joint model · 5% deletion","Assisted","Supplementary comparison. The earlier 32-slot checkpoint gets a corrupted answer and its visible length. It uses 16 metric-flow steps, the joint decoder and an auxiliary readout.")
    else:
        assert not (OUTPUT/"matched/report.json").exists()
        supplement=None
    lede=(f"All {len(json.loads((scores/'review.json').read_text())['selected'])} openings were reserved before model selection. "
          f"The main result uses {n} candidates. The single draw shows what the same model did before ranking.")
    steps=method["steps"]+4*method.get("sweeps",0)
    explanation=""
    if method["method"]=="events":
        d=method["delay"]
        if d==steps//3:
            explanation="The three sentences are scheduled sequentially. Word updates within each sentence run together. "
        elif d:
            explanation=f"Sentence updates start {d} rounds apart. All three sentences share the same bidirectional context and the updates overlap. "
        else:
            explanation="All three sentences start together and share the same update window. "
        if lock["kaggle"].get("adapted"):
            explanation+="The prior received extra training on overlapping masks. "
    setup=(f"The model receives two English sentences and noise. It predicts its own sentence lengths and updates soft word mixtures in {steps} bidirectional passes. "
           f"{explanation}The frozen encoder maps them to latents. Two metric-flow steps precede a parallel decoder with extra evidence from the mixtures. "
           f"The primary selector {note}. The human ending is attached after generation. "
           "The draft controls are given most or all of the original ending, and use different context limits. "
           "The samples appear as decoded, including any awkward wording.")
    folder=OUTPUT/"confirmation/output"
    rows=json.loads((folder/"confirm-final.json").read_text())
    ranked=json.loads((folder/"confirm-extra-final.json").read_text())
    pools=[]
    for row,extra in zip(rows,ranked,strict=True):
        primary=row["objectives"][rule]
        assert row["prompt"]==extra["prompt"]
        assert max(range(n),key=primary.__getitem__)==row["indices"]["selected"]
        assert extra["index"] in extra["pool"]
        pools.append(dict(prompt=row["prompt"],words=row["candidates"],
                     first=0,selected=row["indices"]["selected"],text_choice=extra["index"],
                     shortlist=extra["pool"][:8],text_eight=extra["index8"],scores=primary))
    info=insights()
    if (OUTPUT/"ai-pool/report.json").exists():
        for item in json.loads((OUTPUT/"ai-pool/report.json").read_text())["items"]:
            group=pools[item["story"]-1]
            grades=item["ratings"]
            assert len(grades)==len(group["words"]) and all(g in (0,1,2,3) for g in grades)
            for arm,field in (("selected","selected"),("single","first"),("verified","text_choice"),("verified8","text_eight")):
                assert group[field]==item["indices"][arm] and grades[group[field]]==item["chosen"][arm]
            group["grades"]=grades
    date = "18–19 Dec 2026" if (info or {}).get("paired") and "audit" in info["paired"] else "18 Dec 2026"
    make(scores,OUTPUT/"DraftFree.html","selected","draft_3","Held-out comparison",lede,setup,keys,updates,pools,info,supplement,
         date=date)


if __name__=="__main__":
    final_view()
