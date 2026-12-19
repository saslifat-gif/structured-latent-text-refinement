"""Build a standalone reader with blind comparison and local JSON ratings."""
from hashlib import sha256
import json
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
OUTPUT=HERE.parents[1]/"results/draftfree/2026-12-18"

METHODS={
    "gaussian": ("Gaussian start","Prompt only","The 1,500-step DraftFree pilot starts its eight-step flow from independent Gaussian noise. There is no initial continuation."),
    "conditional": ("Learned Gaussian","Prompt only","A cross-attention network predicts a mean and noise scale for every position from the prompt. It is frozen before the same 1,500 flow updates."),
    "prior_only": ("Prior alone","Prompt only","Decoded directly from the initial distribution with no flow update."),
    "prior_mean_flow": ("No noise","Prompt only","The conditional mean alone initializes the flow. Repeated pronouns illustrate why low perplexity cannot establish quality."),
    "conditional_shuffled": ("Wrong opening","Control","The learned Gaussian model receives a different prompt from the same batch, with noise fixed. Scores use the original prompt."),
    "oracle": ("Stage 1 oracle","Assisted","The Stage 1 decoder receives the true ending encoded in a 32-slot suffix. This tests reconstruction only."),
    "stage1_oracle": ("Stage 1 oracle","Assisted","The Stage 1 decoder sees the latent representation of the real continuation. This measures reconstruction."),
    "reference_32": ("Capped reference","Human","The human ending after WordPiece tokenization, capped at 31 word pieces plus a separator."),
    "full_reference": ("Human ending","Human","The original full continuation. The reference need not be the only plausible ending."),
    "reference": ("Human ending","Human","The original continuation of the story, without truncation."),
    "draft_5": ("Draft · 5% deletion","Assisted","The published 32-slot DraftPrior receives the answer with a 5% deletion probability on eligible word pieces. It uses the visible draft length."),
    "draft_3": ("Draft · 3% deletion","Assisted","The published 64-slot DraftPrior receives the answer with a 3% deletion probability on eligible word pieces. It uses the visible draft length."),
    "clean_draft": ("Clean draft","Assisted","The 64-slot DraftPrior receives the entire real ending before latent noise is added. Treat this as a reconstruction control."),
    "embedding": ("Embedding prior","Prompt only","A separate pretrained BERT learns continuous parallel denoising and three sentence lengths. The frozen decoder reads the result after two local metric-flow steps."),
    "single": ("Single sample","Prompt only","The first sample from the same generator and noise schedule as the selected result. It receives no ranking advantage."),
    "selected": ("Selected sample","Prompt only","The selector compares candidate states for story consistency, unlikely words and repetition. It can choose an existing result. It never edits the wording."),
    "shuffled": ("Wrong opening","Control","The generator sees a different prompt with the same noise. Scoring still uses the original prompt."),
    "no_layout": ("No boundary signal","Prompt only","The embedding generator uses its own predicted length without per-position sentence signals."),
    "fast8": ("Eight passes","Prompt only","Eight parallel updates in the embedding prior, with the same local flow."),
    "unguided": ("No guidance","Prompt only","The model uses contextual predictions directly, without classifier-free guidance."),
    "second_seed": ("Second seed","Prompt only","An independent sample from the same generator on the same prompt."),
    "joint4": ("Best of four","Prompt only","The selector chooses from the first four generated candidates."),
    "joint8": ("Best of eight","Prompt only","The selector chooses from the first eight generated candidates."),
    "coherence": ("Coherence selector","Prompt only","The coherence model scores candidate states with structural checks, without ELECTRA."),
    "fluency": ("Fluency selector","Prompt only","ELECTRA scores candidate states with structural checks, without the coherence classifier."),
}


def make(directory,dest,main,secondary,label,lede,setup,keys=None,updates=None,pools=None,insights=None,
         supplement=None, date="18 Dec 2026"):
    scores=json.loads((directory/"scores.json").read_text())
    sets=json.loads((directory/"review.json").read_text())
    overlap=json.loads((directory/"overlap.json").read_text())["metrics"]
    summaries=scores["summary"]
    if supplement is not None:
        separate=json.loads((supplement/"scores.json").read_text())
        other_rows=json.loads((supplement/"review.json").read_text())
        other_audit=json.loads((supplement/"overlap.json").read_text())["metrics"]
        assert all(separate[k]==scores[k] for k in ("n","prompt_hash","models"))
        assert set(other_rows)==set(other_audit)==set(separate["summary"])
        assert set(other_rows).isdisjoint(sets)
        sets.update(other_rows)
        overlap.update(other_audit)
        summaries.update(separate["summary"])
    specs={**METHODS,**(updates or {})}
    order=keys or list(sets)
    assert main in order and secondary in order and main!=secondary
    data=dict(key=scores["prompt_hash"],date=date,main=main,default=[main,secondary],
              methods={},rows=[],label=label,lede=lede,setup=setup)
    if insights is not None:
        data["insights"]=insights
    for k in order:
        name,group,note=specs[k]
        data["methods"][k]=dict(name=name,group=group,description=note,
                                summary={**summaries[k],**overlap[k]})
    rng=random.Random(713)
    ref=sets.get("reference",sets.get("full_reference"))
    assert ref is not None
    for i in range(scores["n"]):
        p=ref[i]["prompt"]
        values={}
        for k in order:
            sample=sets[k][i]
            assert sample["prompt"]==p
            values[k]={key:sample[key] for key in (
                "text","words","semantic_win","adjacent","repeated_4","repeated_bigram","terminal",
                "prompt_5gram","training_8")}
            values[k]["semantic_win"]=round(values[k]["semantic_win"],6)
        data["rows"].append(dict(prompt=p,flip=rng.random()<.5,reference=ref[i]["text"],values=values))
        if pools is not None:
            group=pools[i]
            assert p==group["prompt"] and group["words"][group["first"]]==sets["single"][i]["text"]
            assert group["words"][group["selected"]]==sets["selected"][i]["text"]
            assert group["words"][group["text_choice"]]==sets["verified"][i]["text"]
            data["rows"][-1]["pool"]={k:v for k,v in group.items() if k!="prompt"}
    # Match imports to the same prompts and generated endings, even when choices are reordered.
    digest=sha256()
    for row in data["rows"]:
        digest.update(json.dumps([row["prompt"],sorted((k,v["text"]) for k,v in row["values"].items())]).encode())
    data["edition"]=digest.hexdigest()
    raw=json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    template=(HERE/"viewer.html").read_text()
    assert template.count("__DATA__")==1 and json.loads(raw)==data
    out=template.replace("__DATA__",raw)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(out)
    print(dest,len(data["rows"]),"prompts",len(order),"methods",sha256(out.encode()).hexdigest())


def first():
    make(OUTPUT/"compare1",OUTPUT/"Gaussian-study.html","conditional","gaussian",
         "Initialization study",
         "Both flow models use the same 16,000 stories and 1,500 flow updates. The conditional start also has 1,000 prior-fitting updates.",
         "This controlled comparison uses the original 128 ROCStories prompts. The prior sees only the prompt. The Stage 1 oracle receives the answer for diagnosis. Noisy starts improve variety, but most resulting continuations remain incoherent.")


def expanded():
    updates={"prior_only":("Without flow","Prompt only","The same continuous prior states pass through the frozen Stage 1 encoder and decoder with no metric updates.")}
    keys=["embedding","prior_only","gaussian","conditional","draft_5","draft_3","clean_draft",
          "shuffled","second_seed","unguided","no_layout","fast8","stage1_oracle","reference_32","reference"]
    make(OUTPUT/"pilot-scores",OUTPUT/"Pilot.html","embedding","gaussian","Pilot comparison",
         "The new prior produced three stops in all 128 cases. Read the examples for repetition, factual errors and missing connections between events.",
         "The original 128 prompts are reused here. A fine-tuned BERT uses 18 rounds to predict soft word mixtures in parallel. It sees the opening and its own predicted sentence lengths. Frozen Stage 1 encodes these vectors, two metric-flow steps refine the latent state and the decoder produces all words together. The new prior also uses more stories and training steps, so the overall improvement cannot be attributed to any one component.",
         keys=keys,updates=updates)


if __name__=="__main__":
    first()
    if (OUTPUT/"pilot-scores/review.json").exists():
        expanded()
