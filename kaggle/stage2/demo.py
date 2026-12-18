"""Run DraftFree on an English opening. No target ending or dataset lookup."""
import argparse
import json
import os
import secrets
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")

from runtime import OUT, STAGE1, weights, freeze
from sample import Generator
from quality import StoryJudge, electra_model, ELECTRA, ELECTRA_REV
from continuous import REV
from parallel import Pipeline
from fusion import POLICIES as RECIPES
from selection import run_batch, POLICIES
from events import PLANS
from reader import Reader
from stories import REVISION
import torch
from transformers import BertModel, AutoTokenizer

OPTIONS=(1,4,8,16,32)
HELP=(
    "Enter one or two short English sentences.\n"
    "/again       Generate another ending for the last opening\n"
    "/repeat      Use the last opening and seed again\n"
    "/choices 5   Read the top five from the last run without generating again\n"
    "/compare     Show or hide the first unranked draw\n"
    "/draws 4     Choose 1, 4, 8, 16 or 32 candidates\n"
    "/seed 42     Set the next seed, or use /seed random\n"
    "/settings    Show the active model and controls\n"
    "/quit        Exit. No prompt history is written to disk."
)


def defaults():
    lock = OUT/"protocol.json"
    if lock.is_file():
        data = json.loads(lock.read_text())
        return data["method"],data["draws"],data["selection"],data["weight"]
    return "base",16,"joint",14


def pipeline(draws, mode, device="cpu", stage1=STAGE1,method=None,original=False):
    """Read model weights only. There is no path from prompts to cached examples."""
    g = Generator("embedding",device,stage1=stage1)
    method=method or defaults()[0]
    adapted=False
    if method in PLANS and not original and (OUT/"protocol.json").is_file():
        protocol=json.loads((OUT/"protocol.json").read_text())
        if protocol["kaggle"].get("adapted"):
            saved=weights(OUT/"events/output/events.pt")
            for k in ("generator_sha256","judge_sha256","reader_sha256"):
                if saved["config"][k]!=protocol[k]:
                    raise ValueError("The mask-adapted prior expects a different base checkpoint.")
            g.prior.load_state_dict(saved["prior"],strict=True)
            assert torch.equal(g.prior.net.get_input_embeddings().weight,g.encoder.get_input_embeddings().weight)
            del saved
            adapted=True
    judge,elec = None,None
    if draws>1 and mode in ("joint","coherence","blend","detail","clarity","masked"):
        saved = weights(OUT/"judge/output/judge.pt")
        config = saved["config"]
        if config["bert"]!=REV or config["data"]!=REVISION:
            raise ValueError("The training versions of the judge and generator differ.")
        judge = StoryJudge(BertModel(g.encoder.config))
        judge.load_state_dict(saved["judge"],strict=True)
        freeze(judge,g.device)
        del saved
    if draws>1 and mode in ("joint","fluency","blend","detail","clarity","masked"):
        tok = AutoTokenizer.from_pretrained(ELECTRA,revision=ELECTRA_REV,local_files_only=True)
        if g.tok.get_vocab()!=tok.get_vocab():
            raise ValueError("ELECTRA and BERT need identical vocabularies.")
        elec=freeze(electra_model(offline=True),g.device)
    pipe=Pipeline(g.tok,g.encoder,g.decoder,g.prior,g.bridge,judge,elec)
    pipe.adapted=adapted
    if draws>1 and mode=="masked":
        from consistency import prediction_head
        pipe.prediction_head=prediction_head(g.encoder,offline=True)
    pipe.reader=None
    if draws>1 and mode in ("reader","blend","detail"):
        saved=weights(OUT/"reader/output/reader.pt")
        if saved["config"]["bert"]!=REV or saved["config"]["data"]!=REVISION:
            raise ValueError("The training versions of the reader and generator differ.")
        reader=Reader(BertModel(g.encoder.config))
        reader.load_state_dict(saved["reader"],strict=True)
        pipe.reader=freeze(reader,g.device)
    return pipe


def ordered_choices(row,mode):
    """Inspect completed candidates after the primary choice. Draw numbers start at one."""
    words=row["candidates"]
    if len(words)==1:
        return [dict(draw=1,ending=words[0])]
    scores=row["objectives"][mode]
    assert len(scores)==len(words)
    order=sorted(range(len(words)),key=lambda j:-scores[j])
    assert order[0]==row["indices"][mode+str(len(words))]
    return [dict(draw=j+1,ending=words[j],score=scores[j]) for j in order]


def choice_text(choices):
    return "\n\n".join(f'{i}. Draw {r["draw"]}   ·   {r["ending"]}' for i,r in enumerate(choices,1))


def continue_story(model,prompt,seed,draws,method,mode,compare=False,weight=14,text_scorer=None,top=1,
                   shortlist_only=False):
    prompt = " ".join(prompt.split())
    if not prompt:
        raise ValueError("Enter one or two opening sentences.")
    count = len(model.tok.encode(prompt,add_special_tokens=False))
    if count>30:
        raise ValueError(f"This opening uses {count} word pieces. Please shorten it to 30 or fewer.")
    start=time.monotonic()
    modes = (mode,) if draws>1 else ()
    if shortlist_only and text_scorer is None:
        raise ValueError("Shortlist ranking requires a text scorer.")
    if text_scorer is not None:
        if draws<8:
            raise ValueError("The terminal classifier needs at least eight candidates.")
        modes=tuple(dict.fromkeys((mode,"blend")))
    if not 1<=top<=32:
        raise ValueError("Choose between 1 and 32 ranked results.")
    row, = run_batch(model,model.reader,[prompt],method=method,seed=seed,offset=0,
                    draws=draws,weight=weight,selection=mode,modes=modes,audit=top>1 or text_scorer is not None)
    key = f"{mode}{draws}" if draws>1 else "single"
    data = dict(prompt=prompt,ending=row[key],seed=seed,recipe=method,draws=draws,
                mode=mode if draws>1 else "none",selected_index=row["indices"][key]+1,weight=weight,
                adapted=getattr(model,"adapted",False),
                seconds=round(time.monotonic()-start,3))
    if compare:
        data["first_draw"] = row["single"]
    if top>1:
        data["choices"]=ordered_choices(row,mode)[:top]
        assert data["choices"][0]["ending"]==data["ending"]
    if text_scorer is not None:
        from verifier import contenders,choose,classify
        start=time.monotonic()
        limit=8 if shortlist_only else draws
        group=contenders(prompt,row["candidates"],row["objectives"]["blend"],limit)
        scores=classify(*text_scorer,[group],batch=8)
        result,=choose([group],scores)
        assert result["verified"]==row["candidates"][result["index"]]
        data.update(text_scored=len(scores),text_seconds=round(time.monotonic()-start,3))
        if shortlist_only:
            data.update(shortlist_choice=result["verified"],shortlist_index=result["index"]+1)
        else:
            data.update(text_choice=result["verified"],text_index=result["index"]+1)
        if "verified8" in result:
            assert result["verified8"]==row["candidates"][result["index8"]]
            data.update(shortlist_choice=result["verified8"],shortlist_index=result["index8"]+1)
    return data


def main():
    recipe,draws,mode,weight = defaults()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("opening",nargs="?",help="Enclose the opening in quotes. Leave it out for interactive mode.")
    ap.add_argument("--recipe",choices=list(RECIPES),default=recipe)
    ap.add_argument("--mode",choices=(*POLICIES,"structure","clarity","masked"))
    ap.add_argument("--original-prior",action="store_true",help="Disable any extra sentence-mask adaptation.")
    ap.add_argument("--draws",type=int,choices=OPTIONS,default=draws)
    ap.add_argument("--weight",type=int,choices=[0,14,32],default=weight,help="Soft readout weight. Zero uses the unchanged decoder.")
    ap.add_argument("--seed",type=int,help="Defaults to a fresh random seed.")
    ap.add_argument("--compare",action="store_true",help="Also show the first unranked draw.")
    ap.add_argument("--top",type=int,default=1,metavar="N",help="Show up to N results in primary rank order, including the winner.")
    scoring=ap.add_mutually_exclusive_group()
    scoring.add_argument("--text-choice",action="store_true",help="Separately score all finished texts with a larger offline classifier.")
    scoring.add_argument("--shortlist-only",action="store_true",help="Only score the top eight by combined reader rank with the extra classifier.")
    ap.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    ap.add_argument("--json",action="store_true",help="Emit one JSON record per story.")
    args=ap.parse_args()
    if not 1<=args.top<=32:
        ap.error("--top expects a count from 1 to 32.")
    if args.mode is None:
        args.mode="joint" if mode=="clarity" and args.recipe not in PLANS else mode
    if args.mode=="clarity" and args.recipe not in PLANS:
        ap.error("The clarity rule requires a sentence schedule such as --recipe overlap.")
    score_text=args.text_choice or args.shortlist_only
    if score_text and args.draws<8:
        ap.error("Text scoring requires --draws 8, 16 or 32.")
    from transformers.utils import logging
    logging.set_verbosity_error()
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    interactive = args.opening is None
    if interactive:
        print("\nDraftFree   ·   short English stories\n",file=sys.stderr)
        print(f"Loading locally   ·   {args.recipe}   ·   {args.draws} sample(s)", file=sys.stderr)
    # When started in single-draw mode, defer loading the rankers until requested.
    loaded_rankers=args.draws>1
    model = pipeline(args.draws,"blend" if score_text else args.mode,args.device,method=args.recipe,original=args.original_prior)
    if score_text and args.mode=="masked":
        from consistency import prediction_head
        model.prediction_head=prediction_head(model.encoder,offline=True)
    text_scorer=None
    if score_text:
        try:
            if args.device=="cpu":
                from offline_text import load_cpu
                text_scorer=load_cpu()
            else:
                from verifier import load
                text_scorer=load(args.device,offline=True)
        except OSError:
            ap.error("The Skywork checkpoint is missing locally. Use the standard demo without text scoring.")
    last = last_seed = None
    previous_choices=[]
    if interactive:
        print("Enter two short sentences. Use /choices, /again, /compare, /help or /quit.",file=sys.stderr)
    k=0
    while True:
        replay=False
        if interactive:
            try:
                print("\nOpening > ",end="",file=sys.stderr,flush=True)
                prompt=input().strip()
            except (KeyboardInterrupt,EOFError):
                break
            if prompt.lower() in ("/quit","/exit"):
                break
            if not prompt:
                continue
            command,_,arg=prompt.lower().partition(" ")
            arg=arg.strip()
            if command=="/help":
                print(HELP,file=sys.stderr)
                continue
            if command=="/choices":
                if not previous_choices:
                    print("Enter a story opening first.",file=sys.stderr)
                elif arg and arg not in {str(n) for n in range(1,33)}:
                    print("Use /choices or /choices followed by a count from 1 to 32.",file=sys.stderr)
                else:
                    view=previous_choices[:int(arg or 5)]
                    print(f"Showing {len(view)} of {len(previous_choices)} draws from seed {last_seed}.",file=sys.stderr)
                    print(choice_text(view),file=sys.stderr)
                continue
            if command=="/settings":
                flag="adapted" if model.adapted else "original"
                seed_label="random" if args.seed is None else str(args.seed+k)
                extra=" · text scoring on eight" if args.shortlist_only else " · text scoring on all" if args.text_choice else ""
                print(f"{args.recipe} · {flag} · {args.draws} draw(s) · {args.mode} · next seed {seed_label} · compare {args.compare}{extra}",file=sys.stderr)
                continue
            if command=="/compare":
                args.compare=not args.compare
                print("First draw comparison "+("on" if args.compare else "off"),file=sys.stderr)
                continue
            if command=="/seed":
                if arg=="random":
                    args.seed=None
                elif arg.isascii() and arg.isdigit() and len(arg)<=18:
                    args.seed=int(arg)
                else:
                    print("Choose /seed random or /seed followed by a nonnegative integer up to 18 digits.",file=sys.stderr)
                    continue
                k=0
                print("Next seed "+arg,file=sys.stderr)
                continue
            if command=="/draws":
                allowed=OPTIONS[2:] if score_text else OPTIONS
                if arg not in {str(v) for v in allowed}:
                    print("Choose a count from "+", ".join(map(str,allowed))+".",file=sys.stderr)
                    continue
                args.draws=int(arg)
                if not loaded_rankers and args.draws>1:
                    print("Loading the local rankers…",file=sys.stderr,flush=True)
                    del model
                    model=pipeline(args.draws,args.mode,args.device,method=args.recipe,original=args.original_prior)
                    loaded_rankers=True
                print(f"Using {args.draws} draw(s). Type /repeat to reuse the last opening and seed.",file=sys.stderr)
                continue
            if command in ("/again","/repeat"):
                if last is None:
                    print("Enter a story opening first.", file=sys.stderr)
                    continue
                prompt=last
                replay=command=="/repeat"
            elif prompt.startswith("/"):
                print("Type /help to see the available commands.",file=sys.stderr)
                continue
        else:
            prompt=args.opening
        seed = last_seed if replay else secrets.randbits(32) if args.seed is None else args.seed+k
        if interactive:
            print(f"Generating locally · {args.draws} draw(s) · seed {seed}",file=sys.stderr,flush=True)
        try:
            result=continue_story(model,prompt,seed,args.draws,args.recipe,args.mode,args.compare,args.weight,text_scorer,
                                  top=32 if interactive else args.top,shortlist_only=args.shortlist_only)
        except KeyboardInterrupt:
            if not interactive:
                raise
            print("\nGeneration stopped.",file=sys.stderr)
            continue
        except ValueError as error:
            if not interactive:
                ap.error(str(error))
            print(error,file=sys.stderr)
            continue
        if interactive:
            previous_choices=result.pop("choices")
            if args.top>1:
                result["choices"]=previous_choices[:args.top]
        if args.json:
            print(json.dumps(result, ensure_ascii=False),flush=True)
        else:
            if score_text:
                print("\nPrimary ranking")
            print("\n"+(choice_text(result["choices"]) if "choices" in result else result["ending"] or "[empty generation]"))
            if args.compare and args.draws>1:
                print("\nFirst draw   ·   "+result["first_draw"])
            print(f'\nSeed {seed}   ·   draw {result["selected_index"]} of {args.draws}   ·   {result["seconds"]:.1f} s')
            if "text_choice" in result:
                print(f'\nText ranking of {result["text_scored"]}   ·   draw {result["text_index"]}   ·   +{result["text_seconds"]:.1f} s')
                print(result["text_choice"])
            if "shortlist_choice" in result:
                timing=f'   ·   +{result["text_seconds"]:.1f} s' if args.shortlist_only else ""
                print(f'\nText ranking of eight finalists   ·   draw {result["shortlist_index"]}{timing}')
                print(result["shortlist_choice"])
        if not interactive:
            break
        last,last_seed=prompt,seed
        if not replay:
            k+=1


if __name__=="__main__":
    main()
