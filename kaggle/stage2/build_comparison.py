"""Bundle the selector comparison or a prespecified confirmation using private notebook outputs."""
from build import build,HERE
from build_reader import reader_modules
from build_selection import SOURCES


def comparison(settings):
    modules=reader_modules()
    for stem in ("events","fusion","selection","verifier","run_selection"):
        modules[stem+".py"]=(HERE/(stem+".py")).read_text()
    sources=[*SOURCES,"lifatsas/draftfree-reader"]
    if settings.get("adapted"):
        sources.append("lifatsas/draftfree-events")
    if settings.get("context_check"):
        modules["consistency.py"]=(HERE/"consistency.py").read_text()
    code="from run_selection import experiment\nexperiment("+repr(settings)+")\n"
    if settings["split"]=="confirm":
        name,title,dest="draftfree-confirmation","DraftFree Confirmation","confirmation"
    elif settings.get("adapt_before"):
        modules["train_events.py"]=(HERE/"train_events.py").read_text()
        name,title,dest="draftfree-events","DraftFree Events","events"
    else:
        name,title,dest="draftfree-selection","DraftFree Selection","selection"
    build(name,title,modules,code,HERE/dest,sources=sources)


DEVELOPMENT=dict(split="dev",seed=8671,shortlist=8,soft_cap=1030,
    configs={name:dict(method=name,weight=14,draws=32,selection="blend")
             for name in ("base","warm","narrative")})


EVENTS=dict(split="dev",seed=8671,shortlist=0,soft_cap=1330,adapt_before="overlap",
    configs={name:dict(method=name.removeprefix("pre_"),weight=14,draws=32,selection="clarity")
             for name in ("pre_overlap","overlap","blocks","cool","open","together")})

if __name__=="__main__":
    # Preserve the first sweep exactly as submitted.
    comparison(EVENTS)
