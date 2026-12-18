"""Create private scoring notebooks from explicit locked settings."""
from build import build, HERE, pilot_modules

SOURCES=["lifatsas/draftfree-embedding-prior","lifatsas/draftfree-story-judge"]
DEV = {"split":"dev","seed":8671,"trace":True,"soft_cap":1460,
       "methods":{"spaced":16,"base":16,"fast":16,"strong":16,"steady":16}}


def bundle(settings, name, title, dest):
    modules = pilot_modules()
    for stem in ("continuous","stories","quality","parallel","train_continuous","rank_run"):
        modules[stem+".py"] = (HERE/(stem+".py")).read_text()
    if dest!="study":
        modules["reconsider.py"]=(HERE/"reconsider.py").read_text()
    else:
        # Keep the submitted first study reproducible even after adding new recipes.
        import json
        archived=HERE/"study/draftfree-sampling-study.ipynb"
        if archived.exists():
            for c in json.loads(archived.read_text())["cells"]:
                header,_,body="".join(c["source"]).partition("\n")
                if header=="%%writefile parallel.py":
                    modules["parallel.py"]=body
    source = "from rank_run import experiment\nexperiment("+repr(settings)+")\n"
    build(name,title,modules,source,HERE/dest,sources=SOURCES)


if __name__=="__main__":
    bundle(DEV,"draftfree-sampling-study","DraftFree Sampling Study","study")
