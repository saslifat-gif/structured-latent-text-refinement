"""Check whether reconsidering uncertain soft positions helps on development only."""
from build_selection import bundle

RECHECK = {"split":"dev","seed":8671,"trace":True,"soft_cap":1050,
           "methods":{"review":16,"twice":16,"cascade":16,"quick":16}}

if __name__=="__main__":
    bundle(RECHECK,"draftfree-context-check","DraftFree Context Check","context")
