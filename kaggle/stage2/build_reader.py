"""Bundle a private same-prompt discrimination experiment and its frozen generator."""
from build import build,HERE,pilot_modules
from build_selection import SOURCES


def reader_modules():
    m=pilot_modules()
    for name in ("continuous","stories","quality","parallel","reconsider","train_continuous",
                 "rank_run","reader"):
        m[name+".py"]=(HERE/(name+".py")).read_text()
    return m


if __name__=="__main__":
    build("draftfree-reader","DraftFree Reader",reader_modules(),
          (HERE/"train_reader.py").read_text(),HERE/"reader",sources=SOURCES)
