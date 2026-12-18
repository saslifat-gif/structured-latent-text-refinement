"""Bundle only the development readout experiment."""
from build import build,HERE
from build_reader import reader_modules
from build_selection import SOURCES


if __name__=="__main__":
    modules=reader_modules()
    del modules["reader.py"]
    modules["fusion.py"]=(HERE/"fusion.py").read_text()
    build("draftfree-readout","DraftFree Readout",modules,
          (HERE/"run_fusion.py").read_text(),HERE/"readout",sources=SOURCES)
