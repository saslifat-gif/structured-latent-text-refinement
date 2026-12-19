"""Small, private code release. Only the remote runner ever hashes the original weights."""
from hashlib import sha256
import json
import re
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
ROOT = STAGE.parents[1]
sys.path.insert(0, str(STAGE))
from archive import file_list, permitted

TODAY = ROOT / "results/draftfree/2026-12-19"
RUN = TODAY / "detector"
PREFIX = "DraftFree/"
DEST = TODAY / "DraftFree-cloud-source.zip"


def files():
    paths = set(file_list())
    for folder in (HERE, STAGE / "detector", STAGE / "diffusion"):
        paths.update(p for p in folder.iterdir() if p.suffix in {".md", ".py", ".cjs", ".html"})
    paths.update([STAGE / "protocol.json", TODAY / "DraftFree-Colab.ipynb",
                  RUN / "submission/draftfree-token-detector.ipynb", RUN / "submission/kernel-metadata.json",
                  RUN / "receipt.json", RUN / "output/summary.json"])
    return paths


def check_file(name, data):
    if name == str((RUN / "receipt.json").relative_to(ROOT)):
        r = json.loads(data)
        assert r["private"] is True and r["total_seconds"] <= r["limit_seconds"]
    elif name == str((RUN / "output/summary.json").relative_to(ROOT)):
        assert set(json.loads(data)) == {"config", "seconds", "benchmark"}
    else:
        assert permitted(name, data)
    assert len(data) < 500_000 and not re.search(rb"/Users/[a-zA-Z0-9._-]+/", data), name
    assert not any(k in name for k in ("/picks/", "/cases/", "/generated/", "/scored/"))


def verify(path):
    with ZipFile(path) as z:
        manifest = json.loads(z.read(PREFIX + "SHA256.json"))
        assert len(manifest) + 1 == len(z.namelist()) == len(set(z.namelist()))
        for name, expected in manifest.items():
            actual = z.read(PREFIX + name)
            check_file(name, actual)
            assert sha256(actual).hexdigest() == expected
        assert manifest["kaggle/stage2/protocol.json"] == manifest["results/draftfree/2026-12-18/protocol.json"]
        lock = json.loads(z.read(PREFIX + "kaggle/stage2/protocol.json"))
        for filename, digest in lock["source_hashes"].items():
            assert manifest["kaggle/stage2/" + filename] == digest
        folder = "results/draftfree/2026-12-19/detector/"
        receipt = json.loads(z.read(PREFIX + folder + "receipt.json"))
        assert manifest[folder + "output/summary.json"] == receipt["files_sha256"]["summary.json"]
        submission = json.loads(z.read(PREFIX + folder + "submission/draftfree-token-detector.ipynb"))
        code = ["".join(c["source"]).strip() for c in submission["cells"]]
        assert sha256(json.dumps(code).encode()).hexdigest() == receipt["code_sha256"]
        assert json.loads(z.read(PREFIX + folder + "submission/kernel-metadata.json"))["is_private"] is True
    print("Verified", len(manifest), "files", sha256(path.read_bytes()).hexdigest())


def build():
    contents = {}
    for p in files():
        assert p.is_file() and not p.is_symlink() and p.stat().st_size < 500_000
        name = p.relative_to(ROOT).as_posix()
        data = p.read_bytes()
        check_file(name, data)
        contents[name] = data
    contents["README.md"] = ("""# DraftFree · Colab and Kaggle

Open the [Colab instructions](kaggle/stage2/colab/README.md) or the [training notes](kaggle/stage2/detector/README.md).
The private Colab notebook and the verified Kaggle submission are under `results/draftfree/2026-12-19`.
Weights, raw evaluation texts and scores assigned to individual stories are kept separately.

Verify this release with `python3 kaggle/stage2/colab/cloud_archive.py /path/to/DraftFree-cloud-source.zip`.
""").encode()
    manifest = {k: sha256(v).hexdigest() for k, v in contents.items()}
    contents["SHA256.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    tmp = DEST.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w") as z:
        for key, data in sorted(contents.items()):
            info = ZipInfo(PREFIX + key, date_time=(2026, 12, 19, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
    verify(tmp)
    tmp.replace(DEST)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        verify(Path(sys.argv[1]))
    else:
        build()
