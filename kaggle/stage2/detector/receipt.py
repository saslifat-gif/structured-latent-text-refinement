"""Verify the private detector notebook and aggregate the eleven session logs."""
from hashlib import sha256
import json
from pathlib import Path
import sys

STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE))
from receipts import cell_code, digest, LIMIT, OUT
from readings import freeze, read

RUN = OUT.parent / "2026-12-19/detector"


def main():
    previous = read(OUT / "run-receipts.json")["runs"]
    assert len(previous) == 10 and all(r["is_private"] for r in previous)
    a = read(RUN / "submission/kernel-metadata.json")
    b = read(RUN / "remote/kernel-metadata.json")
    assert b["id"] == a["id"] == "lifatsas/draftfree-token-detector"
    assert b["is_private"] is True and b["enable_gpu"] is True and b["machine_shape"] == "NvidiaTeslaT4"
    assert all(a[k] == b[k] for k in ("kernel_sources", "dataset_sources", "enable_internet"))
    code = cell_code(RUN / "submission" / a["code_file"])
    assert code == cell_code(RUN / "remote" / b["code_file"])
    output = RUN / "output"
    log = output / "draftfree-token-detector.log"
    lines = read(log)
    seconds = max(float(line["time"]) for line in lines)
    summary = read(output / "summary.json")
    steps = summary["config"]["steps"]
    assert str(steps) in summary["benchmark"] and steps > summary["config"]["skipped"]
    assert any(f"Final saved {steps} " in row["data"] for row in lines)
    assert any("Completed bounded training" in row["data"] for row in lines)
    earlier = sum(r["gpu_session_seconds"] for r in previous)
    assert earlier + seconds < LIMIT
    info = dict(id=b["id"], version=1, kernel_id=b["id_no"], image=b["docker_image"], private=True,
                hardware=b["machine_shape"], kernel_sources=b["kernel_sources"],
                code_sha256=sha256(json.dumps(code).encode()).hexdigest(),
                files_sha256={p.name: digest(p) for p in (output / "detector.pt", output / "summary.json", log)},
                steps=steps, gpu_session_seconds=seconds, previous_sessions=len(previous),
                previous_seconds=earlier, total_seconds=earlier + seconds, limit_seconds=LIMIT,
                previous_receipt_sha256=digest(OUT / "run-receipts.json"),
                note="Maximum log timestamp per session, summed across overlapping sessions. "
                     "The earlier pilot is outside the authorized series. The service's billed time can differ.")
    freeze(RUN / "receipt.json", info)
    print("Private T4. Exact notebook match.", steps, "steps")
    print("New / total logged seconds", seconds, info["total_seconds"])
    print("Adapter SHA-256", info["files_sha256"]["detector.pt"])


if __name__ == "__main__":
    main()
