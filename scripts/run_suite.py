"""Run the experiment grid.

Each run is a separate OS process with its own thread budget, so a single
``--jobs`` setting fully describes the machine load:

    uv run python scripts/run_suite.py --profile main --jobs 4 --threads 3

Specs are committed under ``results/specs/`` and logs under ``results/logs/``.
Runs whose output JSON already exists are skipped unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helix.grid import all_runs  # noqa: E402


def prepare(runs: list[dict], force: bool, only: str | None) -> list[dict]:
    (ROOT / "results/specs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/raw").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/logs").mkdir(parents=True, exist_ok=True)
    out = []
    for spec in runs:
        rid = spec["run_id"]
        if only and not re.search(only, rid):
            continue
        path = ROOT / "results/specs" / f"{rid}.json"
        path.write_text(json.dumps(spec, indent=1))
        if (ROOT / "results/raw" / f"{rid}.json").exists() and not force:
            print(f"skip (exists): {rid}")
            continue
        out.append(spec)
    return out


def launch(spec: dict, threads: int, device: str) -> tuple[str, float, int]:
    rid = spec["run_id"]
    log = ROOT / "results/logs" / f"{rid}.log"
    env = dict(os.environ)
    env.update(
        HELIX_THREADS=str(threads),
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        TOKENIZERS_PARALLELISM="false",
        # Long-sequence evaluation allocates a (batch, heads, T, T) score
        # tensor; several concurrent runs can fragment 8 GB of VRAM. This costs
        # nothing and removes a whole class of spurious OOM.
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    t0 = time.time()
    with open(log, "w") as fh:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "helix.train",
                "--spec",
                str(ROOT / "results/specs" / f"{rid}.json"),
                "--out",
                str(ROOT / "results/raw" / f"{rid}.json"),
                "--threads",
                str(threads),
                "--device",
                device,
            ],
            cwd=ROOT,
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
    return rid, time.time() - t0, proc.returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--profile", default="main", choices=["smoke", "pilot", "main", "copy_len"]
    )
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--only", default=None, help="regex on run_id")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--steps", type=int, default=None, help="override steps for every run")
    args = ap.parse_args(argv)

    runs = all_runs(args.profile)
    if args.steps:
        for spec in runs:
            spec["train"]["steps"] = args.steps
            spec["tags"]["tag"] = (spec["tags"].get("tag") or "") + f"n{args.steps}"
            spec["run_id"] = spec["run_id"] + f"__n{args.steps}"
    runs = prepare(runs, args.force, args.only)
    print(f"{len(runs)} runs, jobs={args.jobs}, threads/run={args.threads}, device={args.device}")
    if args.dry_run or not runs:
        return 0

    t0 = time.time()
    failures = []
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(launch, s, args.threads, args.device): s for s in runs}
        for fut in cf.as_completed(futs):
            rid, dt, rc = fut.result()
            status = "ok" if rc == 0 else f"FAIL rc={rc}"
            if rc != 0:
                failures.append(rid)
            print(f"  {status:9s} {rid:52s} {dt:6.0f}s", flush=True)
    total = time.time() - t0
    print(f"\n{len(runs) - len(failures)}/{len(runs)} ok in {total/60:.1f} min")
    if failures:
        print("failures:\n  " + "\n  ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
