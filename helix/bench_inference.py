"""Inference cost benchmark: state size, decode latency, peak memory.

Each (architecture, context length) pair runs in a *fresh process* so that
``ru_maxrss`` is attributable to that configuration alone.  The numbers are
measured, not derived from a formula; the analytic formula is recorded next to
the measurement so that the two can be cross-checked.

    uv run python -m helix.bench_inference --threads 4 --out results/inference.json

Weights are random: FLOPs, state size and latency do not depend on their
values, and using random weights avoids conflating inference cost with how well
a particular seed happened to train.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from .accounting import decode_macs_per_token, flops_per_token, state_bytes_per_sequence
from .config import ModelConfig
from .models.factory import build_model
from .models.lm import count_parameters

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "transformer": dict(mixer="attention", d_ff=512, pos_emb="alibi"),
    "recurrence": dict(mixer="recurrence", d_ff=448),
    "hybrid": dict(mixer="hybrid", d_ff=464, attn_every=4),
}
CONTEXTS = (128, 512, 1024, 2048, 4096)
DECODE_TOKENS = 32
PREFILL_CHUNK = 256
VOCAB = 65


def rss_mb() -> float:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def peak_rss_mb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def state_bytes(state) -> int:
    total = 0
    for s in state:
        if isinstance(s, tuple):
            total += sum(x.numel() * x.element_size() for x in s[:2])
        else:
            total += s.numel() * s.element_size()
    return total


def worker(args) -> dict:
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    cfg = ModelConfig(vocab_size=VOCAB, d_model=128, n_layers=4, n_heads=4, **VARIANTS[args.variant])
    model = build_model(cfg).to(dev).eval()
    rss_after_build = rss_mb()

    gen = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, VOCAB, (1, args.context), generator=gen).to(dev)

    t0 = time.perf_counter()
    with torch.no_grad():
        _, state = model.prefill(prompt, chunk=PREFILL_CHUNK)
    prefill_s = time.perf_counter() - t0
    rss_after_prefill = rss_mb()

    # Decode: feed a fixed token so that the loop cost is architecture-bound.
    tok = torch.zeros(1, dtype=torch.long, device=dev)
    latencies = []
    with torch.no_grad():
        for _ in range(DECODE_TOKENS):
            t = time.perf_counter()
            logits, state = model.step(tok, state)
            latencies.append(time.perf_counter() - t)
    del logits

    return {
        "variant": args.variant,
        "context": args.context,
        "threads": args.threads,
        "device": str(dev),
        "device_name": (
            torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
        ),
        "params": count_parameters(model),
        "flops_per_token": flops_per_token(cfg, args.context),
        "decode_macs_per_token": decode_macs_per_token(cfg, args.context),
        "state_bytes_formula": state_bytes_per_sequence(cfg, args.context),
        "state_bytes_measured": state_bytes(state),
        "prefill_s": prefill_s,
        "prefill_tokens_per_s": args.context / prefill_s,
        "decode_ms_median": 1e3 * statistics.median(latencies),
        "decode_ms_mean": 1e3 * statistics.fmean(latencies),
        "decode_ms_p10": 1e3 * sorted(latencies)[len(latencies) // 10],
        "decode_tokens_per_s": 1.0 / statistics.median(latencies),
        "rss_after_build_mb": rss_after_build,
        "rss_after_prefill_mb": rss_after_prefill,
        "rss_delta_prefill_mb": rss_after_prefill - rss_after_build,
        "peak_rss_mb": peak_rss_mb(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--variant", default="transformer", choices=list(VARIANTS))
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.worker:
        print(json.dumps(worker(args)))
        return 0

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.out is None:
        args.out = str(ROOT / f"results/inference_{args.device}.json")

    results = []
    tmp = ROOT / "results/tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        for ctx in CONTEXTS:
            out = tmp / f"bench_{args.device}_{variant}_{ctx}.json"
            env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
            t0 = time.time()
            proc = subprocess.run(
                [
                    sys.executable, "-m", "helix.bench_inference", "--worker",
                    "--variant", variant, "--context", str(ctx),
                    "--threads", str(args.threads), "--device", args.device,
                ],
                capture_output=True, text=True, env=env, cwd=ROOT,
            )
            if proc.returncode != 0:
                print(proc.stderr[-2000:])
                raise SystemExit(f"worker failed for {variant} {ctx}")
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            row["wall_s"] = time.time() - t0
            results.append(row)
            print(
                f"{variant:12s} ctx={ctx:5d} state={row['state_bytes_measured']/1024:9.1f} KiB "
                f"decode={row['decode_tokens_per_s']:7.1f} tok/s "
                f"rss+={row['rss_delta_prefill_mb']:7.1f} MiB peak={row['peak_rss_mb']:7.1f} MiB",
                flush=True,
            )
            out.write_text(json.dumps(row))
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
