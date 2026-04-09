"""Training entry point.

One invocation == one fully specified run.  The exact command is:

    HELIX_THREADS=2 python -m helix.train --spec results/specs/<id>.json \\
        --out results/raw/<id>.json

Everything needed to reproduce the run is written into the output JSON, and the
spec file is committed alongside the results.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

from .accounting import (
    decode_macs_per_token,
    flops_per_token,
    state_bytes_per_sequence,
)
from .config import ModelConfig, TrainConfig
from .evaluate import evaluate
from .models.factory import build_model
from .models.lm import count_parameters, parameter_breakdown
from .tasks import build_task


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def lr_at(step: int, cfg: TrainConfig) -> float:
    warm = max(1, int(cfg.warmup_frac * cfg.steps))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    prog = (step - warm) / max(1, cfg.steps - warm)
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * cos)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(requested)


def run(spec: dict, device: str = "auto") -> dict:
    tcfg = TrainConfig(**spec["train"])
    mcfg = ModelConfig(**spec["model"])
    task = build_task(spec["task"]["name"], **spec["task"].get("kwargs", {}))
    dev = resolve_device(device)

    torch.manual_seed(tcfg.seed)
    model = build_model(mcfg).to(dev)
    n_params = count_parameters(model)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": tcfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=tcfg.lr,
        betas=(tcfg.beta1, tcfg.beta2),
    )

    gen = torch.Generator().manual_seed(tcfg.seed * 100003 + 17)
    loss_curve: list[list[float]] = []
    eval_curve: list[dict] = []
    win: list[float] = []
    t0 = time.perf_counter()
    model.train()
    tokens = 0
    for step in range(tcfg.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tcfg)
        batch = task.batch(gen, tcfg.batch_size)
        ids = batch.input_ids.to(dev)
        labels = batch.labels.to(dev)
        logits, loss = model(ids, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        opt.step()
        tokens += batch.input_ids.numel()
        win.append(loss.item())
        if (step + 1) % tcfg.log_every == 0:
            loss_curve.append([step + 1, float(sum(win) / len(win))])
            win.clear()
        if (step + 1) % tcfg.eval_every == 0 or step + 1 == tcfg.steps:
            ev = evaluate(
                model,
                task,
                seed=12345,
                n_batches=4,
                batch_size=tcfg.eval_batch_size,
                lengths=(task.train_eval_length(),),
            )
            eval_curve.append(
                {"step": step + 1, "metrics": ev[str(task.train_eval_length())]}
            )
    wall = time.perf_counter() - t0

    final = evaluate(
        model,
        task,
        seed=12345,
        n_batches=tcfg.eval_batches,
        batch_size=tcfg.eval_batch_size,
        lengths=tuple(task.eval_lengths) or (task.train_eval_length(),),
    )

    L = task.seq_len
    result = {
        "run_id": spec["run_id"],
        "spec": spec,
        "task": task.spec(),
        "git_sha": git_sha(),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "threads": torch.get_num_threads(),
            "cpu_count": os.cpu_count(),
            "device": str(dev),
            "device_name": (
                torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor()
            ),
        },
        "model": {
            "config": mcfg.to_dict(),
            "params": n_params,
            "params_non_embedding": count_parameters(model, non_embedding=True),
            "breakdown": parameter_breakdown(model),
            "match": spec.get("match"),
            "flops_per_token": flops_per_token(mcfg, L),
            "flops_per_token_2048": flops_per_token(mcfg, 2048),
            "training_flops_per_token": 3 * flops_per_token(mcfg, L),
            "state_bytes": state_bytes_per_sequence(mcfg, L),
            "state_bytes_2048": state_bytes_per_sequence(mcfg, 2048),
            "decode_macs_per_token": decode_macs_per_token(mcfg, L),
        },
        "train": {
            "config": tcfg.to_dict(),
            "steps": tcfg.steps,
            "tokens": tokens,
            "wall_s": wall,
            "tokens_per_s": tokens / wall,
            "peak_rss_mb": peak_rss_mb(),
            "loss_curve": loss_curve,
            "eval_curve": eval_curve,
            "final_train_loss": loss_curve[-1][1] if loss_curve else None,
        },
        "eval": {"by_length": final},
    }
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="path to a JSON run spec")
    ap.add_argument("--out", required=True, help="path for the result JSON")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("HELIX_THREADS", "2")))
    ap.add_argument(
        "--device", default=os.environ.get("HELIX_DEVICE", "auto"),
        help="auto | cpu | cuda",
    )
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(0)

    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = run(spec, device=args.device)
    out.write_text(json.dumps(res, indent=1))
    ev = res["eval"]["by_length"]
    primary = res["task"]["primary_metric"]
    shown = {k: round(v[primary], 4) for k, v in ev.items()}
    print(
        f"[{spec['run_id']}] {primary}: {shown}  wall={res['train']['wall_s']:.1f}s "
        f"{res['train']['tokens_per_s']:,.0f} tok/s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
