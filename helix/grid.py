"""The experiment grid, defined in one place.

Every run is a JSON spec written to ``results/specs/`` *before* it executes, so
the repository contains the exact command line for every number in the paper.

Step counts are derived from a **token budget** rather than typed by hand, so
that tasks with different sequence lengths receive the same amount of training
data.  Sequence lengths are powers of two around the training length, chosen by
the task definitions before the grid was run.
"""

from __future__ import annotations

from itertools import product

from .accounting import flops_per_token
from .config import ModelConfig, TrainConfig
from .models.factory import build_model
from .models.lm import count_parameters
from .tasks import build_task

BASE_MODEL = ModelConfig(
    d_model=128,
    n_layers=4,
    n_heads=4,
    d_ff=512,
    mixer="attention",
    pos_emb="alibi",
    max_pos=4096,
)
SEEDS = (0, 1, 2)
BATCH = 32

TASKS: dict[str, dict] = {
    "mqar": {"name": "mqar", "kwargs": {"n_keys": 8, "n_vals": 8, "seq_len": 64}},
    "mqar_hard": {"name": "mqar", "kwargs": {"n_keys": 16, "n_vals": 16, "seq_len": 128}},
    "copy": {"name": "copy", "kwargs": {"data_len": 64}},
    "induction": {"name": "induction", "kwargs": {"period": 64}},
    "charlm": {"name": "charlm", "kwargs": {"seq_len": 256}},
}

TOKEN_BUDGET = {
    "mqar": 20_000_000,
    "mqar_hard": 20_000_000,
    "copy": 20_000_000,
    "induction": 20_000_000,
    "charlm": 30_000_000,
}

MAIN_VARIANTS = ("transformer", "recurrence")

# (task_key, variant) pairs for the ablation table
ABLATIONS = (
    ("mqar", "hybrid"),
    ("copy", "hybrid"),
    ("copy", "transformer_abs"),
    ("copy", "recurrence_flopmatch"),
    ("copy", "recurrence_s32"),
    ("copy", "recurrence_rglru"),
    ("mqar", "recurrence_s32"),
    ("copy", "hybrid_top"),
    ("mqar", "hybrid_top"),
)

# (d_model, n_layers) for the scale sweep; the 128/4 point is the main grid.
SCALE_POINTS = ((64, 2), (128, 4), (256, 6))


def task_of(task_key: str, kwargs: dict | None = None):
    return build_task(TASKS[task_key]["name"], **(kwargs or TASKS[task_key]["kwargs"]))


def steps_for(task_key: str) -> int:
    seq_len = task_of(task_key).seq_len
    return int(TOKEN_BUDGET[task_key] // (BATCH * seq_len) // 100 * 100)


def model_for(
    task_key: str,
    variant: str,
    base: ModelConfig | None = None,
    task_kwargs: dict | None = None,
) -> tuple[ModelConfig, dict]:
    """Resolve a variant name into a concrete config for this task's vocabulary.

    ``recurrence*`` and ``hybrid`` variants get their MLP width solved so that
    the parameter count matches the Transformer baseline for the *same* task and
    the *same* (d_model, n_layers); ``recurrence_flopmatch`` matches FLOPs/token
    instead, which necessarily costs parameters.
    """
    task = task_of(task_key, task_kwargs)
    ref = (base or BASE_MODEL).with_(vocab_size=task.vocab_size)
    n_ref = count_parameters(build_model(ref))
    fl_ref = flops_per_token(ref, task.seq_len)
    n_params = lambda c: float(count_parameters(build_model(c)))  # noqa: E731
    n_flops = lambda c: float(flops_per_token(c, task.seq_len))  # noqa: E731

    if variant == "transformer":
        return ref, {"matched_on": "n/a", "params": n_ref}
    if variant == "transformer_abs":
        cfg = ref.with_(pos_emb="abs", max_pos=2048)
        return cfg, {"matched_on": "n/a", "params": count_parameters(build_model(cfg))}
    if variant == "recurrence":
        cand, target, fn = ref.with_(mixer="recurrence"), n_ref, n_params
    elif variant == "hybrid":
        cand, target, fn = ref.with_(mixer="hybrid", attn_every=4), n_ref, n_params
    elif variant == "hybrid_top":
        cand, target, fn = ref.with_(mixer="hybrid", attn_where="last"), n_ref, n_params
    elif variant == "recurrence_flopmatch":
        cand, target, fn = ref.with_(mixer="recurrence"), float(fl_ref), n_flops
    elif variant == "recurrence_s32":
        cand, target, fn = ref.with_(mixer="recurrence", state_dim=32), n_ref, n_params
    elif variant == "recurrence_s256":
        cand, target, fn = ref.with_(mixer="recurrence", state_dim=256), n_ref, n_params
    elif variant == "recurrence_rglru":
        cand, target, fn = ref.with_(mixer="recurrence", recur_update="rglru"), n_ref, n_params
    elif variant == "recurrence_c8":
        cand, target, fn = ref.with_(mixer="recurrence", rglru_c=8.0), n_ref, n_params
    else:
        raise KeyError(variant)

    d_ff = _solve(cand, task.vocab_size, target, fn)
    cfg = cand.with_(d_ff=d_ff)
    n = count_parameters(build_model(cfg))
    return cfg, {
        "matched_on": "params" if variant != "recurrence_flopmatch" else "flops",
        "reference_params": n_ref,
        "params": n,
        "params_ratio": n / n_ref,
        "d_ff": d_ff,
        "reference_flops": fl_ref,
        "flops": flops_per_token(cfg, task.seq_len),
        "flops_ratio": flops_per_token(cfg, task.seq_len) / fl_ref,
    }


def _solve(cand: ModelConfig, vocab: int, target: float, value_fn) -> int:
    """Solve for ``d_ff`` exactly.

    Both parameter counts and FLOPs are affine in ``d_ff`` (only the MLP scales
    with it), so two evaluations give the slope; we then take the best multiple
    of 16 in a small window around the closed-form solution.
    """
    v0 = value_fn(cand.with_(d_ff=16, vocab_size=vocab))
    v1 = value_fn(cand.with_(d_ff=32, vocab_size=vocab))
    slope = (v1 - v0) / 16.0
    if slope <= 0:
        return cand.d_ff
    guess = int(round((target - v0) / slope)) + 16
    best, best_e = cand.d_ff, None
    start = max(16, ((guess - 48) // 16) * 16)
    for d in range(start, guess + 49, 16):
        e = abs(value_fn(cand.with_(d_ff=d, vocab_size=vocab)) - target)
        if best_e is None or e < best_e:
            best, best_e = d, e
    return best


def spec(
    task_key: str,
    variant: str,
    seed: int,
    *,
    steps: int | None = None,
    tag: str = "",
    base: ModelConfig | None = None,
    lr: float = 1e-3,
    task_kwargs: dict | None = None,
) -> dict:
    kwargs = task_kwargs or TASKS[task_key]["kwargs"]
    cfg, match = model_for(task_key, variant, base=base, task_kwargs=kwargs)
    tcfg = TrainConfig(
        steps=steps or steps_for(task_key),
        batch_size=BATCH,
        lr=lr,
        seed=seed,
        eval_every=500,
        eval_batches=8,
    )
    rid = f"{task_key}__{variant}__s{seed}" + (f"__{tag}" if tag else "")
    return {
        "run_id": rid,
        "task": {"name": TASKS[task_key]["name"], "kwargs": dict(kwargs)},
        "model": cfg.to_dict(),
        "train": tcfg.to_dict(),
        "match": match,
        "tags": {
            "task_key": task_key,
            "variant": variant,
            "seed": seed,
            "tag": tag,
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
        },
    }


COPY_LENGTHS = (4, 8, 16, 64, 128)
COPY_LEN_STEPS = 4800


def copy_length_runs() -> list[dict]:
    """Copy accuracy as a function of the copy length, at fixed optimiser steps.

    Steps are held fixed rather than tokens, because the number of gradient
    updates is what usually decides whether a tiny model learns a task; the
    token count (and hence the compute) is reported alongside.
    """
    out = []
    for D in COPY_LENGTHS:
        for variant in MAIN_VARIANTS:
            for seed in SEEDS:
                out.append(
                    spec(
                        "copy",
                        variant,
                        seed,
                        steps=COPY_LEN_STEPS,
                        tag=f"L{D}",
                        task_kwargs={"data_len": D},
                    )
                )
    return out


def all_runs(profile: str = "main") -> list[dict]:
    if profile == "smoke":
        return [
            spec(t, v, 0, steps=60, tag="smoke")
            for t in ("mqar", "copy")
            for v in ("transformer", "recurrence")
        ]
    if profile == "copy_len":
        return copy_length_runs()
    if profile == "pilot":
        return [
            spec(t, v, 0, steps=600, tag="pilot")
            for t in ("mqar", "copy", "induction", "charlm")
            for v in ("transformer", "recurrence")
        ]

    runs: list[dict] = []
    for task_key, variant, seed in product(TASKS, MAIN_VARIANTS, SEEDS):
        runs.append(spec(task_key, variant, seed))
    for (task_key, variant), seed in product(ABLATIONS, SEEDS):
        runs.append(spec(task_key, variant, seed))
    # scale sweep on the two retrieval tasks
    for (d_model, n_layers), task_key, variant, seed in product(
        SCALE_POINTS, ("copy",), MAIN_VARIANTS, SEEDS
    ):
        if (d_model, n_layers) == (128, 4):
            continue  # already in the main grid
        base = BASE_MODEL.with_(
            d_model=d_model, n_layers=n_layers, n_heads=max(2, d_model // 32)
        )
        runs.append(
            spec(
                task_key,
                variant,
                seed,
                base=base,
                tag=f"d{d_model}l{n_layers}",
            )
        )
    return runs
