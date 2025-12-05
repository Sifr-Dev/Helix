"""Aggregate raw runs into the tables and figures quoted in REPORT.md.

No number in the report is typed by hand: every table and figure is written by
this module from ``results/raw/*.json`` and ``results/inference.json``.

    uv run python -m helix.analysis
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw"
TABLES = ROOT / "results/tables"
FIGS = ROOT / "results/figures"

TASK_ORDER = ["mqar", "copy", "induction", "charlm"]
VARIANT_ORDER = [
    "transformer",
    "recurrence",
    "hybrid",
    "transformer_abs",
    "recurrence_flopmatch",
    "recurrence_s32",
    "recurrence_rglru",
]
LABEL = {
    "transformer": "Transformer (ALiBi)",
    "recurrence": "Gated recurrence",
    "hybrid": "Hybrid (1 attn + 3 rec)",
    "transformer_abs": "Transformer (abs. pos)",
    "recurrence_flopmatch": "Recurrence (FLOP-matched)",
    "recurrence_s32": "Recurrence (state 32)",
    "recurrence_rglru": "Recurrence (RG-LRU norm-preserving)",
}
COLOR = {
    "transformer": "#1f77b4",
    "recurrence": "#d62728",
    "hybrid": "#2ca02c",
    "transformer_abs": "#7f7f7f",
    "recurrence_flopmatch": "#ff7f0e",
    "recurrence_s32": "#9467bd",
    "recurrence_rglru": "#8c564b",
}
MARKER = {
    "transformer": "o",
    "recurrence": "s",
    "hybrid": "^",
    "transformer_abs": "v",
    "recurrence_flopmatch": "D",
    "recurrence_s32": "P",
    "recurrence_rglru": "X",
}


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_runs() -> list[dict]:
    runs = []
    for path in sorted(RAW.glob("*.json")):
        d = json.loads(path.read_text())
        if "spec" not in d or "tags" not in d["spec"]:
            continue
        d["_tags"] = d["spec"]["tags"]
        d["_primary"] = d["task"]["primary_metric"]
        runs.append(d)
    return runs


def cells(runs: list[dict]) -> dict[tuple[str, str, str], list[dict]]:
    """Group runs by (task, variant, tag); the main grid uses tag == ""."""
    out = defaultdict(list)
    for r in runs:
        out[(r["_tags"]["task_key"], r["_tags"]["variant"], r["_tags"].get("tag", ""))].append(r)
    for v in out.values():
        v.sort(key=lambda r: r["_tags"]["seed"])
    return dict(out)


def cell(c, task, variant, tag=""):
    return c.get((task, variant, tag), [])


def keys_for(c, task, tag=""):
    return [k[1] for k in c if k[0] == task and k[2] == tag]


def mean_sd(values: list[float]) -> tuple[float, float, int]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    return m, sd, n


def eval_at(run: dict, length: int) -> float | None:
    ev = run["eval"]["by_length"]
    return ev.get(str(length), {}).get(run["_primary"])


def fmt(m: float, sd: float, n: int, digits: int = 3) -> str:
    if n == 0:
        return "—"
    return f"{m:.{digits}f} ± {sd:.{digits}f} (n={n})"


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def table_main(runs) -> str:
    c = cells(runs)
    lines = [
        "# Main results (training length, mean ± sd over seeds)",
        "",
        "Primary metric per task: `mqar`/`copy`/`induction` = token/query accuracy, "
        "`charlm` = bits per character (lower is better).",
        "",
        "| Task | Metric | Transformer (ALiBi) | Gated recurrence | Gap |",
        "|---|---|---|---|---|",
    ]
    for task in TASK_ORDER:
        if not cell(c, task, "transformer") or not cell(c, task, "recurrence"):
            continue
        tr, rr = cell(c, task, "transformer"), cell(c, task, "recurrence")
        L = tr[0]["task"]["seq_len"]
        metric = tr[0]["_primary"]
        a = [eval_at(r, L) for r in tr]
        b = [eval_at(r, L) for r in rr]
        ma, sa, na = mean_sd(a)
        mb, sb, nb = mean_sd(b)
        if metric == "bpc":
            gap = f"+{ma - mb:+.3f} (rec is {'better' if mb < ma else 'worse'})"
        else:
            gap = f"{mb - ma:+.3f}"
        lines.append(
            f"| {task} (L={L}) | {metric} | {fmt(ma, sa, na)} | {fmt(mb, sb, nb)} | {gap} |"
        )
    return "\n".join(lines) + "\n"


def table_length_generalisation(runs) -> str:
    c = cells(runs)
    out = [
        "# Length generalisation (mean ± sd over seeds)",
        "",
        "Evaluated at multiples of the training length. The `×` column is the ratio "
        "of the evaluation length to the length the model was trained on.",
        "",
    ]
    for task in ("copy", "mqar", "induction"):
        if not cell(c, task, "transformer"):
            continue
        tr = cell(c, task, "transformer")
        L0 = tr[0]["task"]["seq_len"]
        metric = tr[0]["_primary"]
        lengths = [int(k) for k in tr[0]["eval"]["by_length"]]
        out += [
            f"## {task} ({metric})",
            "",
            "| eval length | ×train | Transformer | Gated recurrence |",
            "|---|---|---|---|",
        ]
        for L in lengths:
            row = [f"| {L} | {L / L0:.1f} |"]
            for variant in ("transformer", "recurrence"):
                if not cell(c, task, variant):
                    row.append("— |")
                    continue
                vals = [eval_at(r, L) for r in cell(c, task, variant)]
                m, s, n = mean_sd([v for v in vals if v is not None])
                row.append(f"{fmt(m, s, n)} |")
            out.append(" ".join(row))
        out.append("")
    return "\n".join(out) + "\n"


def table_ablation(runs) -> str:
    c = cells(runs)
    out = [
        "# Ablations (mean ± sd over seeds, at training length)",
        "",
        "All rows have the same parameter count as their Transformer baseline "
        "within 0.2%, except `recurrence_flopmatch`, which matches FLOPs/token "
        "instead (and therefore has more parameters).",
        "",
    ]
    for task in TASK_ORDER:
        variants = [v for v in VARIANT_ORDER if cell(c, task, v) and v != "transformer"]
        if not variants or not cell(c, task, "transformer"):
            continue
        tr = cell(c, task, "transformer")
        L = tr[0]["task"]["seq_len"]
        metric = tr[0]["_primary"]
        m0, s0, n0 = mean_sd([eval_at(r, L) for r in tr])
        out += [
            f"## {task} ({metric}, L={L})",
            "",
            "| Model | Params | FLOPs/token | Result | Δ vs Transformer |",
            "|---|---|---|---|---|",
            f"| {LABEL['transformer']} | {tr[0]['model']['params']:,} | "
            f"{tr[0]['model']['flops_per_token']:,} | {fmt(m0, s0, n0)} | — |",
        ]
        for v in variants:
            rs = cell(c, task, v)
            m, s, n = mean_sd([eval_at(r, L) for r in rs])
            params = rs[0]["model"]["params"]
            flops = rs[0]["model"]["flops_per_token"]
            out.append(
                f"| {LABEL.get(v, v)} | {params:,} | {flops:,} | {fmt(m, s, n)} | "
                f"{m - m0:+.3f} |"
            )
        out.append("")
    return "\n".join(out) + "\n"


def table_cost(runs, inference: list[dict]) -> str:
    c = cells(runs)
    out = [
        "# Cost accounting",
        "",
        "`Params` excludes positional tables. `State` is the per-sequence inference "
        "state (KV cache or recurrent hidden state) in KiB. `Train tok/s` is the "
        "measured training throughput of the real runs on 2 CPU threads.",
        "",
        "## Model cost (from the trained runs)",
        "",
        "| Model | Params | FLOPs/tok @128 | FLOPs/tok @2048 | State @128 | State @2048 | Train tok/s |",
        "|---|---|---|---|---|---|---|",
    ]
    seen = set()
    for task in TASK_ORDER:
        for v in ("transformer", "recurrence"):
            if not cell(c, task, v) or v in seen:
                continue
            seen.add(v)
            r = cell(c, task, v)[0]
            m = r["model"]
            tps = statistics.fmean([x["train"]["tokens_per_s"] for x in cell(c, task, v)])
            out.append(
                f"| {LABEL[v]} | {m['params']:,} | {m['flops_per_token']:,} | "
                f"{m['flops_per_token_2048']:,} | {m['state_bytes']/1024:.1f} KiB | "
                f"{m['state_bytes_2048']/1024:.1f} KiB | {tps:,.0f} |"
            )
    if inference:
        out += [
            "",
            "## Measured inference cost (batch 1, random weights, "
            f"{inference[0]['threads']} CPU threads)",
            "",
            "| Model | Context | State (measured) | Decode ms/tok | Decode tok/s | Prefill tok/s | Peak RSS |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in sorted(inference, key=lambda r: (r["variant"], r["context"])):
            out.append(
                f"| {LABEL.get(row['variant'], row['variant'])} | {row['context']} | "
                f"{row['state_bytes_measured']/1024:.1f} KiB | "
                f"{row['decode_ms_median']:.2f} | {row['decode_tokens_per_s']:,.0f} | "
                f"{row['prefill_tokens_per_s']:,.0f} | {row['peak_rss_mb']:.0f} MiB |"
            )
    return "\n".join(out) + "\n"


def table_claim_checks(runs) -> str:
    """Evaluate the pre-registered predictions H1a-H1d mechanically."""
    c = cells(runs)
    out = [
        "# Pre-registered predictions: automatic check",
        "",
        "Computed by `helix.analysis` from the raw runs; thresholds are the ones "
        "fixed in `docs/PREREGISTRATION.md` before the grid was run.",
        "",
        "| ID | Prediction | Measured | Verdict |",
        "|---|---|---|---|",
    ]

    def get(task, variant, length):
        vals = [eval_at(r, length) for r in cell(c, task, variant)]
        vals = [v for v in vals if v is not None]
        return mean_sd(vals)

    # H1a: MQAR within 10pp
    mt, _, _ = get("mqar", "transformer", 64)
    mr, _, _ = get("mqar", "recurrence", 64)
    gap = mr - mt
    out.append(
        f"| H1a | MQAR(l=64) recurrence within 10 pp of Transformer | "
        f"gap {gap*100:+.1f} pp (T={mt:.3f}, R={mr:.3f}) | "
        f"{'supported' if gap > -0.10 else 'falsified'} |"
    )
    # H1b: copy gap >= 20pp
    ct, _, _ = get("copy", "transformer", 32)
    cr, _, _ = get("copy", "recurrence", 32)
    out.append(
        f"| H1b | copy(l=32) recurrence >= 20 pp below Transformer | "
        f"gap {(cr-ct)*100:+.1f} pp (T={ct:.3f}, R={cr:.3f}) | "
        f"{'supported' if cr - ct <= -0.20 else 'falsified'} |"
    )
    # H1c: monotone decrease and growing gap
    lens = [32, 64, 128, 256]
    rec = [get("copy", "recurrence", L)[0] for L in lens]
    tra = [get("copy", "transformer", L)[0] for L in lens]
    mono = all(rec[i] >= rec[i + 1] for i in range(len(rec) - 1))
    gap_1x = rec[0] - tra[0]
    gap_8x = rec[-1] - tra[-1]
    out.append(
        f"| H1c | copy accuracy falls with length; gap grows | "
        f"rec {['%.3f' % x for x in rec]}; gap 1× {gap_1x*100:+.1f} pp → 8× {gap_8x*100:+.1f} pp | "
        f"{'supported' if mono and gap_8x < gap_1x else 'falsified'} |"
    )
    # H1d: state and throughput
    if (ROOT / "results/inference.json").exists():
        inf = json.loads((ROOT / "results/inference.json").read_text())
        at2048 = {r["variant"]: r for r in inf if r["context"] == 2048}
        if "transformer" in at2048 and "recurrence" in at2048:
            a, b = at2048["transformer"], at2048["recurrence"]
            ratio = a["state_bytes_measured"] / b["state_bytes_measured"]
            speed = b["decode_tokens_per_s"] / a["decode_tokens_per_s"]
            out.append(
                f"| H1d | state ≥100× smaller, decode ≥1.5× faster @2048 | "
                f"state ×{ratio:.0f}, decode ×{speed:.2f} "
                f"({b['decode_tokens_per_s']:.0f} vs {a['decode_tokens_per_s']:.0f} tok/s) | "
                f"{'supported' if ratio >= 100 and speed >= 1.5 else 'falsified'} |"
            )
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def _seed_band(ax, steps, curves, color, label, linestyle="-"):
    """Plot mean over seeds with a ±sd band."""
    n = min(len(c) for c in curves)
    xs = steps[:n]
    ys = [c[:n] for c in curves]
    mean = [statistics.fmean(v[i] for v in ys) for i in range(n)]
    if len(ys) > 1:
        sd = [statistics.stdev([v[i] for v in ys]) for i in range(n)]
        ax.fill_between(xs, [m - s for m, s in zip(mean, sd)], [m + s for m, s in zip(mean, sd)],
                        color=color, alpha=0.18, linewidth=0)
    ax.plot(xs, mean, color=color, label=label, linestyle=linestyle, linewidth=1.6)


def fig_learning_curves(c, path):
    fig, axes = plt.subplots(1, len(TASK_ORDER), figsize=(4 * len(TASK_ORDER), 3.4))
    for ax, task in zip(axes, TASK_ORDER):
        for v in ("transformer", "recurrence"):
            rs = cell(c, task, v)
            if not rs:
                continue
            curves = [[p[1] for p in r["train"]["loss_curve"]] for r in rs]
            steps = [p[0] * r["train"]["config"]["batch_size"] * r["task"]["seq_len"]
                     for p, r in zip(rs[0]["train"]["loss_curve"], rs)]
            _seed_band(ax, steps, curves, COLOR[v], LABEL[v])
        ax.set_title(task)
        ax.set_xlabel("training tokens")
        ax.set_ylabel("training loss")
        ax.set_xscale("log")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Training loss, mean ± sd over 3 seeds", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_main_bars(c, path):
    tasks = [t for t in TASK_ORDER if cell(c, t, "transformer") and cell(c, t, "recurrence")]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.3 * len(tasks), 3.4))
    if len(tasks) == 1:
        axes = [axes]
    for ax, task in zip(axes, tasks):
        L = cell(c, task, "transformer")[0]["task"]["seq_len"]
        metric = cell(c, task, "transformer")[0]["_primary"]
        width = 0.36
        for i, v in enumerate(("transformer", "recurrence")):
            vals = [eval_at(r, L) for r in cell(c, task, v)]
            m, s, n = mean_sd([x for x in vals if x is not None])
            ax.bar(i, m, width, yerr=s, color=COLOR[v], capsize=4,
                   label=LABEL[v] if task == tasks[0] else None)
            ax.text(i, m + s + 0.02, f"{m:.3f}", ha="center", fontsize=8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Transformer", "Recurrence"], fontsize=8)
        ax.set_title(f"{task}\n({metric}, L={L})", fontsize=9)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("metric")
    fig.suptitle("Main comparison at training length (mean ± sd, 3 seeds)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_length_gen(c, path):
    tasks = [t for t in ("copy", "mqar", "induction") if cell(c, t, "transformer")]
    fig, axes = plt.subplots(1, max(1, len(tasks)), figsize=(3.9 * max(1, len(tasks)), 3.4))
    if len(tasks) == 1:
        axes = [axes]
    for ax, task in zip(axes, tasks):
        rs_tr = cell(c, task, "transformer")
        L0 = rs_tr[0]["task"]["seq_len"]
        lengths = sorted(int(k) for k in rs_tr[0]["eval"]["by_length"])
        for v in ("transformer", "recurrence", "hybrid"):
            if not cell(c, task, v):
                continue
            means, sds = [], []
            for L in lengths:
                vals = [eval_at(r, L) for r in cell(c, task, v)]
                m, s, _ = mean_sd([x for x in vals if x is not None])
                means.append(m)
                sds.append(s)
            ax.errorbar([L / L0 for L in lengths], means, yerr=sds,
                        color=COLOR[v], marker=MARKER[v], label=LABEL[v], capsize=3, lw=1.5)
        ax.axvline(1.0, color="k", lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("eval length / train length")
        ax.set_title(task)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("metric at training length scale")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Length generalisation", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_memory(path):
    inf = json.loads((ROOT / "results/inference.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
    for v in ("transformer", "recurrence", "hybrid"):
        rows = sorted([r for r in inf if r["variant"] == v], key=lambda r: r["context"])
        if not rows:
            continue
        ctx = [r["context"] for r in rows]
        axes[0].plot(ctx, [r["state_bytes_measured"] / 1024 for r in rows],
                     marker=MARKER[v], color=COLOR[v], label=LABEL[v])
        axes[1].plot(ctx, [r["decode_tokens_per_s"] for r in rows],
                     marker=MARKER[v], color=COLOR[v], label=LABEL[v])
        axes[2].plot(ctx, [r["flops_per_token"] / 1e6 for r in rows],
                     marker=MARKER[v], color=COLOR[v], label=LABEL[v])
    axes[0].set_ylabel("inference state (KiB / sequence)")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("decode throughput (tokens/s)")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("forward FLOPs per token (M)")
    for ax in axes:
        ax.set_xlabel("context length")
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.25, which="both")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Measured inference cost vs context (batch 1, CPU)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_ablation(c, path):
    tasks = [t for t in ("copy", "mqar") if cell(c, t, "transformer")]
    fig, axes = plt.subplots(1, max(1, len(tasks)), figsize=(5.6 * max(1, len(tasks)), 3.6))
    if len(tasks) == 1:
        axes = [axes]
    for ax, task in zip(axes, tasks):
        variants = [v for v in VARIANT_ORDER if cell(c, task, v)]
        xs, ys, es, labels = [], [], [], []
        for i, v in enumerate(variants):
            L = cell(c, task, "transformer")[0]["task"]["seq_len"]
            vals = [eval_at(r, L) for r in cell(c, task, v)]
            m, s, _ = mean_sd([x for x in vals if x is not None])
            xs.append(i)
            ys.append(m)
            es.append(s)
            labels.append(LABEL.get(v, v))
            ax.bar(i, m, 0.65, yerr=s, color=COLOR.get(v, "#333"), capsize=3)
            ax.text(i, m + s + 0.015, f"{m:.2f}", ha="center", fontsize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels([l.replace(" (", "\n(") for l in labels], fontsize=7, rotation=0)
        ax.set_title(task)
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("metric at training length")
    fig.suptitle("Ablations (mean ± sd, 3 seeds)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_seeds(c, path):
    tasks = [t for t in ("copy", "mqar", "induction", "charlm")
             if cell(c, t, "transformer") and cell(c, t, "recurrence")]
    fig, axes = plt.subplots(1, max(1, len(tasks)), figsize=(3.2 * max(1, len(tasks)), 3.0))
    if len(tasks) == 1:
        axes = [axes]
    for ax, task in zip(axes, tasks):
        for j, v in enumerate(("transformer", "recurrence")):
            for r in cell(c, task, v):
                xs = [p["step"] for p in r["train"]["eval_curve"]]
                ys = [p["metrics"][r["_primary"]] for p in r["train"]["eval_curve"]]
                ax.plot(xs, ys, color=COLOR[v], alpha=0.5, lw=1.0,
                        label=LABEL[v] if r["_tags"]["seed"] == cell(c, task, v)[0]["_tags"]["seed"] else None)
        ax.set_title(task, fontsize=9)
        ax.set_xlabel("step")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("metric")
    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    axes[0].legend(uniq.values(), uniq.keys(), frameon=False, fontsize=7)
    fig.suptitle("Individual seeds (no averaging)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def write_csv(runs, path):
    rows = [
        "run_id,task,variant,seed,params,flops_per_token,eval_length,metric,value,wall_s,tokens_per_s"
    ]
    for r in runs:
        t = r["_tags"]
        for L, metrics in r["eval"]["by_length"].items():
            for name, val in metrics.items():
                rows.append(
                    f"{r['run_id']},{t['task_key']},{t['variant']},{t['seed']},"
                    f"{r['model']['params']},{r['model']['flops_per_token']},"
                    f"{L},{name},{val:.6f},{r['train']['wall_s']:.1f},"
                    f"{r['train']['tokens_per_s']:.1f}"
                )
    path.write_text("\n".join(rows) + "\n")


def write_commands(runs, path):
    lines = [
        "# Exact commands",
        "",
        "Every run below was executed as:",
        "",
        "```",
        "HELIX_THREADS={threads} uv run python -m helix.train \\",
        "    --spec results/specs/<run_id>.json --out results/raw/<run_id>.json",
        "```",
        "",
        "The environment recorded in each result JSON is the authority; these lines "
        "are generated from the run specs.",
        "",
        "| run_id | task | variant | seed | steps | batch | seq_len | threads | wall (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(runs, key=lambda r: r["run_id"]):
        t = r["_tags"]
        tr = r["train"]
        lines.append(
            f"| {r['run_id']} | {t['task_key']} | {t['variant']} | {t['seed']} | "
            f"{tr['steps']} | {tr['config']['batch_size']} | {r['task']['seq_len']} | "
            f"{r['env']['threads']} | {tr['wall_s']:.0f} |"
        )
    lines += [
        "",
        "Reproduce everything with:",
        "",
        "```",
        "make reproduce     # grid + inference benchmark + tables + figures + tests",
        "```",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    if not runs:
        print("no raw runs found; nothing to do")
        return 1
    c = cells(runs)
    inference_path = ROOT / "results/inference.json"
    inference = json.loads(inference_path.read_text()) if inference_path.exists() else []

    (TABLES / "main.md").write_text(table_main(runs))
    (TABLES / "length_generalisation.md").write_text(table_length_generalisation(runs))
    (TABLES / "ablations.md").write_text(table_ablation(runs))
    (TABLES / "cost.md").write_text(table_cost(runs, inference))
    (TABLES / "claim_checks.md").write_text(table_claim_checks(runs))
    write_csv(runs, TABLES / "all_runs.csv")
    write_commands(runs, TABLES / "commands.md")

    fig_learning_curves(c, FIGS / "fig1_learning_curves.png")
    fig_main_bars(c, FIGS / "fig2_main.png")
    fig_length_gen(c, FIGS / "fig3_length_generalisation.png")
    fig_ablation(c, FIGS / "fig5_ablations.png")
    fig_seeds(c, FIGS / "fig7_seeds.png")
    if inference:
        fig_memory(FIGS / "fig4_inference_cost.png")

    n_runs = len(runs)
    n_seeds = sorted({r["_tags"]["seed"] for r in runs})
    total_tokens = sum(r["train"]["tokens"] for r in runs)
    print(f"{n_runs} runs, seeds={n_seeds}, {total_tokens/1e6:.1f}M training tokens total")
    print(f"wrote tables to {TABLES} and figures to {FIGS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
