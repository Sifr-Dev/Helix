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

TASK_ORDER = ["mqar", "mqar_hard", "copy", "induction", "charlm"]
VARIANT_ORDER = [
    "transformer",
    "recurrence",
    "hybrid",
    "hybrid_top",
    "transformer_abs",
    "recurrence_flopmatch",
    "recurrence_s32",
    "recurrence_rglru",
]
LABEL = {
    "transformer": "Transformer (ALiBi)",
    "recurrence": "Gated recurrence",
    "hybrid": "Hybrid (attn at layer 0)",
    "hybrid_top": "Hybrid (attn at last layer)",
    "transformer_abs": "Transformer (abs. pos)",
    "recurrence_flopmatch": "Recurrence (FLOP-matched)",
    "recurrence_s32": "Recurrence (state 32)",
    "recurrence_rglru": "Recurrence (RG-LRU norm-preserving)",
}
COLOR = {
    "transformer": "#1f77b4",
    "recurrence": "#d62728",
    "hybrid": "#2ca02c",
    "hybrid_top": "#17becf",
    "transformer_abs": "#7f7f7f",
    "recurrence_flopmatch": "#ff7f0e",
    "recurrence_s32": "#9467bd",
    "recurrence_rglru": "#8c564b",
}
MARKER = {
    "transformer": "o",
    "recurrence": "s",
    "hybrid": "^",
    "hybrid_top": ">",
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


def train_len(task: dict) -> int:
    """Evaluation length that corresponds to the training condition."""
    if "train_eval_length" in task:
        return task["train_eval_length"]
    name = task["name"]
    if name in ("copy", "induction"):
        # both are `content_length` tokens wrapped as BOS + 2*L + SEP
        return (task["seq_len"] - 2) // 2
    return task["seq_len"]


def eval_at(run: dict, length: int) -> float | None:
    ev = run["eval"]["by_length"]
    return ev.get(str(length), {}).get(run["_primary"])


def fmt(m: float, sd: float, n: int, digits: int = 3) -> str:
    if n == 0:
        return "-"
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
        L = train_len(tr[0]["task"])
        metric = tr[0]["_primary"]
        a = [eval_at(r, L) for r in tr]
        b = [eval_at(r, L) for r in rr]
        ma, sa, na = mean_sd(a)
        mb, sb, nb = mean_sd(b)
        if metric == "bpc":
            gap = f"{ma - mb:+.3f} bpc (rec is {'better' if mb < ma else 'worse'})"
        else:
            gap = f"{mb - ma:+.3f}"
        lines.append(
            f"| {task} (L={L}) | {metric} | {fmt(ma, sa, na)} | {fmt(mb, sb, nb)} | {gap} |"
        )
        # Copying has a second, stricter metric that separates "mostly right"
        # from "right": report it on its own row rather than burying it.
        if "exact_match" in tr[0]["eval"]["by_length"][str(L)]:
            ea = [r["eval"]["by_length"][str(L)]["exact_match"] for r in tr]
            eb = [r["eval"]["by_length"][str(L)]["exact_match"] for r in rr]
            mea, sea, _ = mean_sd(ea)
            meb, seb, _ = mean_sd(eb)
            lines.append(
                f"| {task} (L={L}) | exact_match | {fmt(mea, sea, na)} | "
                f"{fmt(meb, seb, nb)} | {meb - mea:+.3f} |"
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
        L0 = train_len(tr[0]["task"])
        metric = tr[0]["_primary"]
        lengths = [int(k) for k in tr[0]["eval"]["by_length"]]
        variants = [v for v in VARIANT_ORDER if cell(c, task, v)]
        out += [
            f"## {task} ({metric})",
            "",
            "| eval length | ×train | " + " | ".join(LABEL[v] for v in variants) + " |",
            "|---|---|" + "---|" * len(variants),
        ]
        for L in lengths:
            row = [f"| {L} | {L / L0:.1f} |"]
            for variant in variants:
                if not cell(c, task, variant):
                    row.append("- |")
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
        L = train_len(tr[0]["task"])
        metric = tr[0]["_primary"]
        m0, s0, n0 = mean_sd([eval_at(r, L) for r in tr])
        out += [
            f"## {task} ({metric}, L={L})",
            "",
            "| Model | Params | FLOPs/token | Result | Δ vs Transformer |",
            "|---|---|---|---|---|",
            f"| {LABEL['transformer']} | {tr[0]['model']['params']:,} | "
            f"{tr[0]['model']['flops_per_token']:,} | {fmt(m0, s0, n0)} | - |",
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


def table_cost(runs, inference: dict[str, list[dict]]) -> str:
    c = cells(runs)
    out = [
        "# Cost accounting",
        "",
        "`Params` excludes positional tables. `State` is the per-sequence inference "
        "state (KV cache or recurrent hidden state) in KiB, computed by "
        "`helix/accounting.state_bytes_per_sequence` and validated against the real "
        "tensors held after decoding by "
        "`tests/test_shapes.py::test_measured_state_matches_formula`. The standalone "
        "decode-latency benchmark was **not run** on this machine, so no tokens/s or "
        "peak-RSS inference numbers appear below; only training throughput, which was "
        "measured by the runs themselves. `Train PFLOPs` totals the 3 runs of that cell "
        "(measured tokens x analytic training FLOPs/token). `Train tok/s` is the "
        "measured throughput of the actual runs.",
        "",
        "## Model cost (from the trained runs)",
        "",
        "| Model | Params | FLOPs/tok @128 | FLOPs/tok @2048 | Train PFLOPs | State @128 | State @2048 | Train tok/s | Device |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for task in TASK_ORDER:
        for v in ("transformer", "recurrence"):
            if not cell(c, task, v):
                continue
            r = cell(c, task, v)[0]
            m = r["model"]
            tps = statistics.fmean([x["train"]["tokens_per_s"] for x in cell(c, task, v)])
            pflops = sum(
                x["train"]["tokens"] * x["model"]["training_flops_per_token"] for x in cell(c, task, v)
            ) / 3 / 1e15
            out.append(
                f"| {LABEL[v]} ({task}) | {m['params']:,} | {m['flops_per_token']:,} | "
                f"{m['flops_per_token_2048']:,} | {pflops:.2f} | "
                f"{m['state_bytes']/1024:.1f} KiB | "
                f"{m['state_bytes_2048']/1024:.1f} KiB | {tps:,.0f} | {r['env']['device']} |"
            )
    for dev, rows in sorted(inference.items()):
        if not rows:
            continue
        out += [
            "",
            f"## Measured inference cost ({dev}, batch 1, {rows[0]['threads']} threads)",
            "",
            "| Model | Context | State (measured) | State (formula) | Decode ms/tok | "
            "Decode tok/s | Prefill tok/s | Peak RSS |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in sorted(rows, key=lambda r: (r["variant"], r["context"])):
            out.append(
                f"| {LABEL.get(row['variant'], row['variant'])} | {row['context']} | "
                f"{row['state_bytes_measured']/1024:.1f} KiB | "
                f"{row['state_bytes_formula']/1024:.1f} KiB | "
                f"{row['decode_ms_median']:.2f} | {row['decode_tokens_per_s']:,.0f} | "
                f"{row['prefill_tokens_per_s']:,.0f} | {row['peak_rss_mb']:.0f} MiB |"
            )
    return "\n".join(out) + "\n"


def state_ratio(runs) -> float:
    """Transformer KV bytes / recurrent state bytes at 2048 tokens."""
    c = cells(runs)
    tr = cell(c, "charlm", "transformer") or cell(c, "copy", "transformer")
    rr = cell(c, "charlm", "recurrence") or cell(c, "copy", "recurrence")
    if not tr or not rr:
        return float("nan")
    return tr[0]["model"]["state_bytes_2048"] / rr[0]["model"]["state_bytes_2048"]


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

    # Use the task's own training length rather than a literal.
    mqar_L = train_len(cell(c, "mqar", "transformer")[0]["task"]) if cell(c, "mqar", "transformer") else 64
    copy_L = train_len(cell(c, "copy", "transformer")[0]["task"]) if cell(c, "copy", "transformer") else 32

    # H1a: MQAR within 10pp
    mt, _, _ = get("mqar", "transformer", mqar_L)
    mr, _, _ = get("mqar", "recurrence", mqar_L)
    gap = mr - mt
    out.append(
        f"| H1a | MQAR(l={mqar_L}) recurrence within 10 pp of Transformer | "
        f"gap {gap*100:+.1f} pp (T={mt:.3f}, R={mr:.3f}) | "
        f"{'supported' if gap > -0.10 else 'falsified'} |"
    )
    # H1b: copy gap >= 20pp
    ct, _, _ = get("copy", "transformer", copy_L)
    cr, _, _ = get("copy", "recurrence", copy_L)
    out.append(
        f"| H1b | copy(l={copy_L}) recurrence >= 20 pp below Transformer (accuracy) | "
        f"gap {(cr-ct)*100:+.1f} pp (T={ct:.3f}, R={cr:.3f}) | "
        f"{'supported' if cr - ct <= -0.20 else 'falsified'} |"
    )
    # H1c: monotone decrease and growing gap
    lens = [copy_L, 2 * copy_L, 4 * copy_L, 8 * copy_L]
    rec = [get("copy", "recurrence", L)[0] for L in lens]
    tra = [get("copy", "transformer", L)[0] for L in lens]
    mono = all(rec[i] >= rec[i + 1] for i in range(len(rec) - 1))
    gap_1x = rec[0] - tra[0]
    gap_8x = rec[-1] - tra[-1]
    out.append(
        f"| H1c | copy accuracy falls with length; gap grows "
        f"({'-'.join(str(x) for x in [copy_L, 8 * copy_L])}) | "
        f"rec {['%.3f' % x for x in rec]}; gap 1× {gap_1x*100:+.1f} pp → 8× {gap_8x*100:+.1f} pp | "
        f"{'supported' if mono and gap_8x < gap_1x else 'falsified'} |"
    )
    # H1d: state and throughput
    has_bench = any(ROOT.glob("results/inference_*.json"))
    if not has_bench:
        out.append(
            "| H1d | state >=100x smaller, decode >=1.5x faster @2048 | "
            "benchmark not run; state ratio from accounting + unit test is "
            f"{state_ratio(runs):.0f}x, throughput untested | **partially tested** |"
        )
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
    fig, axes = plt.subplots(1, len(TASK_ORDER), figsize=(3.6 * len(TASK_ORDER), 3.4))
    for ax, task in zip(axes, TASK_ORDER):
        for v in ("transformer", "recurrence"):
            rs = cell(c, task, v)
            if not rs:
                continue
            curves = [[p[1] for p in r["train"]["loss_curve"]] for r in rs]
            batch = rs[0]["train"]["config"]["batch_size"]
            seq_len = rs[0]["task"]["seq_len"]
            steps = [p[0] * batch * seq_len for p in rs[0]["train"]["loss_curve"]]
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
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.9 * len(tasks), 3.4))
    if len(tasks) == 1:
        axes = [axes]
    for ax, task in zip(axes, tasks):
        L = train_len(cell(c, task, "transformer")[0]["task"])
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
        L0 = train_len(rs_tr[0]["task"])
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


def fig_memory(inference: dict, path):
    devs = [d for d in ("cpu", "cuda") if inference.get(d)]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.4))
    base = inference[devs[0]] if devs else []
    for v in ("transformer", "recurrence", "hybrid"):
        rows = sorted([r for r in base if r["variant"] == v], key=lambda r: r["context"])
        if not rows:
            continue
        ctx = [r["context"] for r in rows]
        axes[0].plot(ctx, [r["state_bytes_measured"] / 1024 for r in rows],
                     marker=MARKER[v], color=COLOR[v], label=LABEL[v])
        axes[1].plot(ctx, [r["flops_per_token"] / 1e6 for r in rows],
                     marker=MARKER[v], color=COLOR[v], label=LABEL[v])
    for ax, dev in zip(axes[2:], devs):
        for v in ("transformer", "recurrence", "hybrid"):
            rows = sorted([r for r in inference[dev] if r["variant"] == v],
                          key=lambda r: r["context"])
            if not rows:
                continue
            ax.plot([r["context"] for r in rows], [r["decode_tokens_per_s"] for r in rows],
                    marker=MARKER[v], color=COLOR[v], label=LABEL[v])
        ax.set_title(f"decode throughput ({dev})")
        ax.set_yscale("log")
    axes[0].set_ylabel("inference state (KiB / sequence)")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("forward FLOPs per token (M)")
    for ax in axes:
        ax.set_xlabel("context length")
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.25, which="both")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Measured inference cost vs context (batch 1)", y=1.02)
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
            L = train_len(cell(c, task, "transformer")[0]["task"])
            vals = [eval_at(r, L) for r in cell(c, task, v)]
            m, s, _ = mean_sd([x for x in vals if x is not None])
            xs.append(i)
            ys.append(m)
            es.append(s)
            labels.append(LABEL.get(v, v))
            ax.bar(i, m, 0.65, yerr=s, color=COLOR.get(v, "#333"), capsize=3)
            ax.text(i, m + s + 0.015, f"{m:.2f}", ha="center", fontsize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels(
            [l.replace(" (", "\n(") for l in labels], fontsize=7, rotation=35, ha="right"
        )
        ax.set_title(task)
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("metric at training length")
    fig.suptitle("Ablations (mean ± sd, 3 seeds)", y=1.04)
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


def table_scale(runs) -> str:
    """Accuracy vs parameter count for the two retrieval tasks."""
    c = cells(runs)
    tags = sorted({k[2] for k in c if k[2] and k[2].startswith("d")},
                  key=lambda t: int(t.split("l")[0][1:]))
    out = [
        "# Scale sweep (retrieval tasks, mean ± sd over seeds)",
        "",
        "Each point retrains both architectures from scratch at a different "
        "`(d_model, n_layers)` with the same token budget as the main grid.",
        "",
        "| Task | Model | " + " | ".join(f"{t} params" for t in tags) + " |",
        "|---|---|" + "---|" * len(tags),
    ]
    ran_tasks = [t for t in ("copy", "mqar") if any(cell(c, t, v, tg) for v in ("transformer", "recurrence") for tg in tags)]
    for task in ran_tasks:
        for variant in ("transformer", "recurrence"):
            row = [f"| {task} | {LABEL[variant]} |"]
            for t in tags:
                rs = cell(c, task, variant, t)
                if not rs:
                    row.append("- |")
                    continue
                L = train_len(rs[0]["task"])
                m, sd, n = mean_sd([eval_at(r, L) for r in rs])
                row.append(f"{m:.3f} ± {sd:.3f} ({rs[0]['model']['params']:,}p) |")
            out.append(" ".join(row))
    return "\n".join(out) + "\n"


def fig_scale(c, path):
    tags = sorted({k[2] for k in c if k[2] and k[2].startswith("d")},
                  key=lambda t: int(t.split("l")[0][1:]))
    if not tags:
        return
    tasks = [t for t in ("copy", "mqar") if cell(c, t, "transformer")]
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 3.5))
    if len(tasks) == 1:
        axes = [axes]
    for ax, task in zip(axes, tasks):
        for v in ("transformer", "recurrence"):
            pts = []
            for t in tags:
                rs = cell(c, task, v, t)
                if not rs:
                    continue
                L = train_len(rs[0]["task"])
                m, sd, _ = mean_sd([eval_at(r, L) for r in rs])
                pts.append((rs[0]["model"]["params"], m, sd))
            if not pts:
                continue
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                        marker=MARKER[v], color=COLOR[v], label=LABEL[v], capsize=3)
        ax.set_xscale("log")
        ax.set_xlabel("parameters")
        ax.set_title(task)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("metric at training length")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Does the gap close with scale?", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _copy_len_tags(c):
    tags = []
    for k in c:
        t = k[2]
        if k[0] == "copy" and t.startswith("L") and t[1:].isdigit():
            tags.append(int(t[1:]))
    return sorted(set(tags))


def table_copy_length(runs) -> str:
    c = cells(runs)
    ds = _copy_len_tags(c)
    if not ds:
        return "# Copy-length sweep\n\n*not run*\n"
    out = [
        "# Where does copying break? (fixed 4800 optimiser steps)",
        "",
        "Both architectures retrained from scratch at each copy length with the "
        "same number of gradient updates, and evaluated at that length. The "
        "`L64` row is an independent replication of the main-grid copy point.",
        "",
        "| copy length | tokens seen | Transformer | Gated recurrence | gap |",
        "|---|---|---|---|---|",
    ]
    for D in ds:
        tr = cell(c, "copy", "transformer", f"L{D}")
        rr = cell(c, "copy", "recurrence", f"L{D}")
        if not tr and not rr:
            continue
        ref = (tr or rr)[0]
        L = train_len(ref["task"])
        toks = ref["train"]["tokens"] / 1e6
        if tr:
            mt, st, _ = mean_sd([eval_at(r, L) for r in tr])
            tr_cell, mt = f"{mt:.3f} ± {st:.3f}", mt
        else:
            tr_cell, mt = "**not run**", None
        if rr:
            mr, sr, _ = mean_sd([eval_at(r, L) for r in rr])
            rr_cell, mr = f"{mr:.3f} ± {sr:.3f}", mr
        else:
            rr_cell, mr = "**not run**", None
        gap = f"{mr - mt:+.3f}" if (mt is not None and mr is not None) else "-"
        out.append(f"| {D} | {toks:.1f}M | {tr_cell} | {rr_cell} | {gap} |")
    return "\n".join(out) + "\n"


def fig_copy_length(c, path):
    ds = _copy_len_tags(c)
    if not ds:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for v in ("transformer", "recurrence", "hybrid"):
        xs, ys, es = [], [], []
        for D in ds:
            rs = cell(c, "copy", v, f"L{D}")
            if not rs:
                continue
            L = train_len(rs[0]["task"])
            m, sd, _ = mean_sd([eval_at(r, L) for r in rs])
            xs.append(D)
            ys.append(m)
            es.append(sd)
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker=MARKER[v], color=COLOR[v],
                        label=LABEL[v], capsize=3)
    ax.axhline(1 / 16, color="k", ls=":", lw=0.9)
    ax.text(ds[0], 1 / 16 + 0.03, "chance (1/16)", fontsize=7)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("number of tokens to copy (and train length)")
    ax.set_ylabel("copy token accuracy")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Copying vs delay, 4800 steps each")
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


def render_report(write: bool = True) -> str:
    """Expand ``<!-- include: path -->`` markers in the report template.

    The report is generated from ``docs/REPORT.template.md`` so that no table in
    it can drift from ``results/raw/``: re-running the analysis regenerates the
    embedded tables in place.
    """
    tmpl = ROOT / "docs/REPORT.template.md"
    if not tmpl.exists():
        return ""
    out_lines = []
    for line in tmpl.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("<!-- include:") and stripped.endswith("-->"):
            rel = stripped[len("<!-- include:"):-3].strip()
            path = ROOT / ("results/" + rel)
            if path.exists():
                out_lines.append(path.read_text().rstrip())
            else:
                out_lines.append(f"*({rel} not generated yet)*")
        elif stripped.startswith("<!-- figure:") and stripped.endswith("-->"):
            rel = stripped[len("<!-- figure:"):-3].strip()
            path = ROOT / ("results/" + rel)
            if path.exists():
                out_lines.append(f"![{Path(rel).stem}](results/{rel})")
            else:
                out_lines.append(f"*({rel} not generated yet)*")
        else:
            out_lines.append(line.replace("](../results/", "](results/"))
    text = "\n".join(out_lines) + "\n"
    if write:
        (ROOT / "REPORT.md").write_text(text)
    return text


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        current = ROOT / "REPORT.md"
        rendered = render_report(write=False)
        if not current.exists() or current.read_text() != rendered:
            print("REPORT.md is out of date; run: uv run python -m helix.analysis")
            return 1
        print("REPORT.md matches results/raw")
        return 0
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    if not runs:
        print("no raw runs found; nothing to do")
        return 1
    c = cells(runs)
    inference = {}
    for path in sorted(ROOT.glob("results/inference_*.json")):
        dev = path.stem.replace("inference_", "")
        inference[dev] = json.loads(path.read_text())
    legacy = ROOT / "results/inference.json"
    if legacy.exists() and not inference:
        inference["cpu"] = json.loads(legacy.read_text())

    (TABLES / "main.md").write_text(table_main(runs))
    (TABLES / "length_generalisation.md").write_text(table_length_generalisation(runs))
    (TABLES / "ablations.md").write_text(table_ablation(runs))
    (TABLES / "cost.md").write_text(table_cost(runs, inference))
    (TABLES / "claim_checks.md").write_text(table_claim_checks(runs))
    (TABLES / "scale.md").write_text(table_scale(runs))
    (TABLES / "copy_length.md").write_text(table_copy_length(runs))
    write_csv(runs, TABLES / "all_runs.csv")
    write_commands(runs, TABLES / "commands.md")

    fig_learning_curves(c, FIGS / "fig1_learning_curves.png")
    fig_main_bars(c, FIGS / "fig2_main.png")
    fig_length_gen(c, FIGS / "fig3_length_generalisation.png")
    fig_ablation(c, FIGS / "fig5_ablations.png")
    fig_seeds(c, FIGS / "fig7_seeds.png")
    fig_scale(c, FIGS / "fig6_scale.png")
    fig_copy_length(c, FIGS / "fig8_copy_length.png")
    if inference:
        fig_memory(inference, FIGS / "fig4_inference_cost.png")

    n_runs = len(runs)
    n_seeds = sorted({r["_tags"]["seed"] for r in runs})
    total_tokens = sum(r["train"]["tokens"] for r in runs)
    print(f"{n_runs} runs, seeds={n_seeds}, {total_tokens/1e6:.1f}M training tokens total")
    render_report()
    print(f"wrote tables to {TABLES}, figures to {FIGS}, and REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
