"""Tests for the table/figure layer.

The analysis code is the only thing standing between `results/raw/*.json` and
every number in the report, and it has already been wrong twice (missing
`train_eval_length` handling, and a length-axis mismatch). These tests run it on
synthetic results so that a regression fails here rather than in the paper.
"""

from __future__ import annotations

import json

import pytest

from helix import analysis


def fake_run(task, variant, seed, values, metric=None, params=1000, flops=2000):
    """Build a minimal object with the fields the analysis code reads."""
    metric = metric or task["primary_metric"]
    return {
        "run_id": f"{task['name']}__{variant}__s{seed}",
        "task": task,
        "spec": {"tags": {"task_key": task["name"], "variant": variant, "seed": seed, "tag": ""}},
        "_tags": {"task_key": task["name"], "variant": variant, "seed": seed, "tag": ""},
        "_primary": metric,
        "env": {"device": "cpu", "threads": 2},
        "model": {
            "params": params,
            "flops_per_token": flops,
            "flops_per_token_2048": flops * 4,
            "training_flops_per_token": 3 * flops,
            "state_bytes": 1024,
            "state_bytes_2048": 1024,
        },
        "train": {"steps": 10, "tokens": 1000, "tokens_per_s": 100.0, "wall_s": 10.0,
                  "config": {"batch_size": 8}, "loss_curve": [[1, 1.0]], "eval_curve": []},
        "eval": {"by_length": {str(L): {metric: v} for L, v in values.items()}},
    }


COPY_TASK = {"name": "copy", "seq_len": 130, "primary_metric": "token_accuracy",
             "eval_lengths": [64, 128], "chance": 0.0625}


def test_train_len_uses_token_length_for_content_tasks():
    assert analysis.train_len(COPY_TASK) == 64
    assert analysis.train_len({**COPY_TASK, "name": "induction", "seq_len": 98}) == 48
    assert analysis.train_len({"name": "mqar", "seq_len": 64}) == 64
    # an explicit field always wins
    assert analysis.train_len({**COPY_TASK, "train_eval_length": 7}) == 7


def test_table_main_reports_mean_and_sd():
    runs = []
    for seed, v in enumerate([1.0, 0.98, 0.99]):
        runs.append(fake_run(COPY_TASK, "transformer", seed, {64: v}))
        runs.append(fake_run(COPY_TASK, "recurrence", seed, {64: 0.5 * v}))
    out = analysis.table_main(runs)
    assert "Transformer" in out and "Gated recurrence" in out
    assert "n=3" in out
    # gap = recurrence - transformer
    assert "-0.495" in out or "-0.50" in out


def test_table_main_reports_exact_match_row():
    task = dict(COPY_TASK)
    runs = []
    for seed in range(2):
        for variant in ("transformer", "recurrence"):
            r = fake_run(task, variant, seed, {64: 1.0})
            r["eval"]["by_length"]["64"]["exact_match"] = 0.0 if variant == "recurrence" else 1.0
            runs.append(r)
    out = analysis.table_main(runs)
    assert "exact_match" in out


def test_missing_length_is_skipped_not_crashed():
    runs = [
        fake_run(COPY_TASK, "transformer", 0, {64: 1.0, 128: 1.0}),
        fake_run(COPY_TASK, "recurrence", 0, {64: 0.5}),
    ]
    out = analysis.table_length_generalisation(runs)
    assert "128" in out


def test_mean_sd_handles_single_value():
    m, s, n = analysis.mean_sd([0.5])
    assert (m, s, n) == (0.5, 0.0, 1)


def test_cells_group_by_tag():
    runs = [
        fake_run(COPY_TASK, "transformer", 0, {64: 1.0}),
        {**fake_run(COPY_TASK, "transformer", 0, {64: 0.5})},
    ]
    runs[1]["_tags"] = dict(runs[1]["_tags"], tag="L4")
    c = analysis.cells(runs)
    assert ("copy", "transformer", "") in c
    assert ("copy", "transformer", "L4") in c


def test_render_report_expands_includes(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "results/tables").mkdir(parents=True)
    (tmp_path / "results/tables/x.md").write_text("| a | b |\n")
    (tmp_path / "docs/REPORT.template.md").write_text(
        "# T\n\n<!-- include: tables/x.md -->\n\n<!-- figure: figures/none.png -->\n"
    )
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    analysis.render_report()
    text = (tmp_path / "REPORT.md").read_text()
    assert "| a | b |" in text
    assert "not generated yet" in text


def test_figures_and_tables_run_end_to_end(tmp_path, monkeypatch):
    """The whole pipeline must survive a small but realistic result set."""
    runs = []
    for task in (COPY_TASK, {"name": "mqar", "seq_len": 64, "primary_metric": "accuracy",
                             "eval_lengths": [64, 128], "chance": 0.125}):
        for variant in ("transformer", "recurrence"):
            for seed in range(2):
                runs.append(
                    fake_run(task, variant, seed, {L: 0.9 - 0.1 * seed for L in task["eval_lengths"]})
                )
    monkeypatch.setattr(analysis, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(analysis, "FIGS", tmp_path / "figs")
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    (tmp_path / "tables").mkdir()
    (tmp_path / "figs").mkdir()
    monkeypatch.setattr(analysis, "load_runs", lambda: runs)
    monkeypatch.setattr(analysis, "render_report", lambda: None)
    rc = analysis.main()
    assert rc == 0
    assert (tmp_path / "tables/main.md").exists()
    assert (tmp_path / "tables/claim_checks.md").exists()
    assert (tmp_path / "figs/fig2_main.png").exists()
