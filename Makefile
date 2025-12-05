PY ?= uv run python

# One process per run on a GPU box; raise JOBS on a many-core CPU box.
JOBS ?= 2
THREADS ?= 4
DEVICE ?= auto

.PHONY: help install test smoke pilot grid bench bench-cpu analyse tables figures reproduce reproduce-cpu all

help:
	@echo "make install       install the environment (uv, CPU-only wheels work)"
	@echo "make test          run the test suite (~2 min on CPU)"
	@echo "make smoke         tiny end-to-end grid (8 runs, seconds)"
	@echo "make grid          the full experiment grid (63 runs, ~2 h on one GPU)"
	@echo "make bench         inference benchmarks (CPU + GPU if present)"
	@echo "make analyse       tables + figures from results/raw"
	@echo "make reproduce     test + grid + bench + analyse (the paper)"
	@echo "make reproduce-cpu same, forced onto CPU (slow: expect hours)"

install:
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -r pyproject.toml

test:
	$(PY) -m pytest

smoke:
	$(PY) scripts/run_suite.py --profile smoke --jobs 2 --threads $(THREADS) --device $(DEVICE) --force
	$(PY) -m helix.analysis

pilot:
	$(PY) scripts/run_suite.py --profile pilot --jobs $(JOBS) --threads $(THREADS) --device $(DEVICE)

grid:
	$(PY) scripts/run_suite.py --profile main --jobs $(JOBS) --threads $(THREADS) --device $(DEVICE)

bench:
	$(PY) -m helix.bench_inference --device cpu --threads $(THREADS)
	-$(PY) -m helix.bench_inference --device cuda --threads $(THREADS)

bench-cpu:
	$(PY) -m helix.bench_inference --device cpu --threads $(THREADS)

analyse tables figures:
	$(PY) -m helix.analysis

reproduce: test grid bench analyse
	@echo "done: results/tables/*.md and results/figures/*.png"

reproduce-cpu:
	$(PY) scripts/run_suite.py --profile main --jobs $(JOBS) --threads $(THREADS) --device cpu
	$(PY) -m helix.bench_inference --device cpu --threads $(THREADS)
	$(PY) -m helix.analysis
	$(PY) -m pytest
