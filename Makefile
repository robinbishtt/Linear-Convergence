.PHONY: install lint type test test-fast bat stress figures

install:
	pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

type:
	mypy

test:
	pytest

test-fast:
	pytest -m "not slow"

bat:
	rcp-bat --sim --outdir bat_sim

stress:
	rcp-stress --outdir results

figures:
	rcp-stress --from-json results/stress_results.json --outdir results
