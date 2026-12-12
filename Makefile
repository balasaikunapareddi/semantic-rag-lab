.PHONY: install test demo benchmark live
install:
	python3 -m venv .venv || true
	.venv/bin/pip install -e ".[dev]"
test:
	.venv/bin/python -m pytest -q
demo:
	.venv/bin/python -m semantic_rag_lab.demo
benchmark:
	.venv/bin/python -m semantic_rag_lab.cli benchmark --out benchmark.json
live:
	.venv/bin/python -m semantic_rag_lab.demo --live
