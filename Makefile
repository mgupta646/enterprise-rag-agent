.PHONY: install test lint eval serve docker

PROVIDER ?= offline

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check .

eval:
	python evals/run_evals.py --provider $(PROVIDER) --gate --baseline evals/baseline_offline.json

serve:
	uvicorn rag_agent.api:app --reload --port 8000

docker:
	docker compose up --build
