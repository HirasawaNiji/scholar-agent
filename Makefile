.PHONY: setup setup-dev setup-mineru run-api run-ui test lint bench-reflexion bench-rag bench-faith clean

# Install base dependencies (lightweight, pypdf parsing backend)
setup:
	uv sync

# Install with dev tools + benchmark plotting
setup-dev:
	uv sync --extra dev --extra benchmark

# Install the heavy MinerU vision parsing backend (torch, several GB)
setup-mineru:
	uv sync --extra mineru

run-api:
	uv run uvicorn scholar_agent.api.main:app --host 0.0.0.0 --port 8000 --reload

run-ui:
	uv run streamlit run src/scholar_agent/ui/streamlit_app.py

test:
	uv run pytest -v

lint:
	uv run ruff check src tests benchmark
	uv run ruff format --check src tests benchmark

bench-reflexion:
	uv run python benchmark/reflexion_bench.py

bench-rag:
	uv run python benchmark/rag_ablation.py

bench-faith:
	uv run python benchmark/faithfulness_eval.py

clean:
	rm -rf .pytest_cache .ruff_cache
