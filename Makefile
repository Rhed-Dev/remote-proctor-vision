VENV := .venv
PY   := $(VENV)/bin/python

.PHONY: install lint type test check demo run sweep clean

install:
	uv venv --python 3.12 $(VENV)
	uv pip install -e ".[dev]"

lint:
	$(VENV)/bin/ruff check .

type:
	$(VENV)/bin/mypy src

test:
	$(VENV)/bin/pytest -q

check: lint type test

demo:
	$(PY) scripts/generate_demo_video.py
	$(PY) scripts/run_demo.py

run:
	$(PY) -m remote_proctor_vision.cli serve

sweep:
	$(PY) -m remote_proctor_vision.cli sweep

clean:
	rm -rf $(VENV) .pytest_cache .mypy_cache .ruff_cache artifacts dist build
	find . -type d -name __pycache__ -exec rm -rf {} +
