PY=python3
PIP=pip3
ENV_NAME=franka-golf-rl

.PHONY: help setup setup-conda install test train demo format clean

help:
	@echo "Targets: setup, setup-conda, install, test, train, demo, format, clean"

setup:
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

setup-conda:
	conda env create -f environment.yml || conda env update -f environment.yml
	@echo "Run: conda activate $(ENV_NAME)"
	$(PIP) install -e .

install:
	$(PIP) install -r requirements.txt

test:
	$(PY) src/test_env.py | cat

train:
	$(PY) src/train_agent.py | cat

demo:
	$(PY) src/demo.py | cat

format:
	black src || true
	flake8 src || true

clean:
	rm -rf logs results build dist *.egg-info __pycache__
	find . -name "__pycache__" -type d -exec rm -rf {} +
