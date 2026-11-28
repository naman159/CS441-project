PY := .venv/bin/python

.PHONY: all setup data test experiments figures predict clean-results

all: data test experiments figures

setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

data:                     ## daily (Yahoo) + minute (HistData) data -> data/
	$(PY) -m src.data
	$(PY) -m src.histdata --validate

test:
	$(PY) -m pytest -q tests

experiments:
	$(PY) -m src.run_experiments | tee results/run_log.txt
	$(PY) -m src.europe_intraday > /dev/null

figures:
	$(PY) -m src.plots

predict:
	$(PY) -m src.predict_today
