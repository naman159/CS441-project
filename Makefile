PY := .venv/bin/python

.PHONY: all setup data test experiments figures examples demo predict clean-results

all: data test experiments figures

setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

data:                     ## daily (Yahoo) + minute (HistData) data -> data/
	$(PY) -m src.data
	$(PY) -m src.histdata --validate

test:
	$(PY) -m pytest -q tests

experiments:              ## task 1 (direction), tasks 2-3 (gap, vol), timeline, task 4
	$(PY) -m src.run_experiments | tee results/run_log.txt
	$(PY) -m src.europe_intraday > /dev/null
	$(PY) -m src.tasks all
	$(PY) -m src.timeline
	$(PY) -m src.decomposition
	$(PY) -m src.correlations > /dev/null
	$(PY) -m src.improve | tee results/improve_log.txt

figures:
	$(PY) -m src.plots

demo:                     ## browser demo: builds demo/data.js, then open demo/index.html
	$(PY) -m src.demo

examples:                 ## replayed mornings used as input/output examples in the report
	for d in 2024-08-05 2025-04-09; do $(PY) -m src.predict_today --date $$d --no-refresh; done > results/examples.txt

predict:
	$(PY) -m src.predict_today
