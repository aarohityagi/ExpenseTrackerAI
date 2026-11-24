.PHONY: install test eval api dash synth anomaly all

install:
	python3 -m pip install -r requirements.txt
	python3 -m pip install -e .

test:
	python3 -m pytest -q

eval:
	python3 scripts/evaluate.py
	python3 scripts/render_results.py

api:
	PYTHONPATH=src python3 -m uvicorn tracker.api:app --host 127.0.0.1 --port 8000

dash:
	python3 -m streamlit run dashboard/app.py

synth:
	python3 scripts/make_synthetic.py

anomaly:
	python3 scripts/evaluate_anomaly.py --iforest

all:
	bash scripts/run_all.sh
