PY ?= python3
CONFIG ?= configs/pilot.toml

.PHONY: help setup test inspect endpoints items canaries freeze pilot-mock pilot analyze clean-mock

help:
	@echo "make setup        install Python dependencies"
	@echo "make test         offline test suite (no API key, no downloads)"
	@echo "make pilot-mock   whole pilot on built-in fixture items with fake responses (no key, no spend)"
	@echo "make inspect      print each benchmark's columns and one example (downloads from Hugging Face)"
	@echo "make endpoints    snapshot which providers serve each model on OpenRouter (free API call, needs key)"
	@echo "make items        download benchmarks and freeze the sampled item list (data/items/)"
	@echo "make canaries     render the construction-labelled canary images"
	@echo "make freeze       hash every prompt into prompts/MANIFEST.json"
	@echo "make pilot        real pilot (needs OPENROUTER_API_KEY; asks before each paid stage)"
	@echo "make analyze      score + analyse + gate report for CONFIG (no API calls)"

setup:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

inspect:
	$(PY) scripts/inspect_benchmarks.py

endpoints:
	$(PY) pilot_experiments/00_snapshot_endpoints.py --config $(CONFIG)

items:
	$(PY) pilot_experiments/01_build_items.py --config $(CONFIG)

canaries:
	$(PY) pilot_experiments/02_make_canaries.py --config $(CONFIG)

freeze:
	$(PY) scripts/freeze_prompts.py

pilot-mock:
	bash pilot_experiments/run_pilot.sh --mock

pilot:
	bash pilot_experiments/run_pilot.sh

analyze:
	$(PY) pilot_experiments/04_score.py --config $(CONFIG)
	$(PY) pilot_experiments/05_analyze.py --config $(CONFIG)
	$(PY) pilot_experiments/06_check_gate.py --config $(CONFIG)

clean-mock:
	rm -rf results/*_mock cache/mock_cache.sqlite data/items/*_mock*.jsonl data/images/fixture data/images/*_mock data/canaries/*_mock
