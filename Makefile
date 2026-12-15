# make <target>. On Windows without make, run the command after each colon line by hand.
.PHONY: install lint test train experiment score ci clean

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests

test:
	pytest -q

train:
	python -m failure_risk.pipeline --config config.yaml

experiment:
	python -m failure_risk.pipeline --config config_experiment.yaml

score:
	python -m failure_risk.predict --input data/incoming/batch_ok.csv --output scored.csv

ci: lint test train

clean:
	rm -rf models scored.csv .pytest_cache
