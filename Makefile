.PHONY: smoke collect label features train eval all replay test

smoke:
	PYTHONPATH=src uv run python -m state_triage.cli.main smoke

collect:
	PYTHONPATH=src uv run python -m state_triage.cli.main collect

label:
	PYTHONPATH=src uv run python -m state_triage.cli.main label

features:
	PYTHONPATH=src uv run python -m state_triage.cli.main features

train:
	PYTHONPATH=src uv run python -m state_triage.cli.main train

eval:
	PYTHONPATH=src uv run python -m state_triage.cli.main eval

all:
	PYTHONPATH=src uv run python -m state_triage.cli.main all

replay:
	PYTHONPATH=src uv run python -m state_triage.cli.main replay

test:
	PYTHONPATH=src uv run pytest -q
