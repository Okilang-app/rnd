.PHONY: setup infra-up infra-down lint format test test-integration demo-learning demo-speech clean-outputs

setup:            ## install locked workspace + dev tools
	uv sync --frozen

infra-up:         ## start Postgres, MinIO, MLflow, Label Studio (needs .env)
	test -f .env || (echo "copy .env.example to .env and set credentials" && exit 1)
	docker compose up -d --build --wait

infra-down:
	docker compose down

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:             ## unit tests: offline, CPU, no secrets
	uv run pytest -q

test-integration: ## opt-in: needs make infra-up + LABEL_STUDIO_API_KEY
	uv run pytest -q -m integration

demo-learning:
	uv run lb demo

demo-speech:
	uv run sr demo

clean-outputs:    ## delete generated demo data/runs (git-ignored)
	rm -rf projects/*/data/raw projects/*/data/interim projects/*/data/processed \
	       projects/*/data/quarantine projects/*/data/fixtures_generated projects/*/experiments/runs
