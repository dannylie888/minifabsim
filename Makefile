.PHONY: up down demo train test lint logs

up:            ## start the stack
	docker compose up -d --build --wait

down:
	docker compose down -v --remove-orphans

demo:          ## clean start + every acceptance check
	bash scripts/demo.sh

train:         ## prepare WM-811K (LSWMD.pkl in repo root) and train the CNN on CPU
	docker compose run --rm train

test:
	docker compose run --rm --no-deps -e PYTHONDONTWRITEBYTECODE=1 api \
		pytest -q --cov=fabsim.spc --cov=fabsim.lot --cov=fabsim.events --cov-fail-under=70

lint:
	docker compose run --rm --no-deps api ruff check fabsim tests

logs:
	docker compose logs -f --tail=50 host mes spc classifier
