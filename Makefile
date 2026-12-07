.PHONY: quality lint-python test-python frontend-quality

quality: lint-python test-python frontend-quality

lint-python:
	ruff check .
	ruff format --check .

test-python:
	python -m pytest -q

frontend-quality:
	npm run quality --prefix frontend
