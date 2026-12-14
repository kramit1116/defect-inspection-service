.PHONY: check lint type test
check: lint type test
lint:
	ruff check src tests
type:
	mypy
test:
	pytest -q
