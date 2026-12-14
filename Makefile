.PHONY: check lint type test
check: lint type test
lint:
	ruff check src tests
type:
	mypy
test:
	pytest -q

.PHONY: demo-model eval-demo
demo-model:
	python -m defectsvc.demo_model --out models --steps 250
eval-demo:
	python scripts/eval_demo.py models/demo/1 results/demo_model.json 120
