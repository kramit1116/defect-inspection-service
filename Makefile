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

.PHONY: ui ui-check e2e-ui
ui:
	cd ui && npm ci && npm run build
ui-check: ui
	git diff --exit-code src/defectsvc/static
# needs `python scripts/review_demo.py` running on port 8123 with a fresh queue;
# playwright must be resolvable (set NODE_PATH to the global node_modules if needed)
e2e-ui:
	node ui/e2e/review.cjs http://127.0.0.1:8123 docs/img
