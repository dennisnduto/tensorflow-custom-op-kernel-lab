.PHONY: install lint test wheel verify clean
install:
	python -m pip install -e '.[dev]'
lint:
	ruff check .
test:
	pytest -q -m 'not gpu'
wheel:
	python -m build
verify:
	tf-custom-op-lab verify --output artifacts/verification
clean:
	@echo "Remove build, dist, and virtual environments explicitly after validating their paths."
