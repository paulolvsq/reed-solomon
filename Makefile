# Developer shortcuts. Run `make` to list them.
PYTHON ?= python3
BIN := .venv/bin

.DEFAULT_GOAL := help
.PHONY: help install test lint format docs demo clean

help: ## List the commands
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 12

install: ## Create .venv and install the project with its development tools
	$(PYTHON) -m venv .venv
	$(BIN)/pip install -e '.[dev]'

test: ## Run all tests and measure coverage
	$(BIN)/pytest

lint: ## Check style, formatting and types
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(BIN)/mypy

format: ## Fix style and formatting
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

docs: ## Generate the documentation in docs/html (needs Doxygen)
	doxygen Doxyfile
	@echo "Open docs/html/index.html"

demo: ## Damage and rebuild a sample image in demo_output
	$(BIN)/reed-solomon demo

clean: ## Delete generated files, but keep .venv
	rm -rf docs/html demo_output .pytest_cache .ruff_cache .mypy_cache .hypothesis .coverage
