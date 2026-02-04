.PHONY: help venv install setup run \
	docker-up docker-down docker-clean \
	test test-ci test-all-versions test-e2e \
	lint format format-check type-check clean-logs \
	clean-build build check-package publish-test publish \
	test-auto-deploy test-auto-deploy-dry test-auto-deploy-minor test-auto-deploy-major

help:
	@echo "mini-videorag - Available commands:"
	@echo ""
	@echo "Setup:"
	@echo "  make venv               Create virtual environment"
	@echo "  make install            Install dependencies"
	@echo "  make setup              Complete setup (venv + install + env check)"
	@echo "  make run                Run the API server"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-up          Build and start production services"
	@echo "  make docker-down        Stop services"
	@echo "  make docker-clean       Remove containers, networks, volumes"
	@echo ""
	@echo "Testing:"
	@echo "  make test               Run tests with pytest"
	@echo "  make test-ci            Run CI checks (lint + format + tests)"
	@echo "  make test-all-versions  Run all tox environments (3.10, 3.11, 3.12)"
	@echo "  make test-e2e           Run e2e tests (requires test video)"
	@echo ""
	@echo "Code Quality:"
	@echo "  make lint               Run all quality checks (tox)"
	@echo "  make format             Auto-format code with black"
	@echo "  make format-check       Check code formatting"
	@echo "  make type-check         Run mypy type checking"
	@echo "  make clean-logs         Clean logs/outputs folders"
	@echo ""
	@echo "Package:"
	@echo "  make build              Build package (wheel + sdist)"
	@echo "  make publish-test       Publish to TestPyPI"
	@echo "  make publish            Publish to PyPI"
	@echo ""


venv:
	@if [ ! -d "venv" ]; then \
		python3 -m venv venv && . venv/bin/activate && pip install --upgrade pip; \
	fi
	@echo "Run: source venv/bin/activate"

install: venv
	@. venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

setup: install
	@if [ ! -f ".env" ]; then echo "Warning: .env file not found"; else echo ".env found"; fi

run:
	python -m mini_videorag

docker-up:
	docker-compose -f docker-compose.prod.yml up -d --build

docker-down:
	docker-compose -f docker-compose.prod.yml down

docker-clean:
	docker-compose -f docker-compose.prod.yml down -v --remove-orphans
	docker system prune -f


test:
	pytest tests/

test-all-versions:
	tox -e py310,py311,py312

test-ci:
	@pylint mini_videorag/ tests/ --rcfile=.pylintrc
	@black --check --diff mini_videorag/ tests/
	@pytest tests/unit/ \
		-m "not slow and not requires_download" \
		--ignore=tests/unit/processors/ocr/test_easy_ocr.py \
		--ignore=tests/unit/processors/person_detection/test_yolo_person_detection.py \
		--ignore=tests/unit/processors/object_detection/test_yolo_object_detection.py \
		--ignore=tests/unit/processors/transcription/test_hf_whisper.py \
		--ignore=tests/unit/processors/brand_detection/test_hf_brand_detection.py \
		--ignore=tests/unit/processors/content_safety/test_hf_content_safety.py \
		--ignore=tests/unit/processors/conftest.py \
		--ignore=tests/unit/processors/test_factory.py \
		--cov=mini_videorag \
		--cov-report=term \
		--cov-report=xml \
		-v


test-e2e:
	@if [ ! -f "tests/data/test_subtitle_person_foods.mp4" ]; then \
		echo "Error: Test video not found at tests/data/test_subtitle_person_foods.mp4"; \
		exit 1; \
	fi
	pytest tests/e2e/test_temporal_api_workflow.py -v -s --tb=long --log-cli-level=DEBUG --log-level=DEBUG


lint:
	tox -e all-checks

format:
	tox -e format

format-check:
	tox -e format-check

type-check:
	tox -e type

clean-logs:
	@for dir in logs demo_outputs outputs test_outputs; do \
		[ -d "$$dir" ] && find "$$dir" -mindepth 1 -delete; \
	done; true
	find . -type d -name "__pycache__" -delete
	find . -type f -name "*.pyc" -delete


build: clean-build
	python -m build

clean-build:
	rm -rf dist/ build/ *.egg-info mini_videorag.egg-info
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true

check-package: build
	twine check dist/*

publish-test: check-package
	twine upload --repository testpypi dist/*

publish: check-package
	@echo "WARNING: Publishing to PyPI. Press Ctrl+C to cancel, Enter to continue..."
	@read -r
	twine upload dist/*

test-auto-deploy:
	python scripts/auto_deploy.py -v

test-auto-deploy-dry:
	python scripts/auto_deploy.py --dry-run -v

test-auto-deploy-minor:
	python scripts/auto_deploy.py --minor -v

test-auto-deploy-major:
	python scripts/auto_deploy.py --major -v
