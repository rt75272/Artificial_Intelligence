# Copilot Instructions for `ai_website`

## Build, test, and run commands

- Install dependencies: `uv sync`
- Run dev server: `uv run python app.py`
- Run production server locally: `uv run gunicorn -w 4 -b 0.0.0.0:5000 app:app`

- Run all tests: `uv run python -m unittest discover -s tests -p "test_*.py"`
- Run tests with full diagnostics: `uv run python -W error::ResourceWarning -m unittest discover -s tests -p "test_*.py" -v`
- Run one test module: `uv run python -m unittest tests.test_ide`
- Run one test case/method: `uv run python -m unittest tests.test_ide.IdeTest.test_run_code`

- Run lint checks: `uv run ruff check .`
- Run verbose lint diagnostics: `uv run ruff check . --verbose --output-format full`
- Fix safe lint issues: `uv run ruff check --fix .`
- Run the full local quality gate: `uv run pre-commit run --all-files --hook-stage pre-push`
- Install the Git pre-push quality hook: `uv run pre-commit install --hook-type pre-push`

## High-level architecture

- `app.py` is the main Flask entry point and contains most route and API handlers for the portfolio site.
  - It serves page routes (for example `/`, `/about`, `/projects`, `/demos/*`) that render templates in `templates/`.
  - It serves JSON API routes under `/api/*` for interactive demos (SVM, neural network, game of life, pathfinding, Monte Carlo, chatbot, password strength, wafer/fab prediction, IDE execution).
  - It loads persisted sklearn assets (`sklearn_digit_model.pkl`, `sklearn_scaler.pkl`) and also initializes a synthetic `RandomForestRegressor` for fab yield at import/startup via `initialize_models()`.

- `website_blueprint.py` adds a separate mini-application under `/website` (registered in `app.py`) for a storefront flow:
  - Catalog/cart/checkout/success routes
  - Contact endpoint with SMTP sending
  - Depends on:
    - `website_models.py` (`Product` dataclass + `PRODUCTS`/`PRODUCT_MAP`)
    - `website_cart.py` (session-backed cart helpers)
    - `website_config.py` (env-driven settings for PayPal/Venmo/SMTP)

- Template structure is split:
  - Main site templates inherit from `templates/base.html`
  - Storefront templates inherit from `templates/website/base.html`

- Frontend assets are also split:
  - Main site: `static/css/*` and `static/js/*`
  - Storefront: `static/website/css/*` and `static/website/js/*`

## Key conventions in this codebase

- Keep demo pages and APIs paired:
  - Page route pattern: `/demos/<slug>` rendering `<template>.html`
  - Interactive backend pattern: `/api/<feature>` returning `jsonify(...)`

- Keep new pages on the shared template layout:
  - Main site pages should extend `templates/base.html`
  - Storefront pages should extend `templates/website/base.html`
  - Route handlers commonly map 1:1 to template filenames (snake_case template names).

- Preserve backward compatibility aliases where present:
  - Wafer prediction intentionally has multiple route aliases (`/api/predict`, `/api/wafer/predict`, `/api/wafer-predict`).

- Tests use `unittest` with Flask’s `app.test_client()`:
  - Import style is `from app import app`
  - Cover rendered pages, JSON validation paths, error responses, and stateful flows.

- IDE execution endpoint (`/api/ide/run`) has strict operational limits (timeout, max output/code/command size, subprocess resource limits). Keep those guardrails intact when modifying IDE behavior.

- Environment-driven behavior:
  - Runtime flags/keys are read from env (for example `SECRET_KEY`, `FLASK_ENV`, `AI_IDE_ENABLED`, PayPal and SMTP settings in `website_config.py`).
  - Never commit `.env` files or credentials; `.env.example` files may be committed when they contain placeholders only.
