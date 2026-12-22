# Project Coding Instructions

## Environment & Tooling
- Use `uv` and `pyproject.toml` for Python dependency management and running commands (never `pip` or `requirements.txt`).
- Before finishing multi-file edits, verify changes by running Ruff linting and the project's unit tests.

## Python Style Rules
- Organize Python code cleanly into classes and functions.
- End every comment with a period.
- Include docstrings with explicit `Args:` and `Returns:` sections for all functions and methods.

## Architecture & Workflow
- Keep changes minimal and scoped to the request.
- Explain any terminal commands before running them if they modify dependencies or database schemas.
