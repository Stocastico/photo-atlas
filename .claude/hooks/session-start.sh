#!/bin/bash
# Photo Atlas: SessionStart hook for Claude Code on the web.
# Installs the project and its dev tools (pytest, ruff, mypy) into .venv with uv.
set -euo pipefail

# Only run in the remote (web) environment; local setups manage their own venv.
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "$CLAUDE_PROJECT_DIR"

command -v uv >/dev/null || python3 -m pip install --quiet --root-user-action=ignore uv
uv sync --quiet

# Plain `python` / `pytest` / `ruff` resolve to the project's environment too.
echo "export PATH=\"$CLAUDE_PROJECT_DIR/.venv/bin:\$PATH\"" >> "$CLAUDE_ENV_FILE"

echo "Photo Atlas environment ready."
