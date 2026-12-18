#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${MLX_PYTHON:-}" ]]; then
  PYTHON="$MLX_PYTHON"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
elif [[ -x "$HOME/.local/share/uv/tools/mlx-lm/bin/python" ]]; then
  PYTHON="$HOME/.local/share/uv/tools/mlx-lm/bin/python"
else
  PYTHON="$(command -v python3)"
fi

exec "$PYTHON" "$@"
