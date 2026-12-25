#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv"
CHASSIS_BIN="$VENV_DIR/bin/chassis"

cd "$ROOT_DIR"

# 1. Bootstrap Python virtual environment and install Chassis if needed
if [[ ! -x "$CHASSIS_BIN" ]]; then
  echo "[chassis] Setting up Python virtual environment in $VENV_DIR..."
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR" --python 3.12+ 2>/dev/null || uv venv "$VENV_DIR"
    uv pip install --python "$VENV_DIR/bin/python" -e ".[hf]"
  else
    python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/python" -m pip install --upgrade pip
    "$VENV_DIR/bin/python" -m pip install -e ".[hf]"
  fi
fi

# 2. Build the React Web SPA bundle if missing
if [[ ! -f "$ROOT_DIR/src/chassis/web/dist/index.html" ]]; then
  if command -v npm >/dev/null 2>&1 && [[ -f "$ROOT_DIR/web/package.json" ]]; then
    echo "[chassis] Building Web SPA bundle..."
    npm --prefix "$ROOT_DIR/web" install --no-audit --no-fund
    npm --prefix "$ROOT_DIR/web" run build
  else
    echo "[chassis] Warning: Web SPA bundle missing and npm not found; continuing with CLI wizard."
  fi
fi

# 3. Launch the interactive (or flag-driven) Chassis setup wizard
exec "$CHASSIS_BIN" init "$@"
