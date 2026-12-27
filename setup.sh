#!/bin/sh
set -eu
ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CHASSIS_HOME=${CHASSIS_HOME:-$HOME/.local/share/chassis}
NO_WIZARD=0
NO_HF=0
_argc=$#
_i=0
while [ "$_i" -lt "$_argc" ]; do
  _arg=$1
  shift
  _i=$((_i + 1))
  case "$_arg" in
    --chassis-home)
      if [ "$_i" -ge "$_argc" ]; then
        echo "[chassis] --chassis-home requires a path argument" >&2
        exit 2
      fi
      CHASSIS_HOME=$1
      shift
      _i=$((_i + 1))
      ;;
    --chassis-home=*) CHASSIS_HOME=${_arg#--chassis-home=} ;;
    --no-wizard) NO_WIZARD=1 ;;
    --no-hf) NO_HF=1 ;;
    *) set -- "$@" "$_arg" ;;
  esac
done
export CHASSIS_HOME
export UV_PYTHON_INSTALL_DIR="$CHASSIS_HOME/data/python"
export UV_CACHE_DIR="$CHASSIS_HOME/data/cache/uv"
mkdir -p "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR"
VENV_DIR="$ROOT_DIR/.venv"
CHASSIS_BIN="$VENV_DIR/bin/chassis"
cd "$ROOT_DIR"
if [ ! -x "$CHASSIS_BIN" ]; then
  echo "[chassis] Setting up Python virtual environment in $VENV_DIR (CHASSIS_HOME=$CHASSIS_HOME)..."
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR" --python ">=3.12" 2>/dev/null || uv venv "$VENV_DIR"
    if [ "$NO_HF" -eq 1 ]; then
      uv pip install --python "$VENV_DIR/bin/python" -e .
    else
      uv pip install --python "$VENV_DIR/bin/python" -e ".[hf]"
    fi
  else
    python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/python" -m pip install --upgrade pip
    if [ "$NO_HF" -eq 1 ]; then
      "$VENV_DIR/bin/python" -m pip install -e .
    else
      "$VENV_DIR/bin/python" -m pip install -e ".[hf]"
    fi
  fi
fi
if [ ! -f "$ROOT_DIR/src/chassis/web/dist/index.html" ]; then
  if command -v npm >/dev/null 2>&1 && [ -f "$ROOT_DIR/web/package.json" ]; then
    echo "[chassis] Building Web SPA bundle..."
    npm --prefix "$ROOT_DIR/web" install --no-audit --no-fund
    npm --prefix "$ROOT_DIR/web" run build
  else
    echo "[chassis] Warning: Web SPA bundle missing and npm not found; continuing."
  fi
fi
if [ "$NO_WIZARD" -eq 1 ]; then
  exec "$CHASSIS_BIN" init --workspace-only --home "$CHASSIS_HOME" --json
else
  exec "$CHASSIS_BIN" init --chassis-home "$CHASSIS_HOME" "$@"
fi
