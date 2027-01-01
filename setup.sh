#!/bin/sh
set -eu
ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CHASSIS_HOME_ARG=""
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
      CHASSIS_HOME_ARG=$1
      shift
      _i=$((_i + 1))
      ;;
    --chassis-home=*) CHASSIS_HOME_ARG=${_arg#--chassis-home=} ;;
    --no-wizard) NO_WIZARD=1 ;;
    --no-hf) NO_HF=1 ;;
    *) set -- "$@" "$_arg" ;;
  esac
done
# Resolve CHASSIS_HOME: --chassis-home > CHASSIS_HOME env > .chassis-home > legacy ~/.chassis > default.
_HOME_FROM_POINTER=0
if [ -n "$CHASSIS_HOME_ARG" ]; then
  CHASSIS_HOME=$CHASSIS_HOME_ARG
elif [ -n "${CHASSIS_HOME:-}" ]; then
  :
elif [ -f "$ROOT_DIR/.chassis-home" ]; then
  _HOME_FROM_POINTER=1
  CHASSIS_HOME=$(awk '!/^[[:space:]]*#/ && NF {print $1; exit}' "$ROOT_DIR/.chassis-home" 2>/dev/null || true)
  if [ -z "${CHASSIS_HOME:-}" ]; then
    CHASSIS_HOME="$HOME/.local/share/chassis"
  fi
elif [ -e "$HOME/.chassis" ]; then
  CHASSIS_HOME="$HOME/.chassis"
else
  CHASSIS_HOME="$HOME/.local/share/chassis"
fi
case "$CHASSIS_HOME" in
  "~"*) CHASSIS_HOME="$HOME${CHASSIS_HOME#~}" ;;
esac
if [ "$_HOME_FROM_POINTER" -eq 1 ]; then
  case "$CHASSIS_HOME" in
    /*) ;;
    *) CHASSIS_HOME="$ROOT_DIR/$CHASSIS_HOME" ;;
  esac
fi
mkdir -p "$CHASSIS_HOME"
CHASSIS_HOME=$(CDPATH= cd -- "$CHASSIS_HOME" && pwd -P 2>/dev/null || pwd)
export CHASSIS_HOME
export UV_PYTHON_INSTALL_DIR="$CHASSIS_HOME/data/python"
export UV_CACHE_DIR="$CHASSIS_HOME/data/cache/uv"
export HF_HOME="$CHASSIS_HOME/data/cache/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export NPM_CONFIG_CACHE="$CHASSIS_HOME/data/cache/npm"
export npm_config_cache="$CHASSIS_HOME/data/cache/npm"
export XDG_CACHE_HOME="$CHASSIS_HOME/data/cache/xdg"
mkdir -p "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$HF_HOME" "$HF_HUB_CACHE" "$NPM_CONFIG_CACHE" "$XDG_CACHE_HOME"
printf '%s\n' "$CHASSIS_HOME" > "$ROOT_DIR/.chassis-home"
cat > "$ROOT_DIR/chassis" <<'CHASSIS_LAUNCHER_EOF'
#!/bin/sh
set -eu
ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -n "${CHASSIS_HOME:-}" ]; then
  :
elif [ -f "$ROOT_DIR/.chassis-home" ]; then
  CHASSIS_HOME=$(awk '!/^[[:space:]]*#/ && NF {print $1; exit}' "$ROOT_DIR/.chassis-home" 2>/dev/null || true)
fi
if [ -z "${CHASSIS_HOME:-}" ]; then
  CHASSIS_HOME="$HOME/.local/share/chassis"
fi
case "$CHASSIS_HOME" in
  "~"*) CHASSIS_HOME="$HOME${CHASSIS_HOME#~}" ;;
  /*) ;;
  *) CHASSIS_HOME="$ROOT_DIR/$CHASSIS_HOME" ;;
esac
export CHASSIS_HOME
export UV_PYTHON_INSTALL_DIR="$CHASSIS_HOME/data/python"
export UV_CACHE_DIR="$CHASSIS_HOME/data/cache/uv"
export HF_HOME="$CHASSIS_HOME/data/cache/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export NPM_CONFIG_CACHE="$CHASSIS_HOME/data/cache/npm"
export npm_config_cache="$CHASSIS_HOME/data/cache/npm"
export XDG_CACHE_HOME="$CHASSIS_HOME/data/cache/xdg"
mkdir -p "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$HF_HOME" "$HF_HUB_CACHE" "$NPM_CONFIG_CACHE" "$XDG_CACHE_HOME"
exec "$ROOT_DIR/.venv/bin/chassis" "$@"
CHASSIS_LAUNCHER_EOF
chmod +x "$ROOT_DIR/chassis"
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
  "$CHASSIS_BIN" init --workspace-only --chassis-home "$CHASSIS_HOME" --json
else
  "$CHASSIS_BIN" init --chassis-home "$CHASSIS_HOME" "$@"
fi
cat > "$ROOT_DIR/start.sh" <<'CHASSIS_START_EOF'
#!/bin/sh
set -eu
ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CHASSIS_BIN="${CHASSIS_BIN:-$ROOT_DIR/.venv/bin/chassis}"
if [ ! -x "$CHASSIS_BIN" ]; then
  echo "[chassis] Virtual environment not initialized. Run ./setup.sh first." >&2
  exit 1
fi
FOREGROUND=0
CHASSIS_HOME_ARG=""
_expect_home=0
for arg in "$@"; do
  if [ "$_expect_home" -eq 1 ]; then
    CHASSIS_HOME_ARG=$arg
    _expect_home=0
    continue
  fi
  case "$arg" in
    --help|-h) exec "$CHASSIS_BIN" gui "$@" ;;
    --foreground) FOREGROUND=1 ;;
    --chassis-home) _expect_home=1 ;;
    --chassis-home=*) CHASSIS_HOME_ARG=${arg#--chassis-home=} ;;
  esac
done
# Resolve CHASSIS_HOME: --chassis-home > CHASSIS_HOME env > .chassis-home > legacy ~/.chassis > default.
_HOME_FROM_POINTER=0
if [ -n "$CHASSIS_HOME_ARG" ]; then
  CHASSIS_HOME=$CHASSIS_HOME_ARG
elif [ -n "${CHASSIS_HOME:-}" ]; then
  :
elif [ -f "$ROOT_DIR/.chassis-home" ]; then
  _HOME_FROM_POINTER=1
  CHASSIS_HOME=$(awk '!/^[[:space:]]*#/ && NF {print $1; exit}' "$ROOT_DIR/.chassis-home" 2>/dev/null || true)
  if [ -z "${CHASSIS_HOME:-}" ]; then
    CHASSIS_HOME="$HOME/.local/share/chassis"
  fi
elif [ -e "$HOME/.chassis" ]; then
  CHASSIS_HOME="$HOME/.chassis"
else
  CHASSIS_HOME="$HOME/.local/share/chassis"
fi
case "$CHASSIS_HOME" in
  "~"*) CHASSIS_HOME="$HOME${CHASSIS_HOME#~}" ;;
esac
if [ "$_HOME_FROM_POINTER" -eq 1 ]; then
  case "$CHASSIS_HOME" in
    /*) ;;
    *) CHASSIS_HOME="$ROOT_DIR/$CHASSIS_HOME" ;;
  esac
fi
export CHASSIS_HOME
export UV_PYTHON_INSTALL_DIR="$CHASSIS_HOME/data/python"
export UV_CACHE_DIR="$CHASSIS_HOME/data/cache/uv"
export HF_HOME="$CHASSIS_HOME/data/cache/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export NPM_CONFIG_CACHE="$CHASSIS_HOME/data/cache/npm"
export npm_config_cache="$CHASSIS_HOME/data/cache/npm"
export XDG_CACHE_HOME="$CHASSIS_HOME/data/cache/xdg"
mkdir -p "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$HF_HOME" "$HF_HUB_CACHE" "$NPM_CONFIG_CACHE" "$XDG_CACHE_HOME"
_daemon_cmd() {
  "$CHASSIS_BIN" daemon "$1" --chassis-home "$CHASSIS_HOME"
}
if _daemon_cmd status >/dev/null 2>&1; then
  if [ ! -t 0 ]; then
    echo "[chassis] Daemon already running (non-interactive). Use 'chassis daemon restart' first." >&2
    exit 1
  fi
  printf '[chassis] Daemon already running. Restart it? [y/N] '
  IFS= read -r REPLY || REPLY=""
  case "$REPLY" in
    [yY]|[yY][eE][sS])
      if [ "$FOREGROUND" -eq 1 ]; then
        _daemon_cmd stop || exit 1
      else
        _daemon_cmd restart || exit 1
      fi
      ;;
    *) exit 0 ;;
  esac
fi
exec "$CHASSIS_BIN" gui "$@"
CHASSIS_START_EOF
chmod +x "$ROOT_DIR/start.sh"
