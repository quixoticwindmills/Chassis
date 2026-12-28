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
