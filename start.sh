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
_daemon_cmd() {
  if [ -n "$CHASSIS_HOME_ARG" ]; then
    "$CHASSIS_BIN" daemon "$1" --chassis-home "$CHASSIS_HOME_ARG"
  else
    "$CHASSIS_BIN" daemon "$1"
  fi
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
