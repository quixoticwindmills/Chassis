#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHASSIS_BIN="$ROOT_DIR/.venv/bin/chassis"

if [[ ! -x "$CHASSIS_BIN" ]]; then
  echo "[chassis] Virtual environment not initialized. Run ./setup.sh first." >&2
  exit 1
fi

# Pass --help / -h straight through without checking running instances
for arg in "$@"; do
  if [[ "$arg" == "--help" || "$arg" == "-h" ]]; then
    exec "$CHASSIS_BIN" gui "$@"
  fi
done

# Check for an already-running Chassis control-plane instance (`chassis gui` / `chassis daemon`)
# Note: llama-swap runs as a decoupled sibling service and is intentionally left untouched.
find_running_chassis_pids() {
  if command -v pgrep >/dev/null 2>&1; then
    pgrep -f "(chassis|chassis\.cli\.main)[[:space:]]+(gui|daemon)([[:space:]]|$)" 2>/dev/null \
      | awk -v self="$$" -v parent="$PPID" '$1 != self && $1 != parent { print $1 }' || true
  fi
}

mapfile -t RUNNING_PIDS < <(find_running_chassis_pids)

if (( ${#RUNNING_PIDS[@]} > 0 )); then
  echo "[chassis] Existing Chassis control plane detected (PID: ${RUNNING_PIDS[*]})."
  if [[ ! -t 0 ]]; then
    echo "[chassis] Non-interactive shell: stop the existing instance first before restarting." >&2
    exit 1
  fi

  read -r -p "[chassis] Gracefully stop the existing Chassis instance and restart? [y/N] " REPLY
  case "$REPLY" in
    [yY]|[yY][eE][sS])
      echo "[chassis] Sending SIGTERM to PID(s): ${RUNNING_PIDS[*]}..."
      kill -TERM "${RUNNING_PIDS[@]}" 2>/dev/null || true

      # Wait up to 5 seconds for graceful FastAPI lifespan shutdown & SQLite WAL close
      for _ in {1..50}; do
        STILL_ALIVE=()
        for pid in "${RUNNING_PIDS[@]}"; do
          if kill -0 "$pid" 2>/dev/null; then
            STILL_ALIVE+=("$pid")
          fi
        done
        if (( ${#STILL_ALIVE[@]} == 0 )); then
          break
        fi
        sleep 0.1
      done

      if (( ${#STILL_ALIVE[@]} > 0 )); then
        echo "[chassis] Instance did not exit cleanly after 5s; forcing SIGKILL on PID(s): ${STILL_ALIVE[*]}..."
        kill -KILL "${STILL_ALIVE[@]}" 2>/dev/null || true
        sleep 0.2
      fi
      echo "[chassis] Previous instance stopped. Starting fresh Chassis control plane..."
      ;;
    *)
      echo "[chassis] Keeping existing Chassis instance running."
      exit 0
      ;;
  esac
fi

exec "$CHASSIS_BIN" gui "$@"
