"""Minimal stdlib-only helper that loads a chmod-0600 env JSON file, unlinks it, and execs argv.

Prevents leaking worker environment variables into `/proc/<pid>/cmdline` under `systemd-run`.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 3 or args[1] != "--":
        print("Usage: python -m chassis.worker._env_exec <env.json> -- <cmd...>", file=sys.stderr)
        return 2
    env_file = Path(args[0])
    cmd = args[2:]
    try:
        raw = json.loads(env_file.read_text(encoding="utf-8"))
        env = {str(k): str(v) for k, v in raw.items()}
    finally:
        with contextlib.suppress(OSError):
            env_file.unlink()
    os.execvpe(cmd[0], cmd, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
