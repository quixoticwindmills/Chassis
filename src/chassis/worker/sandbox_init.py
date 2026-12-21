"""In-sandbox PID-1 stub (`chassis _sandbox-init`) bridging UDS <-> sandbox 127.0.0.1:<inner_port>.

Uses Python standard library only so it runs inside minimal `bwrap --unshare-net` sandboxes
with zero SSE buffering and clean child process-group teardown.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

_CHUNK_SIZE = 4096


async def _pipe_stream(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    try:
        while True:
            chunk = await reader.read(_CHUNK_SIZE)
            if not chunk:
                break
            writer.write(chunk)
            await writer.drain()
    except (ConnectionResetError, BrokenPipeError, OSError, asyncio.CancelledError):
        pass
    finally:
        if writer.can_write_eof():
            with contextlib.suppress(OSError):
                writer.write_eof()


async def _handle_uds_client(
    uds_reader: asyncio.StreamReader,
    uds_writer: asyncio.StreamWriter,
    inner_port: int,
) -> None:
    tcp_reader: asyncio.StreamReader | None = None
    tcp_writer: asyncio.StreamWriter | None = None
    try:
        # Retry while slow-starting GPU inference engines initialize on sandbox loopback (~10s)
        last_exc: OSError | None = None
        for _ in range(250):
            try:
                tcp_reader, tcp_writer = await asyncio.open_connection("127.0.0.1", inner_port)
                last_exc = None
                break
            except OSError as exc:
                last_exc = exc
                await asyncio.sleep(0.04)
        if last_exc is not None or tcp_reader is None or tcp_writer is None:
            return

        sock = tcp_writer.get_extra_info("socket")
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        t1 = asyncio.create_task(_pipe_stream(uds_reader, tcp_writer))
        t2 = asyncio.create_task(_pipe_stream(tcp_reader, uds_writer))
        await asyncio.gather(t1, t2, return_exceptions=True)
    finally:
        if tcp_writer is not None:
            tcp_writer.close()
            with contextlib.suppress(Exception):
                await tcp_writer.wait_closed()
        uds_writer.close()
        with contextlib.suppress(Exception):
            await uds_writer.wait_closed()


def _terminate_child(proc: subprocess.Popen[bytes], grace_s: float = 4.0) -> None:
    if proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        proc.terminate()
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(Exception):
        proc.wait(timeout=1.0)


async def run_sandbox_init(uds_path: Path, inner_port: int, engine_argv: list[str]) -> int:
    """Bind the sandbox UDS bridge, supervise the engine child, and forward streams with zero buffering."""
    if not engine_argv:
        print("chassis _sandbox-init: missing engine command after '--'", file=sys.stderr)
        return 2

    uds_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(uds_path.parent, 0o700)
    with contextlib.suppress(OSError):
        uds_path.unlink()

    # Bind UDS with restrictive umask (0o077) + explicit chmod 0600 so no other local user can connect
    prev_umask = os.umask(0o077)
    try:
        server = await asyncio.start_unix_server(
            lambda r, w: _handle_uds_client(r, w, inner_port),
            path=str(uds_path),
        )
        with contextlib.suppress(OSError):
            os.chmod(uds_path, 0o600)
    finally:
        os.umask(prev_umask)

    child = subprocess.Popen(engine_argv, start_new_session=True)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _on_signal() -> None:
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, _on_signal)

    exit_code = 0
    try:
        while not stop_event.is_set():
            rc = child.poll()
            if rc is not None:
                exit_code = rc
                break
            await asyncio.sleep(0.05)
        else:
            _terminate_child(child)
            exit_code = 0
    finally:
        if child.poll() is None:
            _terminate_child(child)
        server.close()
        with contextlib.suppress(Exception):
            await server.wait_closed()
        with contextlib.suppress(OSError):
            uds_path.unlink()

    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chassis _sandbox-init")
    parser.add_argument("--uds", required=True, help="Unix domain socket path inside sandbox")
    parser.add_argument("--inner-port", required=True, type=int, help="Inner engine loopback TCP port")
    parser.add_argument("engine_cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    cmd = list(args.engine_cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    return asyncio.run(run_sandbox_init(Path(args.uds), args.inner_port, cmd))


if __name__ == "__main__":
    raise SystemExit(main())
