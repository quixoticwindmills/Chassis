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
from collections.abc import Awaitable, Callable
from pathlib import Path

_CHUNK_SIZE = 4096
_DEFAULT_TERMINATE_GRACE_S = 3.5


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


async def close_writer(writer: asyncio.StreamWriter | None) -> None:
    """Close an asyncio StreamWriter and suppress shutdown errors."""
    if writer is None:
        return
    writer.close()
    with contextlib.suppress(Exception):
        await writer.wait_closed()


async def connect_with_retry(
    connect_fn: Callable[[], Awaitable[tuple[asyncio.StreamReader, asyncio.StreamWriter]]],
    *,
    startup_timeout_s: float = 30.0,
    client_reader: asyncio.StreamReader | None = None,
    shutdown_event: asyncio.Event | None = None,
    interval_s: float = 0.04,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
    """Retry establishing the backend stream until timeout, client EOF, or shutdown."""
    max_attempts = max(25, int(startup_timeout_s / interval_s))
    for _ in range(max_attempts):
        if shutdown_event is not None and shutdown_event.is_set():
            return None
        if client_reader is not None and client_reader.at_eof():
            return None
        try:
            return await connect_fn()
        except OSError:
            if shutdown_event is not None:
                try:
                    await asyncio.wait_for(shutdown_event.wait(), timeout=interval_s)
                    return None
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(interval_s)
    return None


async def bridge_streams(
    reader_a: asyncio.StreamReader,
    writer_a: asyncio.StreamWriter,
    reader_b: asyncio.StreamReader,
    writer_b: asyncio.StreamWriter,
) -> None:
    """Bidirectionally forward two asyncio streams with clean half-close and cancellation."""
    t1 = asyncio.create_task(_pipe_stream(reader_a, writer_b))
    t2 = asyncio.create_task(_pipe_stream(reader_b, writer_a))
    try:
        done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
        for finished in done:
            other_writer = writer_b if finished is t1 else writer_a
            failed = finished.cancelled() or finished.exception() is not None
            if failed or not other_writer.can_write_eof():
                for task in pending:
                    task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    except asyncio.CancelledError:
        t1.cancel()
        t2.cancel()
        await asyncio.gather(t1, t2, return_exceptions=True)
        raise


async def shutdown_bridge_server(
    server: asyncio.AbstractServer | None,
    active_tasks: set[asyncio.Task[None]],
    shutdown_event: asyncio.Event,
) -> None:
    """Signal shutdown, cancel/await all active client tasks, and close the server cleanly."""
    shutdown_event.set()
    if server is not None:
        server.close()
    tasks = list(active_tasks)
    current = asyncio.current_task()
    for task in tasks:
        if task is not current and not task.done():
            task.cancel()
    if tasks:
        pending = [t for t in tasks if t is not current]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    if server is not None:
        with contextlib.suppress(Exception):
            await server.wait_closed()


async def _handle_uds_client(
    uds_reader: asyncio.StreamReader,
    uds_writer: asyncio.StreamWriter,
    inner_port: int,
    startup_timeout_s: float = 30.0,
    shutdown_event: asyncio.Event | None = None,
) -> None:
    tcp_writer: asyncio.StreamWriter | None = None
    try:
        conn = await connect_with_retry(
            lambda: asyncio.open_connection("127.0.0.1", inner_port),
            startup_timeout_s=startup_timeout_s,
            client_reader=uds_reader,
            shutdown_event=shutdown_event,
        )
        if conn is None:
            return
        tcp_reader, tcp_writer = conn

        sock = tcp_writer.get_extra_info("socket")
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        await bridge_streams(uds_reader, uds_writer, tcp_reader, tcp_writer)
    finally:
        await close_writer(tcp_writer)
        await close_writer(uds_writer)


async def _terminate_child(
    proc: subprocess.Popen[bytes],
    grace_s: float = _DEFAULT_TERMINATE_GRACE_S,
    is_exited: Callable[[], bool] | None = None,
) -> None:
    def _done() -> bool:
        if is_exited is not None and is_exited():
            return True
        return proc.poll() is not None

    if _done():
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        proc.terminate()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace_s
    while loop.time() < deadline:
        if _done():
            return
        await asyncio.sleep(0.05)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    kill_deadline = loop.time() + 1.0
    while loop.time() < kill_deadline:
        if _done():
            return
        await asyncio.sleep(0.02)
    with contextlib.suppress(Exception):
        proc.wait(timeout=0.5)


async def run_sandbox_init(
    uds_path: Path,
    inner_port: int,
    engine_argv: list[str],
    startup_timeout_s: float = 30.0,
) -> int:
    """Bind the sandbox UDS bridge, supervise the engine child, and forward streams with zero buffering."""
    if not engine_argv:
        print("chassis _sandbox-init: missing engine command after '--'", file=sys.stderr)
        return 2

    uds_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(uds_path.parent, 0o700)
    with contextlib.suppress(OSError):
        uds_path.unlink()

    shutdown_event = asyncio.Event()
    active_tasks: set[asyncio.Task[None]] = set()

    async def _on_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            active_tasks.add(task)
        try:
            await _handle_uds_client(
                reader,
                writer,
                inner_port,
                startup_timeout_s=startup_timeout_s,
                shutdown_event=shutdown_event,
            )
        finally:
            if task is not None:
                active_tasks.discard(task)

    # Bind UDS with restrictive umask (0o077) + explicit chmod 0600 so no other local user can connect
    prev_umask = os.umask(0o077)
    try:
        server = await asyncio.start_unix_server(_on_client, path=str(uds_path))
        with contextlib.suppress(OSError):
            os.chmod(uds_path, 0o600)
    finally:
        os.umask(prev_umask)

    child = subprocess.Popen(engine_argv, start_new_session=True)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    child_exit_code: int | None = None

    def _on_signal() -> None:
        stop_event.set()

    def _reap_children() -> None:
        nonlocal child_exit_code
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            except OSError:
                break
            if pid == 0:
                break
            if pid == child.pid:
                child_exit_code = os.waitstatus_to_exitcode(status)

    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, _on_signal)
    with contextlib.suppress(NotImplementedError, AttributeError):
        loop.add_signal_handler(signal.SIGCHLD, _reap_children)

    def _child_exited() -> bool:
        return child_exit_code is not None or child.poll() is not None

    exit_code = 0
    try:
        while not stop_event.is_set():
            if child_exit_code is not None:
                exit_code = child_exit_code
                break
            rc = child.poll()
            if rc is not None:
                exit_code = rc
                break
            await asyncio.sleep(0.05)
        else:
            await _terminate_child(child, is_exited=_child_exited)
            exit_code = 0
    finally:
        if not _child_exited():
            await _terminate_child(child, is_exited=_child_exited)
        await shutdown_bridge_server(server, active_tasks, shutdown_event)
        with contextlib.suppress(OSError):
            uds_path.unlink()

    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chassis _sandbox-init")
    parser.add_argument("--uds", required=True, help="Unix domain socket path inside sandbox")
    parser.add_argument("--inner-port", required=True, type=int, help="Inner engine loopback TCP port")
    parser.add_argument("--startup-timeout", default=30.0, type=float, help="Engine startup wait timeout in seconds")
    parser.add_argument("engine_cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    cmd = list(args.engine_cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    return asyncio.run(run_sandbox_init(Path(args.uds), args.inner_port, cmd, args.startup_timeout))


if __name__ == "__main__":
    raise SystemExit(main())
