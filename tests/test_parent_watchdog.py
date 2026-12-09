"""Unit & end-to-end tests for ParentProcessWatchdog (Force-Quit auto-cleanup)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

from mlx_het_turbo.server.watchdog import ParentProcessWatchdog


def test_watchdog_triggers_immediately_on_stdin_eof() -> None:
    r_fd, w_fd = os.pipe()
    triggered = threading.Event()
    reasons: list[str] = []

    wd = ParentProcessWatchdog(
        parent_pid=None,
        watch_stdin_eof=True,
        stdin_fd=r_fd,
        force_exit_timeout_s=10.0,
        on_parent_exit=lambda reason: (reasons.append(reason), triggered.set()),
        force_exit_fn=lambda _code: None,
    ).start()

    try:
        # While pipe is open, watchdog must stay idle.
        time.sleep(0.08)
        assert not triggered.is_set()

        # Closing write end simulates kernel closing parent FDs on SIGKILL (Force Quit).
        os.close(w_fd)
        w_fd = -1
        assert triggered.wait(timeout=1.5), "Watchdog did not react to stdin EOF!"
        assert reasons == ["stdin_eof"]
    finally:
        wd.disarm()
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


def test_watchdog_disarm_prevents_trigger_on_intentional_shutdown() -> None:
    r_fd, w_fd = os.pipe()
    triggered = threading.Event()

    wd = ParentProcessWatchdog(
        parent_pid=None,
        watch_stdin_eof=True,
        stdin_fd=r_fd,
        force_exit_timeout_s=10.0,
        on_parent_exit=lambda _reason: triggered.set(),
        force_exit_fn=lambda _code: None,
    ).start()

    try:
        wd.disarm()
        os.close(w_fd)
        w_fd = -1
        time.sleep(0.15)
        assert not triggered.is_set()
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


def test_watchdog_hard_timeout_failsafe_runs_when_shutdown_blocks() -> None:
    r_fd, w_fd = os.pipe()
    hard_timeout_ran = threading.Event()
    exit_codes: list[int] = []
    block_ev = threading.Event()

    def _stuck_shutdown(_reason: str) -> None:
        block_ev.wait(timeout=2.0)

    wd = ParentProcessWatchdog(
        parent_pid=None,
        watch_stdin_eof=True,
        stdin_fd=r_fd,
        force_exit_timeout_s=0.2,
        on_parent_exit=_stuck_shutdown,
        on_hard_timeout=lambda: hard_timeout_ran.set(),
        force_exit_fn=lambda code: exit_codes.append(code),
    ).start()

    try:
        os.close(w_fd)
        w_fd = -1
        assert hard_timeout_ran.wait(timeout=1.5)
        time.sleep(0.05)
        assert exit_codes == [0]
    finally:
        block_ev.set()
        wd.disarm()
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


def test_watchdog_subprocess_exits_cleanly_when_keepalive_pipe_closes() -> None:
    code = (
        "import os, signal, time\n"
        "from mlx_het_turbo.server.watchdog import start_parent_watchdog_from_env\n"
        "def _on_exit(reason):\n"
        "    print(f'WATCHDOG_FIRED:{reason}', flush=True)\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "start_parent_watchdog_from_env(on_parent_exit=_on_exit, force_exit_timeout_s=2.0)\n"
        "print('READY', flush=True)\n"
        "time.sleep(30)\n"
    )
    env = dict(os.environ)
    env["MLX_HET_PARENT_PID"] = str(os.getpid())
    env["MLX_HET_WATCH_STDIN_EOF"] = "1"

    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None and proc.stdin is not None
        ready_line = proc.stdout.readline().strip()
        assert ready_line == "READY"
        assert proc.poll() is None

        # Closing stdin simulates parent death (even SIGKILL).
        proc.stdin.close()
        proc.wait(timeout=3.0)
        out = proc.stdout.read()
        assert "WATCHDOG_FIRED:stdin_eof" in out
        assert proc.returncode is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
