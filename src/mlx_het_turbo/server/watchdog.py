"""Parent-process lifecycle watchdog for desktop-managed mlx-het-turbo processes.

When Picavinci.app spawns `mlx-het-turbo serve` (or `download-model`), it passes:
  - `MLX_HET_PARENT_PID=<pid>`
  - `MLX_HET_WATCH_STDIN_EOF=1` with a dedicated keepalive pipe attached to fd 0.

If the parent macOS app quits normally (Cmd+Q), is force-quit (SIGKILL / Opt+Cmd+Esc),
or crashes, the kernel immediately closes the write end of the keepalive pipe, causing
`os.read(stdin_fd, 64)` to return `b""` within milliseconds at 0% CPU. As a second
independent safety net, a lightweight poll verifies that `parent_pid` is still alive
and has not been reparented to launchd (`ppid == 1`).
"""

from __future__ import annotations

import os
import threading
import time
from typing import Callable


def _is_pid_alive(pid: int) -> bool:
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists under a different UID.
        return True
    except OSError:
        return False


class ParentProcessWatchdog:
    """Watches parent desktop process liveness via kernel stdin-EOF + PID polling."""

    def __init__(
        self,
        *,
        parent_pid: int | None = None,
        watch_stdin_eof: bool = False,
        stdin_fd: int = 0,
        poll_interval_s: float = 0.5,
        force_exit_timeout_s: float = 4.0,
        on_parent_exit: Callable[[str], None],
        on_hard_timeout: Callable[[], None] | None = None,
        force_exit_fn: Callable[[int], None] = os._exit,
    ) -> None:
        self.parent_pid = parent_pid if (parent_pid is not None and parent_pid > 1) else None
        self.watch_stdin_eof = bool(watch_stdin_eof)
        self.stdin_fd = int(stdin_fd)
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.force_exit_timeout_s = max(0.1, float(force_exit_timeout_s))
        self._on_parent_exit = on_parent_exit
        self._on_hard_timeout = on_hard_timeout
        self._force_exit_fn = force_exit_fn

        self._initial_ppid = os.getppid()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._triggered = False
        self._disarmed = False
        self._threads: list[threading.Thread] = []

    @property
    def triggered(self) -> bool:
        return self._triggered

    def start(self) -> "ParentProcessWatchdog":
        if self.watch_stdin_eof:
            t_eof = threading.Thread(
                target=self._watch_stdin_loop,
                name="picavinci-stdin-watchdog",
                daemon=True,
            )
            t_eof.start()
            self._threads.append(t_eof)

        if self.parent_pid is not None:
            t_pid = threading.Thread(
                target=self._watch_pid_loop,
                name="picavinci-pid-watchdog",
                daemon=True,
            )
            t_pid.start()
            self._threads.append(t_pid)

        return self

    def disarm(self) -> None:
        with self._lock:
            self._disarmed = True
        self._stop_event.set()

    def _watch_stdin_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                chunk = os.read(self.stdin_fd, 64)
            except OSError:
                self._trigger("stdin_closed")
                return
            if chunk == b"":
                self._trigger("stdin_eof")
                return

    def _watch_pid_loop(self) -> None:
        assert self.parent_pid is not None
        target_pid = self.parent_pid
        # Only trust ppid reparenting check when target_pid was our actual direct parent at startup.
        track_ppid = self._initial_ppid == target_pid
        while not self._stop_event.wait(self.poll_interval_s):
            if track_ppid and os.getppid() != target_pid:
                self._trigger(f"reparented_ppid:{os.getppid()}")
                return
            if not _is_pid_alive(target_pid):
                self._trigger(f"parent_pid_gone:{target_pid}")
                return

    def _trigger(self, reason: str) -> None:
        with self._lock:
            if self._triggered or self._disarmed:
                return
            self._triggered = True
            self._stop_event.set()

        # Failsafe timer: if graceful Metal/DiT teardown stalls after Force Quit, force-release RAM.
        def _hard_exit_failsafe() -> None:
            time.sleep(self.force_exit_timeout_s)
            if self._disarmed:
                return
            if self._on_hard_timeout is not None:
                try:
                    self._on_hard_timeout()
                except Exception:
                    pass
            try:
                self._force_exit_fn(0)
            except Exception:
                pass

        threading.Thread(
            target=_hard_exit_failsafe,
            name="picavinci-force-exit-failsafe",
            daemon=True,
        ).start()

        try:
            self._on_parent_exit(reason)
        except Exception:
            pass


def start_parent_watchdog_from_env(
    *,
    on_parent_exit: Callable[[str], None],
    on_hard_timeout: Callable[[], None] | None = None,
    force_exit_timeout_s: float = 4.0,
) -> ParentProcessWatchdog | None:
    """Start watchdog if launched by Picavinci.app (`MLX_HET_PARENT_PID` / `MLX_HET_WATCH_STDIN_EOF`)."""
    raw_pid = os.environ.get("MLX_HET_PARENT_PID", "").strip()
    parent_pid: int | None = None
    if raw_pid:
        try:
            parsed = int(raw_pid)
            if parsed > 1:
                parent_pid = parsed
        except ValueError:
            parent_pid = None

    watch_stdin = os.environ.get("MLX_HET_WATCH_STDIN_EOF", "").strip().lower() in {"1", "true", "yes"}
    if parent_pid is None and not watch_stdin:
        return None

    return ParentProcessWatchdog(
        parent_pid=parent_pid,
        watch_stdin_eof=watch_stdin,
        stdin_fd=0,
        poll_interval_s=0.5,
        force_exit_timeout_s=force_exit_timeout_s,
        on_parent_exit=on_parent_exit,
        on_hard_timeout=on_hard_timeout,
    ).start()
