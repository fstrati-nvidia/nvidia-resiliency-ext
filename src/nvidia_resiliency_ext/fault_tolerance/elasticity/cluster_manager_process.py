# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runs the ClusterManager (CM) in a child process of the job-controller.

The ElasticManager (EM) holds a ``ClusterManagerProcess``: it implements the ``ClusterManager``
interface and forwards each call to the CM in the child. So a CM that crashes or hangs never stops
the EM, the rendezvous or training; the EM only sees ``observe().alive`` turn False, and growing and
releasing pause until the CM is back.

The two processes talk over two Unix domain sockets, with ``IpcConnector``:

- EM -> CM: one ``_Request`` per call, numbered by the EM side, on a socket the child receives on
  (one per child, so a restarted child never shares the old one's path). The EM side holds the
  requests until the child's first report, since the socket may not exist before.
- CM -> EM: ``(generation, sent_at, Observation)`` every ``report_interval`` seconds, even when
  nothing changed, so a silent child is a hung one. ``applied_request`` is in the EM side's
  numbering; ``sent_at`` is the child's ``time.monotonic()``, the same clock as the EM side's on
  one node.

The child exits when the EM side asks it to, or when a report can't be sent (the job-controller is
gone), so it never outlives the job-controller.

Restarts: when the child exits, or stops reporting for ``stale_after`` seconds (then it is killed),
the next ``observe()`` restarts it after a wait that doubles after each quick failure. Requests the
old child hadn't applied are lost, and count as applied: as for every call, the EM checks the
result in ``observe()``. After a restart the last desired capacity is sent again, so a new CM
doesn't run with an outdated throttle.
"""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import subprocess  # nosec B404 - the child is this module, started without a shell
import tempfile
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

from ...shared_utils.log_manager import LogConfig, setup_logger
from ..child_process import read_child_args, spawn_child, wait_or_kill_child
from ..ipc_connector import IpcConnector
from .cluster_manager import ClusterManager, Observation

log = logging.getLogger(LogConfig.name)

# The calls that are forwarded to the CM. observe() is answered from the latest report.
_REQUESTS = ("probe", "set_desired_capacity", "release")


@dataclass(frozen=True)
class _Request:
    number: int
    method: str
    args: Tuple[Any, ...]


@dataclass(frozen=True)
class _ChildArgs:
    # Builds the CM in the child; must be picklable by reference (a class or a module-level
    # function, or a functools.partial of one).
    factory: Callable[[], ClusterManager]
    report_interval: float
    # The number of the first request this child gets; earlier ones count as applied.
    first_request: int
    generation: int
    requests_socket: str
    reports_socket: str


# --- The child -------------------------------------------------------------------------------------


class _RequestNumbers:
    """Maps the CM's request numbers to the EM side's, to report ``applied_request``."""

    def __init__(self, applied: int):
        self._applied = applied
        # (the CM's number, or None if the call failed; the EM side's number), in order.
        self._pending: List[Tuple[Optional[int], int]] = []

    def add(self, cm_number: Optional[int], number: int) -> None:
        self._pending.append((cm_number, number))

    def applied(self, cm_applied: int) -> int:
        while self._pending and (self._pending[0][0] is None or self._pending[0][0] <= cm_applied):
            self._applied = self._pending.pop(0)[1]
        return self._applied


def serve(
    cm: ClusterManager,
    requests: "queue.Queue[Optional[_Request]]",
    report: Callable[[Observation], None],
    report_interval: float,
    first_request: int = 1,
) -> None:
    """The child's loop: apply the requests in order, and report every ``report_interval``.

    Returns when ``requests`` yields None (the EM side asked to stop) or ``report`` raises (the
    EM side is gone).
    """
    numbers = _RequestNumbers(first_request - 1)
    errors: List[str] = []
    cm.start()
    try:
        while True:
            deadline = time.monotonic() + report_interval
            while True:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                try:
                    request = requests.get(timeout=timeout)
                except queue.Empty:
                    break
                if request is None:
                    return
                cm_number: Optional[int] = None
                try:
                    if request.method not in _REQUESTS:
                        raise ValueError(f"unknown request {request.method!r}")
                    cm_number = getattr(cm, request.method)(*request.args)
                except Exception as e:  # Report it; keep serving.
                    log.exception("CM failed on %s%s", request.method, request.args)
                    errors.append(f"{request.method}: {e}")
                numbers.add(cm_number, request.number)
            observation = cm.observe()
            observation = replace(
                observation,
                applied_request=numbers.applied(observation.applied_request),
                errors=observation.errors + tuple(errors),
            )
            errors = []
            try:
                report(observation)
            except OSError as e:
                log.warning("Cannot report to the job-controller (%s); exiting", e)
                return
    finally:
        cm.close()


def main() -> None:
    """Entry point of the process that ClusterManagerProcess starts."""
    args = read_child_args()
    if args is None:
        raise RuntimeError("The ClusterManager process must be started by the job-controller")
    setup_logger(force_reset=True, node_local_tmp_prefix="clustermanager")
    requests = IpcConnector(args.requests_socket)
    requests.start_receiving()
    reports = IpcConnector(args.reports_socket)

    def report(observation: Observation) -> None:
        reports.send((args.generation, time.monotonic(), observation))

    try:
        serve(
            args.factory(),
            requests.received_messages,
            report,
            args.report_interval,
            args.first_request,
        )
    finally:
        requests.stop_receiving()


# --- The EM side -----------------------------------------------------------------------------------


class ClusterManagerProcess(ClusterManager):
    """The EM's handle on a CM that runs in a child process. See the module docstring.

    Args:
        factory: builds the CM in the child; picklable by reference.
        report_interval: seconds between the child's reports.
        stale_after: seconds without a report after which the child counts as hung, and is
            killed and restarted. Default: 5 reports.
        start_timeout: seconds a new child has to send its first report (it starts a fresh
            interpreter and imports NVRx), before it counts as hung.
        restart_wait: (first, longest) wait in seconds before restarting a child that died. The
            wait doubles after each child that ran less than the longest wait.
        socket_dir: where the two sockets go. Default: the temporary directory.
        popen_kwargs: for subprocess.Popen, e.g. stderr.
    """

    MODULE = "nvidia_resiliency_ext.fault_tolerance.elasticity.cluster_manager_process"
    STOP_TIMEOUT = 5.0

    def __init__(
        self,
        factory: Callable[[], ClusterManager],
        report_interval: float = 1.0,
        stale_after: Optional[float] = None,
        start_timeout: float = 120.0,
        restart_wait: Tuple[float, float] = (1.0, 60.0),
        socket_dir: Optional[str] = None,
        **popen_kwargs: Any,
    ) -> None:
        self._factory = factory
        self._report_interval = report_interval
        self._stale_after = stale_after if stale_after is not None else 5 * report_interval
        self._start_timeout = start_timeout
        self._first_wait, self._longest_wait = restart_wait
        self._socket_prefix = os.path.join(
            socket_dir or tempfile.gettempdir(), f"nvrx_cluster_manager_{os.getpid()}"
        )
        self._popen_kwargs = popen_kwargs
        self._reports: Optional[IpcConnector] = None
        self._requests: Optional[IpcConnector] = None
        self._proc: Optional[subprocess.Popen] = None
        self._generation = 0
        self._started_at = 0.0
        self._restart_wait = self._first_wait
        self._restart_at: Optional[float] = None
        self._closed = False
        self._last_request = 0
        self._first_request_of_generation = 1
        self._unsent: List[_Request] = []
        self._desired_capacity: Optional[int] = None
        # (generation, observation, child's monotonic time when sent).
        self._latest: Optional[Tuple[int, Observation, float]] = None

    @property
    def restarts(self) -> int:
        """How many times the child was restarted."""
        return max(self._generation - 1, 0)

    def start(self) -> None:
        if self._reports is not None:
            raise RuntimeError("ClusterManagerProcess already started")
        self._reports = IpcConnector(f"{self._socket_prefix}_reports.sock")
        self._reports.start_receiving()
        self._spawn()

    def observe(self) -> Observation:
        """Return the child's latest report; restart the child if it died or hung."""
        self._receive_reports()
        self._check_child()
        self._flush()
        latest = self._latest
        if latest is None:
            return Observation(observed_at=0.0, alive=False, applied_request=self._applied_floor())
        generation, observation, sent_at = latest
        current = generation == self._generation
        alive = (
            observation.alive
            and current
            and self._proc is not None
            and self._proc.poll() is None
            and time.monotonic() - sent_at <= self._stale_after
        )
        if not current:
            observation = replace(observation, applied_request=self._applied_floor())
        return observation if alive == observation.alive else replace(observation, alive=alive)

    def probe(self, node_counts: Sequence[int]) -> int:
        return self._send("probe", (tuple(node_counts),))

    def set_desired_capacity(self, tasks: int) -> int:
        self._desired_capacity = tasks
        return self._send("set_desired_capacity", (tasks,))

    def release(self, nodes: Iterable[str]) -> int:
        return self._send("release", (tuple(nodes),))

    def close(self) -> None:
        self._closed = True
        proc = self._proc
        if proc is not None:
            if self._requests is not None and proc.poll() is None:
                with contextlib.suppress(OSError):
                    self._requests.send(None)  # the child stops serving and exits
            wait_or_kill_child(proc, self.STOP_TIMEOUT)
            self._remove_requests_socket()
        if self._reports is not None:
            self._reports.stop_receiving()

    # --- Internals --------------------------------------------------------------------------------

    def _applied_floor(self) -> int:
        """Requests sent to earlier children count as applied."""
        return self._first_request_of_generation - 1

    def _spawn(self) -> None:
        assert self._reports is not None
        self._generation += 1
        self._first_request_of_generation = self._last_request + 1
        if self._unsent:
            log.warning("%d requests to the old ClusterManager process lost", len(self._unsent))
            self._unsent = []
        self._requests = IpcConnector(f"{self._socket_prefix}_{self._generation}.sock")
        args = _ChildArgs(
            factory=self._factory,
            report_interval=self._report_interval,
            first_request=self._first_request_of_generation,
            generation=self._generation,
            requests_socket=self._requests.socket_path,
            reports_socket=self._reports.socket_path,
        )
        self._proc = spawn_child(self.MODULE, args, **self._popen_kwargs)
        self._started_at = time.monotonic()
        log.info("Started the ClusterManager process (pid %s)", self._proc.pid)

    def _receive_reports(self) -> None:
        if self._reports is None:
            return
        for generation, sent_at, observation in self._reports.fetch_received():
            if generation == self._generation:
                self._latest = (generation, observation, sent_at)

    def _reported(self) -> bool:
        """Whether the current child has reported, so its requests socket exists."""
        return self._latest is not None and self._latest[0] == self._generation

    def _check_child(self) -> None:
        proc = self._proc
        if proc is None or self._closed:
            return
        now = time.monotonic()
        if proc.poll() is None:
            if self._reported():
                silent, limit = now - self._latest[2], self._stale_after
            else:
                silent, limit = now - self._started_at, self._start_timeout
            if silent <= limit:
                return
            log.warning("The ClusterManager process sent no report for %.0fs; killing it", silent)
            proc.kill()
            proc.wait()
        if self._restart_at is None:
            self._remove_requests_socket()
            if now - self._started_at >= self._longest_wait:
                self._restart_wait = self._first_wait
            self._restart_at = now + self._restart_wait
            log.warning(
                "The ClusterManager process exited with %s; restarting it in %.0fs",
                proc.returncode,
                self._restart_wait,
            )
            self._restart_wait = min(self._restart_wait * 2, self._longest_wait)
            return
        if now < self._restart_at:
            return
        self._restart_at = None
        self._spawn()
        if self._desired_capacity is not None:
            self._send("set_desired_capacity", (self._desired_capacity,))

    def _send(self, method: str, args: Tuple[Any, ...]) -> int:
        self._last_request += 1
        self._unsent.append(_Request(self._last_request, method, args))
        self._flush()
        return self._last_request

    def _flush(self) -> None:
        """Send the held requests, once the current child has reported."""
        if not self._unsent or not self._reported() or self._requests is None:
            return
        while self._unsent:
            try:
                self._requests.send(self._unsent[0])
            except OSError as e:
                log.warning(
                    "Failed to send %d requests to the ClusterManager process: %s",
                    len(self._unsent),
                    e,
                )
                self._unsent = []
                return
            self._unsent.pop(0)

    def _remove_requests_socket(self) -> None:
        """A killed child can't remove its socket."""
        if self._requests is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self._requests.socket_path)


if __name__ == "__main__":
    main()
