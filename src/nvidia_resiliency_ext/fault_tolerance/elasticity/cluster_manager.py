# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ClusterManager (CM) interface: what the ElasticManager (EM) asks of the scheduler.

The EM decides what capacity the job should have; a CM turns that into scheduler actions and reports
what the scheduler actually did. The interface doesn't depend on the scheduler: Slurm implements it
with the array throttle and ``sbatch --test-only``, and Kubernetes could with a Job's
``parallelism``.

The scheduler's units of work are called *tasks*: Slurm array tasks, or Kubernetes pods. A task
runs on one or more nodes and starts and ends as a whole.

Rules for every implementation:

- **Calls return at once.** ``probe``, ``set_desired_capacity`` and ``release`` only queue a request
  and return its number. Their effect, and any error, shows up later in ``observe()``.
- **Only the observation counts.** Whether a scheduler command reported success says little (an
  update can fail for tasks that already ended and still do what was wanted), so the EM decides from
  ``observe()`` alone.
- **Requests apply in the order they were made.** To release nodes, the EM lowers the capacity first
  and then releases, so the scheduler doesn't start new tasks in place of the released ones.
- **The task that hosts the control processes is never released.** A release that includes its
  nodes is refused, and the refusal shows as an error in ``observe()``.
- **One caller.** The EM calls the CM from its own thread only; implementations need not be
  thread-safe.

The CM runs in a child process of the job-controller, so a CM crash doesn't stop training; the EM
reaches it through ``ClusterManagerProcess`` (``cluster_manager_process``), which implements this
same interface.
"""

from __future__ import annotations

import abc
import enum
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple


class TaskState(str, enum.Enum):
    """The state of a task that hasn't ended yet. Ended tasks aren't observed."""

    PENDING = "pending"
    RUNNING = "running"
    # Ending: released, or finishing, and not gone yet. Its nodes aren't free yet.
    ENDING = "ending"


@dataclass(frozen=True)
class TaskInfo:
    """One task, as the scheduler reports it."""

    # The scheduler's id for the task (the Slurm array task id).
    task_id: str
    state: TaskState
    # Node addresses, once the task runs; empty while it is pending.
    nodes: Tuple[str, ...] = ()
    # Why a pending task waits, in the scheduler's words (Slurm: Resources, Priority,
    # JobArrayTaskLimit, QOSMaxNodePerUserLimit, ...). None if it isn't pending.
    reason: Optional[str] = None
    # Wall-clock time (time.time()) the scheduler expects a pending task to start; None if it gives
    # no estimate.
    start_estimate: Optional[float] = None
    # A pending task that won't start until something outside the job changes: a limit (e.g. a
    # QOS limit), a hold, or nodes or a partition that are unavailable. The CM decides from the
    # reason; waiting for resources or priority, or for the job's own capacity, isn't blocked.
    blocked: bool = False


@dataclass(frozen=True)
class ProbeResult:
    """When the scheduler expects a given number of extra nodes to start, without asking for them."""

    nodes: int
    # Wall-clock time (time.time()) of the expected start; None if there's no estimate or on error.
    start_estimate: Optional[float]
    # Wall-clock time of the probe.
    probed_at: float
    error: Optional[str] = None


@dataclass(frozen=True)
class Observation:
    """The scheduler's state as the CM last read it."""

    # Wall-clock time (time.time()) the scheduler's state was read.
    observed_at: float
    # Whether the CM still reads the scheduler (on Slurm: the Slurm helper updates its report). When
    # False, the rest is stale, and the EM pauses growing and releasing.
    alive: bool
    # Requests up to and including this number have been applied; 0 if none.
    applied_request: int = 0
    # How many tasks may run at once (Slurm: the array throttle); None if unknown.
    capacity: Optional[int] = None
    # The tasks that haven't ended, except those counted in held_by_capacity.
    tasks: Tuple[TaskInfo, ...] = ()
    # Pending tasks that wait only for the capacity limit (Slurm: JobArrayTaskLimit), counted
    # rather than listed: there can be thousands, and they have no start estimate.
    held_by_capacity: int = 0
    # Nodes the scheduler has taken out of service (Slurm: drained).
    drained_nodes: Tuple[str, ...] = ()
    # How many more tasks the job may still start (Slurm: array indices left); None if unlimited.
    budget_left: Optional[int] = None
    # The latest result for each probed node count, in the order they were probed.
    probes: Tuple[ProbeResult, ...] = ()
    # Errors from applying requests or reading the scheduler, in this observation.
    errors: Tuple[str, ...] = ()

    def count(self, state: TaskState) -> int:
        """Return the number of tasks in ``state``."""
        return sum(1 for task in self.tasks if task.state == state)

    def pending_reasons(self) -> Dict[str, int]:
        """Return how many pending tasks wait for each reason."""
        return dict(
            Counter(
                task.reason or "unknown" for task in self.tasks if task.state == TaskState.PENDING
            )
        )

    def task_of(self, node: str) -> Optional[TaskInfo]:
        """Return the task running on ``node``, or None."""
        for task in self.tasks:
            if node in task.nodes:
                return task
        return None

    def probe(self, nodes: int) -> Optional[ProbeResult]:
        """Return the latest result of probing for ``nodes`` extra nodes, or None."""
        for result in reversed(self.probes):
            if result.nodes == nodes:
                return result
        return None


class ClusterManager(abc.ABC):
    """What the EM asks of the scheduler. See the module docstring for the rules."""

    @abc.abstractmethod
    def observe(self) -> Observation:
        """Return the latest observation, without waiting for the scheduler."""

    @abc.abstractmethod
    def probe(self, node_counts: Sequence[int]) -> int:
        """Ask when each number of extra nodes would likely start, without requesting them.

        The probe uses the job's own settings (on Slurm: partition, QOS, reservation, segment
        size and time limit), so the estimate matches what the job's tasks would get. The results
        appear in ``observe().probes``.

        Returns:
            The request number.
        """

    @abc.abstractmethod
    def set_desired_capacity(self, tasks: int) -> int:
        """Set how many tasks may run at once (on Slurm: the array throttle).

        Raising it lets the scheduler start pending tasks; lowering it ends nothing, it only stops
        the scheduler from starting more.

        Returns:
            The request number.
        """

    @abc.abstractmethod
    def release(self, nodes: Iterable[str]) -> int:
        """Give these nodes back to the scheduler, by ending the tasks they run in.

        A task is ended only if all its nodes are given; the EM releases whole tasks. Released tasks
        show as ENDING, then disappear from ``observe()`` once their nodes are free. A release that
        includes a node of the task hosting the control processes is refused as a whole.

        Returns:
            The request number.
        """

    def start(self) -> None:
        """Start reading the scheduler. Called once, before any other call."""

    def close(self) -> None:
        """Stop reading the scheduler. Queued requests may be dropped."""
