# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Slurm ClusterManager (CM): the CM interface on top of the Slurm helper.

The CM runs inside the container, which has no Slurm client; the Slurm helper (``slurm_helper``)
runs the Slurm commands on the host. They share a directory with two files, whose format is
defined in ``slurm_helper``:

- ``desired.json``, written here: each request writes a new version, with a higher ``seq``. The
  request's number is that ``seq``, so ``observe().applied_request`` is the helper's
  ``applied_seq``. A version holds the whole wanted state (throttle, tasks to end, probes not run
  yet), so the helper may skip versions and still apply everything.
- ``observed.json``, read here: what Slurm reports, rewritten by the helper every poll. The helper
  counts as alive while it rewrote the file within ``dead_after_polls`` polls.

Requests map to Slurm as follows: ``set_desired_capacity`` is the array throttle;
``release(nodes)`` ends the array tasks those nodes run in (``scancel``), whole tasks only;
``probe(node_counts)`` is ``sbatch --test-only``.

A restarted CM continues from the files: higher ``seq`` and probe ids, and the throttle, tasks to
end and probes the previous CM asked for.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set

from ...shared_utils.log_manager import LogConfig
from . import slurm_helper
from .cluster_manager import ClusterManager, Observation, ProbeResult, TaskInfo, TaskState

log = logging.getLogger(LogConfig.name)

# The job script sets it to the helper's directory; see backends.cluster_manager_from_env.
HELPER_DIR_ENV = "NVRX_SLURM_HELPER_DIR"

# Slurm states of a task that is starting or running.
_RUNNING_STATES = {"RUNNING", "CONFIGURING"}

# Pending reasons that don't clear by themselves (TaskInfo.blocked): QOS and association limits,
# holds, and unavailable nodes or partitions. Any reason with "Limit" in it counts too, except
# the array throttle's, which the EM controls.
_BLOCKED_REASON_PREFIXES = (
    "QOS",
    "Assoc",
    "JobHeld",
    "ReqNodeNotAvail",
    "Partition",
    "Invalid",
    "NodeDown",
    "BadConstraints",
)


def is_blocked(reason: Optional[str]) -> bool:
    """Whether a Slurm pending reason means the task won't start until something else changes."""
    if not reason or reason == slurm_helper.THROTTLE_REASON:
        return False
    return "Limit" in reason or reason.startswith(_BLOCKED_REASON_PREFIXES)


class SlurmClusterManager(ClusterManager):
    """The CM for a Slurm job array, through the Slurm helper's files.

    Args:
        directory: the directory shared with the Slurm helper.
        control_task: the array task that hosts the control processes; never released.
        helper_interval: seconds between the helper's polls.
        dead_after_polls: the helper counts as dead after this many polls without a new
            ``observed.json``.
        clock: wall-clock time, as ``time.time``.
    """

    def __init__(
        self,
        directory: str,
        control_task: str = "0",
        helper_interval: float = slurm_helper.DEFAULT_INTERVAL,
        dead_after_polls: float = 3.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._directory = directory
        self._control_task = str(control_task)
        self._dead_after = helper_interval * (dead_after_polls + 0.5)
        self._clock = clock
        self._desired: Dict[str, Any] = {"seq": 0, "throttle": None, "end_tasks": [], "probes": []}
        self._next_probe_id = 1
        # The latest observed.json, and the helper poll whose errors were already reported.
        self._observed: Optional[Dict[str, Any]] = None
        self._reported_poll: Optional[int] = None
        # Errors of this CM, for the next observation.
        self._errors: List[str] = []

    @property
    def desired_path(self) -> str:
        return os.path.join(self._directory, slurm_helper.DESIRED_FILE)

    @property
    def observed_path(self) -> str:
        return os.path.join(self._directory, slurm_helper.OBSERVED_FILE)

    def start(self) -> None:
        os.makedirs(self._directory, exist_ok=True)
        desired = self._read(self.desired_path) or {}
        observed = self._read(self.observed_path) or {}
        self._observed = observed or None
        self._desired = {
            # Never reuse a seq the helper has seen: it only applies higher ones.
            "seq": max(_as_int(desired.get("seq")), _as_int(observed.get("applied_seq"))),
            "throttle": desired.get("throttle"),
            "end_tasks": [str(task) for task in desired.get("end_tasks") or []],
            "probes": list(desired.get("probes") or []),
        }
        probe_ids = [_as_int(p.get("id")) for p in self._desired["probes"]]
        probe_ids.append(_as_int(observed.get("last_probe_id")))
        self._next_probe_id = max(probe_ids) + 1
        log.info("Slurm cluster manager on %s: continuing from seq %s", self._directory, self.seq)

    @property
    def seq(self) -> int:
        """The latest desired version."""
        return self._desired["seq"]

    # --- The interface ----------------------------------------------------------------------------

    def observe(self) -> Observation:
        data = self._read(self.observed_path)
        errors, self._errors = self._errors, []
        if data is None:
            data = self._observed
            if data is None:
                return Observation(observed_at=0.0, alive=False, errors=tuple(errors))
        self._observed = data
        poll = _as_int(data.get("poll"))
        if poll != self._reported_poll:
            # The helper's errors once per poll, not on every read of the same file.
            errors = list(data.get("errors") or []) + errors
            self._reported_poll = poll
        ending = set(self._desired["end_tasks"])
        tasks = tuple(self._task_info(task, ending) for task in data.get("tasks") or [])
        held = _as_int(data.get("throttled"))
        throttle = data.get("throttle")
        return Observation(
            observed_at=float(data.get("observed_at") or 0.0),
            alive=self._clock() - float(data.get("written_at") or 0.0) <= self._dead_after,
            applied_request=_as_int(data.get("applied_seq")),
            capacity=None if throttle is None else _as_int(throttle),
            tasks=tasks,
            held_by_capacity=held,
            drained_nodes=tuple(data.get("drained_nodes") or ()),
            # Every pending array index can still start.
            budget_left=sum(1 for task in tasks if task.state == TaskState.PENDING) + held,
            probes=tuple(
                ProbeResult(
                    nodes=_as_int(p.get("nodes")),
                    start_estimate=p.get("start"),
                    probed_at=float(p.get("probed_at") or 0.0),
                    error=p.get("error"),
                )
                for p in data.get("probes") or []
            ),
            errors=tuple(errors),
        )

    def probe(self, node_counts: Sequence[int]) -> int:
        for nodes in node_counts:
            self._desired["probes"].append({"id": self._next_probe_id, "nodes": int(nodes)})
            self._next_probe_id += 1
        return self._write()

    def set_desired_capacity(self, tasks: int) -> int:
        if tasks < 1:
            self._errors.append(
                f"set_desired_capacity: {tasks} tasks; at least 1 (the control task)"
            )
            return self.seq
        self._desired["throttle"] = int(tasks)
        return self._write()

    def release(self, nodes: Iterable[str]) -> int:
        nodes = set(nodes)
        if self._observed is None:
            self._errors.append("release: no observation of the tasks yet; nothing released")
            return self.seq
        tasks = [
            (str(task["id"]), set(task.get("nodes") or ()))
            for task in self._observed.get("tasks") or []
        ]
        for task_id, task_nodes in tasks:
            if task_id == self._control_task and task_nodes & nodes:
                self._errors.append(f"release refused: task {task_id} hosts the control processes")
                return self.seq
        to_end: List[str] = []
        covered: Set[str] = set()
        for task_id, task_nodes in tasks:
            if task_nodes and task_nodes <= nodes:
                to_end.append(task_id)
                covered |= task_nodes
        if nodes - covered:
            self._errors.append(
                f"release: not released, unknown or not whole tasks: {sorted(nodes - covered)}"
            )
        if not to_end:
            return self.seq
        self._desired["end_tasks"] += [t for t in to_end if t not in self._desired["end_tasks"]]
        log.info("Releasing array tasks %s", to_end)
        return self._write()

    # --- Internals --------------------------------------------------------------------------------

    def _task_info(self, task: Dict[str, Any], ending: Set[str]) -> TaskInfo:
        task_id = str(task.get("id"))
        slurm_state = task.get("state")
        if slurm_state == "PENDING":
            state = TaskState.PENDING
        elif slurm_state in _RUNNING_STATES and task_id not in ending:
            state = TaskState.RUNNING
        else:
            # Released and not gone yet, or finishing (COMPLETING, ...).
            state = TaskState.ENDING
        reason = task.get("reason") if state == TaskState.PENDING else None
        return TaskInfo(
            task_id=task_id,
            state=state,
            nodes=tuple(task.get("nodes") or ()),
            reason=reason,
            start_estimate=task.get("start"),
            blocked=is_blocked(reason),
        )

    def _write(self) -> int:
        """Write the next desired version, without what the helper has finished."""
        observed = self._observed or {}
        alive = {str(task.get("id")) for task in observed.get("tasks") or []}
        if observed:
            # Ended tasks are gone from the observation; done probes are up to last_probe_id.
            self._desired["end_tasks"] = [t for t in self._desired["end_tasks"] if t in alive]
            done = _as_int(observed.get("last_probe_id"))
            self._desired["probes"] = [
                p for p in self._desired["probes"] if _as_int(p.get("id")) > done
            ]
        self._desired["seq"] += 1
        try:
            slurm_helper.write_json_atomic(self.desired_path, self._desired)
        except OSError as e:
            # The next version holds the same state, so nothing is lost but time.
            self._errors.append(f"cannot write {self.desired_path}: {e}")
        return self.seq

    def _read(self, path: str) -> Optional[Dict[str, Any]]:
        try:
            return slurm_helper.read_json(path)
        except (OSError, ValueError) as e:
            self._errors.append(f"cannot read {path}: {e}")
            return None


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
