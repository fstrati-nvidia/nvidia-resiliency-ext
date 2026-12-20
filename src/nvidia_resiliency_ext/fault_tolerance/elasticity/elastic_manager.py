# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ElasticManager (EM): decides the size of each elastic round.

The EM runs in its own thread in the job-controller. It reads the RendezvousManager's (RM's)
messages from its inbox and answers with requests to the RM. Its decision is each round's target:

- When a round opens, the EM keeps the RM's target: the largest allowed size for the startup
  round, and the size before the restart for later rounds.
- With a ClusterManager (CM), the EM checks when the round opens and then every
  ``grow.check_interval`` whether waiting can still help: if the tasks still missing for the
  target can't start by the round's deadline (they are blocked, e.g. by a QOS limit, or estimated
  to start later), it lowers the target to the largest size the round can still reach. When that
  is the size the joined nodes already fill, the round seals at once.

After a round seals, the EM handles its surplus nodes (startup step 8): the standby nodes beyond
the hot spares. With a live CM, it keeps them if the rest of the next larger size is likely to
arrive within ``grow.acquire_window`` (from tasks that are starting, or a probe), and releases them
otherwise, or once that window ends: it lowers the CM's capacity first, then ends their tasks. The
task that hosts the EM itself (the control processes) is never released. Tasks that start after
the seal (e.g. a cold spare after a failure round sealed smaller) are released too, after
``LATE_TASK_GRACE``, unless they fill missing hot spares.

Each seal starts a new generation, and with it the ``grow.cooldown`` clock (``in_cooldown``).

With a CM, the EM also starts and closes it, checks it between messages (which also restarts a CM
process that died), and logs what the scheduler reports when rounds start and seal.
"""

from __future__ import annotations

import logging
import queue
import socket
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from ...shared_utils.log_manager import LogConfig
from .cluster_manager import ClusterManager, Observation, TaskInfo, TaskState
from .config import ElasticityConfig
from .messages import CapacityChanged, RoundMessage, RoundSealed, RoundStarted
from .rendezvous_manager import RendezvousManager

log = logging.getLogger(LogConfig.name)

# Seconds a task must run outside the sealed round before the EM releases it: its launcher may not
# have joined yet, or it may be a failed task that is exiting.
LATE_TASK_GRACE = 60.0


@dataclass
class _OpenRound:
    """The round the EM decides on: from RoundStarted until RoundSealed."""

    round: int
    # The target the EM asked for (the RM applies it at its next check).
    target: int
    # Wall-clock time after which the round may seal below its target.
    deadline: float
    # Wall-clock time of the next check whether waiting can still help.
    next_check: float


@dataclass
class _Surplus:
    """A sealed round's surplus, from RoundSealed until it is released or a new round opens."""

    sealed: RoundSealed
    # The probe for the nodes still missing, once asked: its request number and node count.
    probe_request: Optional[int] = None
    probe_nodes: int = 0
    # While the surplus is kept: wall-clock time after which it is released.
    keep_until: Optional[float] = None


def same_host(scheduler_node: str, address: str) -> bool:
    """Whether a rendezvous address (a host name, or ``--local-addr``) is a scheduler's node.

    Compares the full names, then the short host names (the scheduler may list short names, and
    the rendezvous fully qualified ones).
    """
    return address == scheduler_node or address.split(".", 1)[0] == scheduler_node.split(".", 1)[0]


def running_tasks_of(
    observation: Observation, addresses: Iterable[str]
) -> Tuple[Dict[str, TaskInfo], List[str]]:
    """Return the running tasks of these rendezvous addresses by id, and the addresses of no
    running task."""
    tasks: Dict[str, TaskInfo] = {}
    unknown: List[str] = []
    running = [t for t in observation.tasks if t.state == TaskState.RUNNING]
    for address in addresses:
        task = next((t for t in running if any(same_host(n, address) for n in t.nodes)), None)
        if task is None:
            unknown.append(address)
        else:
            tasks[task.task_id] = task
    return tasks, unknown


def reachable_replicas(
    config: ElasticityConfig,
    observation: Observation,
    joined: int,
    target: int,
    deadline: float,
    task_nodes: int,
) -> int:
    """Return the largest allowed size, up to ``target``, that a round can still reach by its
    deadline, or 0 if none.

    Counts the nodes that joined, the nodes of running tasks that haven't joined yet, and the
    nodes of pending tasks that may start by the deadline: not blocked, and not estimated to start
    after it (a task without an estimate may). Tasks the throttle holds and tasks that are ending
    don't count.

    Args:
        joined: nodes in the round (CapacityChanged.joined).
        task_nodes: nodes per task.
    """
    running_nodes = sum(len(t.nodes) for t in observation.tasks if t.state == TaskState.RUNNING)
    coming = max(0, running_nodes - joined)
    for task in observation.tasks:
        if task.state != TaskState.PENDING or task.blocked:
            continue
        if task.start_estimate is None or task.start_estimate <= deadline:
            coming += task_nodes
    reachable = min(target, (joined + coming) // config.replica_nodes)
    return config.replicas.largest_at_most(reachable) or 0


class ElasticManager:
    """Reads the RM's messages in its own thread and sends the RM and the CM its requests.

    Args:
        config: the user's elasticity config.
        rm: the rendezvous manager.
        cluster_manager: the scheduler, or None to run without one (fixed capacity).
        clock: wall-clock time, as ``time.time``.
        control_host: the host of the control processes (this process), whose task is never
            released; this host by default.
    """

    def __init__(
        self,
        config: ElasticityConfig,
        rm: RendezvousManager,
        cluster_manager: Optional[ClusterManager] = None,
        clock: Callable[[], float] = time.time,
        control_host: Optional[str] = None,
    ) -> None:
        self._config = config
        self._rm = rm
        self._cm = cluster_manager
        self._clock = clock
        self._control_host = control_host or socket.gethostname()
        self._inbox: "queue.SimpleQueue[RoundMessage]" = queue.SimpleQueue()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._open_round: Optional[_OpenRound] = None
        self._surplus: Optional[_Surplus] = None
        # Running tasks outside the last sealed round, and since when (wall-clock time).
        self._late_since: Dict[str, float] = {}
        # Tasks the EM asked the CM to release that still run.
        self._releasing: Set[str] = set()
        # The latest messages and observation, for later decisions (and tests).
        self.last_capacity: Optional[CapacityChanged] = None
        self.last_sealed: Optional[RoundSealed] = None
        self.last_observation: Optional[Observation] = None
        # Wall-clock time the current generation started training (its round sealed); None while
        # a round is open. The grow.cooldown clock.
        self.generation_started_at: Optional[float] = None

    def post(self, message: RoundMessage) -> None:
        """Called by the RM; never blocks."""
        self._inbox.put(message)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("ElasticManager already started")
        if self._cm is not None:
            # A CM that fails to start shows as not alive; the EM runs without it meanwhile.
            try:
                self._cm.start()
            except Exception:
                log.exception("Failed to start the cluster manager")
        self._rm.set_listener(self.post)
        self._thread = threading.Thread(target=self._run, name="nvrx-elastic-manager", daemon=True)
        self._thread.start()

    def stop(self, timeout: Optional[float] = 5.0) -> None:
        self._rm.set_listener(None)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                log.warning("Elastic manager thread did not stop within %s s", timeout)
        if self._cm is not None:
            try:
                self._cm.close()
            except Exception:
                log.exception("Failed to close the cluster manager")

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                message = self._inbox.get(timeout=0.5)
            except queue.Empty:
                message = None
            try:
                self._check_cluster()
            except Exception:  # The rounds don't depend on the CM.
                log.exception("Elastic manager failed to read the cluster manager")
            if message is not None:
                try:
                    self._handle(message)
                except Exception:  # Keep serving later rounds.
                    log.exception("Elastic manager failed to handle %s", message)
            try:
                self._check_round()
            except Exception:  # The round seals on its own at the deadline.
                log.exception("Elastic manager failed to check the open round")
            try:
                self._check_surplus()
            except Exception:  # Surplus nodes only idle; training goes on.
                log.exception("Elastic manager failed to handle the surplus nodes")
                self._surplus = None
            try:
                self._check_late_tasks()
            except Exception:  # Late tasks only idle; training goes on.
                log.exception("Elastic manager failed to handle tasks started after the seal")

    def _check_cluster(self) -> None:
        """Read the CM's latest observation; log when it starts or stops being alive."""
        if self._cm is None:
            return
        observation = self._cm.observe()
        previous = self.last_observation
        if previous is None or previous.alive != observation.alive:
            if observation.alive:
                log.info("Cluster manager alive: %s", _describe(observation))
            elif previous is not None:
                log.warning("Cluster manager not alive; growing and releasing pause")
        self.last_observation = observation

    def _handle(self, message: RoundMessage) -> None:
        if isinstance(message, RoundStarted):
            if self._surplus is not None:
                # The new round places these nodes again; its seal reports its own surplus.
                log.info("Round %s started; the earlier round's surplus stays", message.round)
                self._surplus = None
            self._on_round_started(message)
            self._log_cluster(f"round {message.round} started")
        elif isinstance(message, CapacityChanged):
            self.last_capacity = message
        elif isinstance(message, RoundSealed):
            self._open_round = None
            self.last_sealed = message
            self._on_round_sealed(message)
            self._log_cluster(f"round {message.round} sealed")
            log.info(
                "Round %s sealed at %s/%s replicas (%s): %d active, %d spare, %d surplus nodes",
                message.round,
                message.replicas,
                message.target,
                message.reason,
                len(message.active),
                len(message.spares),
                len(message.surplus),
            )
            if message.surplus and self._cm is not None:
                self._surplus = _Surplus(message)

    def _on_round_started(self, message: RoundStarted) -> None:
        # Keep the RM's target: the largest size at startup, the size before the restart later.
        # The first check comes right away.
        self.generation_started_at = None
        self._open_round = _OpenRound(
            message.round, message.target, message.deadline, self._clock()
        )

    def _on_round_sealed(self, message: RoundSealed) -> None:
        # A new generation starts training; growing waits for grow.cooldown from now.
        self.generation_started_at = self._clock()
        log.info(
            "Generation of round %s started at %s replicas; growing may start after the "
            "%.0f s cooldown",
            message.round,
            message.replicas,
            self._config.grow.cooldown,
        )

    def in_cooldown(self) -> bool:
        """Whether growing must wait: no generation is training, or it started less than
        grow.cooldown ago."""
        started = self.generation_started_at
        return started is None or self._clock() - started < self._config.grow.cooldown

    def _check_round(self) -> None:
        """Lower the open round's target if waiting for it can't help (startup step 5).

        Runs when the round opens and then every grow.check_interval. Does nothing without a live
        CM, before the joined nodes fill the smallest size (the round then waits up to the join
        timeout), or once they fill the target (the RM seals at it).
        """
        open_round = self._open_round
        now = self._clock()
        # After the deadline the RM seals at the largest size the joined nodes fill anyway.
        if open_round is None or now < open_round.next_check or now >= open_round.deadline:
            return
        open_round.next_check = now + self._config.grow.check_interval
        observation = self.last_observation
        capacity = self.last_capacity
        if observation is None or not observation.alive:
            return
        if capacity is None or capacity.round != open_round.round or capacity.feasible == 0:
            return
        if capacity.feasible >= open_round.target:
            return
        reachable = reachable_replicas(
            self._config,
            observation,
            capacity.joined,
            open_round.target,
            open_round.deadline,
            self._rm.replacement_group_size or 1,
        )
        target = max(capacity.feasible, reachable)
        if target >= open_round.target:
            return
        log.info(
            "Round %s: the tasks missing for %s replicas can't start by the deadline; %s nodes "
            "joined, %s replicas reachable. Lowering the target to %s. Cluster: %s",
            open_round.round,
            open_round.target,
            capacity.joined,
            reachable,
            target,
            _describe(observation),
        )
        open_round.target = target
        self._set_target(open_round.round, target)

    def _check_surplus(self) -> None:
        """Keep or release the last sealed round's surplus nodes (startup step 8).

        Waits while the CM isn't alive. Keeps the surplus for up to grow.acquire_window if the
        rest of the next larger size is likely to arrive by then, and releases it otherwise.
        """
        surplus = self._surplus
        observation = self.last_observation
        if surplus is None or observation is None or not observation.alive:
            return
        now = self._clock()
        if surplus.keep_until is not None:
            if now >= surplus.keep_until:
                self._release_surplus(
                    observation, "the next size didn't fill within grow.acquire_window"
                )
            return
        decision = self._surplus_decision(surplus, observation, now)
        if decision is None:
            return  # waiting for the probe
        keep, why = decision
        if keep:
            surplus.keep_until = now + self._config.grow.acquire_window
            log.info(
                "Round %s: keeping %d surplus nodes for up to %.0f s: %s",
                surplus.sealed.round,
                len(surplus.sealed.surplus),
                self._config.grow.acquire_window,
                why,
            )
        else:
            self._release_surplus(observation, why)

    def _surplus_decision(
        self, surplus: _Surplus, observation: Observation, now: float
    ) -> Optional[Tuple[bool, str]]:
        """Return (keep, why), or None while waiting for the probe's result."""
        sealed = surplus.sealed
        next_size = self._config.replicas.smallest_above(sealed.replicas)
        if next_size is None:
            return False, f"{sealed.replicas} replicas is the largest allowed size"
        # Hot spares stay spares; the next size needs the active and the surplus nodes.
        missing = next_size * self._config.replica_nodes - len(sealed.active) - len(sealed.surplus)
        if missing <= 0:
            return True, f"they fill {next_size} replicas with the active nodes"
        window_end = now + self._config.grow.acquire_window
        task_nodes = self._rm.replacement_group_size or 1
        in_round = len(sealed.active) + len(sealed.spares) + len(sealed.surplus)
        running = sum(len(t.nodes) for t in observation.tasks if t.state == TaskState.RUNNING)
        starting_pending = sum(
            1
            for t in observation.tasks
            if t.state == TaskState.PENDING
            and not t.blocked
            and t.start_estimate is not None
            and t.start_estimate <= window_end
        )
        arriving = max(0, running - in_round) + task_nodes * starting_pending
        if arriving >= missing:
            return True, (
                f"{next_size} replicas need {missing} more nodes, and {arriving} are starting"
            )
        # The rest can only come from tasks that the capacity lets start: the EM doesn't raise it
        # here (that's a grow). A probe says when the cluster has nodes, not whether the job may
        # use them. The pending tasks counted above take free slots too.
        missing_tasks = -(-(missing - arriving) // task_nodes)
        if observation.capacity is not None:
            free = observation.capacity - observation.count(TaskState.RUNNING) - starting_pending
            if free < missing_tasks:
                return False, (
                    f"{next_size} replicas need {missing_tasks} more tasks, and the capacity "
                    f"({observation.capacity} tasks) lets {max(free, 0)} more start"
                )
        if surplus.probe_request is None:
            surplus.probe_nodes = missing - arriving
            surplus.probe_request = self._cm.probe([surplus.probe_nodes])
            return None
        if observation.applied_request < surplus.probe_request:
            return None
        result = observation.probe(surplus.probe_nodes)
        estimate = None if result is None or result.error else result.start_estimate
        needed = f"{next_size} replicas need {missing} more nodes, {arriving} are starting"
        if estimate is not None and estimate <= window_end:
            return True, f"{needed}, and the rest are estimated in {estimate - now:.0f} s"
        if result is not None and result.error:
            return False, f"{needed}; probing for the rest failed: {result.error}"
        if estimate is None:
            return False, f"{needed}, and the scheduler has no estimate for the rest"
        return False, f"{needed}, and the rest are estimated in {estimate - now:.0f} s"

    def _release_surplus(self, observation: Observation, why: str) -> None:
        """Release the surplus's whole tasks: lower the CM's capacity first, then end them."""
        sealed = self._surplus.sealed
        self._surplus = None
        tasks, unknown = running_tasks_of(observation, sealed.surplus)
        keep, _ = running_tasks_of(observation, sealed.active + sealed.spares)
        release = {
            task_id: task
            for task_id, task in tasks.items()
            if task_id not in keep and not any(same_host(n, self._control_host) for n in task.nodes)
        }
        if unknown:
            log.warning(
                "Round %s: no running task found for surplus nodes %s; they aren't released",
                sealed.round,
                unknown,
            )
        if not release:
            log.info("Round %s: no surplus task to release (%s)", sealed.round, why)
            return
        self._release_tasks(observation, release, f"Round {sealed.round}: surplus", why)

    def _check_late_tasks(self) -> None:
        """Release tasks that started after the last seal, unless they fill missing hot spares.

        Such tasks run outside the sealed round: e.g. a cold spare that Slurm started after a
        failure round sealed smaller, or a task that started before step 8 lowered the capacity.
        Their launchers join the rendezvous as standby, which no RoundSealed reports. A task counts
        as late once it has run outside the round for LATE_TASK_GRACE (its launcher may not have
        joined yet, or it may be a failed task that is exiting). While the surplus is being
        decided on or kept, late tasks wait: they may complete the next size.
        """
        sealed = self.last_sealed
        observation = self.last_observation
        if (
            self._cm is None
            or sealed is None
            or self.generation_started_at is None
            or observation is None
            or not observation.alive
        ):
            self._late_since = {}
            return
        now = self._clock()
        running = {t.task_id for t in observation.tasks if t.state == TaskState.RUNNING}
        self._releasing &= running  # released tasks that ended are done
        in_round, _ = running_tasks_of(observation, sealed.active + sealed.spares + sealed.surplus)
        late = [
            t
            for t in observation.tasks
            if t.state == TaskState.RUNNING
            and t.task_id not in in_round
            and t.task_id not in self._releasing
            and not any(same_host(n, self._control_host) for n in t.nodes)
        ]
        self._late_since = {t.task_id: self._late_since.get(t.task_id, now) for t in late}
        if self._surplus is not None:
            return
        due = sorted(
            (t for t in late if now - self._late_since[t.task_id] >= LATE_TASK_GRACE),
            key=lambda t: (len(t.task_id), t.task_id),
        )
        if not due:
            return
        spare_tasks, _ = running_tasks_of(observation, sealed.spares)
        missing_spares = max(0, self._config.spares.hot - len(spare_tasks))
        release = {t.task_id: t for t in due[missing_spares:]}
        if release:
            self._release_tasks(
                observation,
                release,
                f"Round {sealed.round}: tasks started after the seal",
                f"{missing_spares} hot spares missing",
            )

    def _release_tasks(
        self, observation: Observation, release: Dict[str, TaskInfo], what: str, why: str
    ) -> None:
        """End these running tasks: lower the CM's capacity first, then release their nodes."""
        # Tasks already being released have had their capacity slot taken off.
        capacity = len(
            [
                t
                for t in observation.tasks
                if t.state == TaskState.RUNNING and t.task_id not in self._releasing
            ]
        ) - len(release)
        if observation.capacity is not None:
            capacity = min(capacity, observation.capacity)
        log.info(
            "%s: releasing %d tasks %s, capacity %s -> %s: %s",
            what,
            len(release),
            sorted(release),
            observation.capacity,
            capacity,
            why,
        )
        self._releasing |= set(release)
        self._cm.set_desired_capacity(capacity)
        self._cm.release([node for task in release.values() for node in task.nodes])

    def _set_target(self, round_id: int, target: int) -> None:
        result = self._rm.set_round_target(round_id, target)
        result.add_done_callback(lambda f: self._log_target_result(round_id, target, f))

    @staticmethod
    def _log_target_result(round_id: int, target: int, result: "Future[bool]") -> None:
        if not result.result():
            log.warning("RM rejected target %s for round %s", target, round_id)

    def _log_cluster(self, when: str) -> None:
        observation = self.last_observation
        if observation is not None and observation.alive:
            log.info("Cluster at %s: %s", when, _describe(observation))


def _describe(observation: Observation) -> str:
    return (
        f"capacity={observation.capacity} running={observation.count(TaskState.RUNNING)} "
        f"pending={observation.pending_reasons()} ending={observation.count(TaskState.ENDING)} "
        f"budget_left={observation.budget_left} applied_request={observation.applied_request}"
    )
