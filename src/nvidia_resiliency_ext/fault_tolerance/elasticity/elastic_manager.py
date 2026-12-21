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
Once step 8 is done, the EM lowers the capacity to what the generation needs: its running tasks
and any missing hot spares.

Scale-up: while a generation trains, the EM probes every ``grow.check_interval`` how large the job
could grow (``capacity_estimate``). After the cooldown, when a larger size is likely within
``grow.acquire_window``, it raises the capacity so the missing tasks can start; it lowers it back
if Slurm blocks them or estimates them too late. When the window ends, or once all the target's
nodes have arrived, it requests a restart (``RendezvousManager.request_restart``) at the largest
size the arrived nodes fill, or gives up and lowers the capacity back.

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
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple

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
    # A failure round whose target the EM raised for a grow: the size before the failure, and,
    # once the joined nodes fill it, when to stop waiting for the larger size (grow.failure_wait).
    base_target: Optional[int] = None
    grow_wait_until: Optional[float] = None


@dataclass(frozen=True)
class CapacityEstimate:
    """The EM's latest view of how large the job could grow (scale-up probing)."""

    # The round whose generation was training.
    round: int
    # The largest allowed size, in replicas, whose missing nodes are likely to start within
    # grow.acquire_window; None if no larger size is.
    replicas: Optional[int]
    # Wall-clock time of the estimate.
    estimated_at: float
    # For each larger size with an estimate: when its missing nodes are expected to start
    # (estimated_at if they have all arrived). Failure rounds compare it with their deadline.
    starts: Mapping[int, float] = field(default_factory=dict)


@dataclass
class _Probe:
    """A capacity probe sent to the CM, until the CM has applied it."""

    request: int
    # Nodes still missing for each larger size probed.
    missing_nodes: Dict[int, int]
    # Larger sizes whose nodes have all arrived already.
    arrived: Tuple[int, ...]


@dataclass
class _Acquisition:
    """Nodes acquired for a grow, from raising the capacity until the restart or giving up."""

    # The round whose generation is training, and the size the estimate said is likely.
    round: int
    target: int
    # Wall-clock time the acquisition ends at the latest.
    window_end: float
    # The capacity request, or None if the capacity already let the tasks start.
    request: Optional[int]
    # observed_at of the first observation that applied the request.
    applied_at: Optional[float] = None
    # Whether Slurm's own estimates for the allowed tasks were checked.
    checked: bool = False
    # A restart was requested; None until then, then the RM's answer once it gave one.
    restart: Optional["Future[bool]"] = None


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
        # Capacity probing while a generation trains: the next probe's time, and the one sent.
        self._next_probe_at: Optional[float] = None
        self._probe: Optional[_Probe] = None
        self.capacity_estimate: Optional[CapacityEstimate] = None
        # Acquiring nodes for a grow, and the estimate the last attempt used (an attempt needs
        # a newer one).
        self._acquisition: Optional[_Acquisition] = None
        self._last_attempt_estimate: Optional[float] = None
        # After a seal: the capacity still has to be lowered to what the generation needs.
        self._settle_capacity = False
        # The capacity the EM last asked the CM for.
        self._requested_capacity: Optional[int] = None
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
            try:
                self._check_capacity()
            except Exception:  # Only growing depends on it.
                log.exception("Elastic manager failed to probe the capacity")
                self._probe = None
            try:
                self._check_acquisition()
                self._check_settle_capacity()
            except Exception:  # Only growing depends on it.
                log.exception("Elastic manager failed to acquire nodes")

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
        # Probing waits for the next generation; the last estimate stays, for this round.
        self._next_probe_at = None
        self._probe = None
        acquisition, self._acquisition = self._acquisition, None
        planned = acquisition is not None and acquisition.restart is not None
        if acquisition is not None and not planned:
            log.info("Round %s started; acquiring for a grow stops", message.round)
        self._settle_capacity = False
        self._open_round = _OpenRound(
            message.round, message.target, message.deadline, self._clock()
        )
        if message.round > 0 and not planned:
            self._maybe_grow_failure_round(message)

    def _maybe_grow_failure_round(self, message: RoundStarted) -> None:
        """A failure round restarts the job anyway: if the latest capacity estimate says a larger
        size can start before the round's deadline, raise the target and the capacity for it.
        The cooldown doesn't apply."""
        estimate = self.capacity_estimate
        observation = self.last_observation
        sealed = self.last_sealed
        now = self._clock()
        if (
            self._cm is None
            or estimate is None
            or sealed is None
            or estimate.round != sealed.round
            or now - estimate.estimated_at > self._config.grow.check_interval
            or observation is None
            or not observation.alive
        ):
            return
        sizes = [
            size
            for size, start in estimate.starts.items()
            if size > message.target and start <= message.deadline
        ]
        if not sizes:
            return
        target = max(sizes)
        task_nodes = self._rm.replacement_group_size or 1
        # Every task trains or is a hot spare; a failed task's slot frees as it ends.
        tasks = -(-target * self._config.replica_nodes // task_nodes) + self._config.spares.hot
        to_start = tasks - self._running_count(observation)
        if observation.budget_left is not None and to_start > observation.budget_left:
            log.info(
                "Round %s: not growing to %s replicas: the array has %s indices left",
                message.round,
                target,
                observation.budget_left,
            )
            return
        log.info(
            "Round %s: a failure restart; %s replicas are likely before the deadline, so the "
            "round aims for them instead of %s",
            message.round,
            target,
            message.target,
        )
        self._open_round.base_target = message.target
        self._open_round.target = target
        self._set_target(message.round, target)
        if observation.capacity is None or observation.capacity < tasks:
            self._set_capacity(tasks, f"round {message.round} aims for {target} replicas")

    def _on_round_sealed(self, message: RoundSealed) -> None:
        # A new generation starts training; growing waits for grow.cooldown from now. Probing
        # starts at once, and goes on during the cooldown.
        self.generation_started_at = self._clock()
        self._next_probe_at = self.generation_started_at
        self._probe = None
        self._settle_capacity = True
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
        if open_round is not None and now < open_round.deadline:
            self._check_failure_wait(open_round, now)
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

    def _check_failure_wait(self, open_round: _OpenRound, now: float) -> None:
        """In a failure round raised for a grow: once the joined nodes fill the size before the
        failure, wait at most grow.failure_wait for the larger size, then lower the target to
        the largest size they fill, so the round seals at once."""
        base = open_round.base_target
        capacity = self.last_capacity
        if base is None or open_round.target <= base:
            return
        if capacity is None or capacity.round != open_round.round or capacity.feasible < base:
            return
        if open_round.grow_wait_until is None:
            open_round.grow_wait_until = min(
                now + self._config.grow.failure_wait, open_round.deadline
            )
            return
        # Once they fill the target, the RM seals at it.
        if now < open_round.grow_wait_until or capacity.feasible >= open_round.target:
            return
        target = capacity.feasible
        open_round.base_target = None
        log.info(
            "Round %s: the nodes for %s replicas didn't join within grow.failure_wait; "
            "restarting at %s",
            open_round.round,
            open_round.target,
            target,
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
            # While acquiring for a grow, the kept surplus is part of it.
            if now >= surplus.keep_until and self._acquisition is None:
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
        if self._surplus is not None or self._acquisition is not None:
            return  # they may complete a larger size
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

    def _check_capacity(self) -> None:
        """Probe how large the job could grow (scale-up probing).

        While a generation trains, every grow.check_interval (the first one at the seal), the EM
        probes for the nodes each larger allowed size still misses, and keeps the result in
        ``capacity_estimate``. Probing costs no array tasks, so it goes on during the cooldown;
        failure rounds use the latest estimate too.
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
            return
        now = self._clock()
        probe = self._probe
        if probe is not None:
            if observation.applied_request >= probe.request:
                self._probe = None
                self._estimate(sealed, observation, probe, now)
            return
        if self._next_probe_at is None or now < self._next_probe_at:
            return
        self._next_probe_at = now + self._config.grow.check_interval
        sizes = [n for n in self._config.replicas.allowed if n > sealed.replicas]
        if not sizes:
            return  # at the largest size
        task_nodes = self._rm.replacement_group_size or 1
        arrived = self._arrived_nodes(sealed, observation)
        missing_nodes: Dict[int, int] = {}
        ready: List[int] = []
        for size in sizes:
            missing = size * self._config.replica_nodes - len(sealed.active) - arrived
            if missing <= 0:
                ready.append(size)
                continue
            missing_tasks = -(-missing // task_nodes)
            if observation.budget_left is not None and missing_tasks > observation.budget_left:
                continue  # the array has too few indices left
            missing_nodes[size] = missing
        if missing_nodes:
            request = self._cm.probe(sorted(missing_nodes.values()))
            self._probe = _Probe(request, missing_nodes, tuple(ready))
        else:
            self._estimate(sealed, observation, _Probe(0, {}, tuple(ready)), now)

    def _arrived_nodes(self, sealed: RoundSealed, observation: Observation) -> int:
        """Nodes beyond the active ones and the hot spares that could train a larger size: the
        surplus not released, and the tasks that started after the seal."""
        trains, _ = running_tasks_of(observation, sealed.active + sealed.spares)
        return sum(
            len(t.nodes)
            for t in observation.tasks
            if t.state == TaskState.RUNNING
            and t.task_id not in trains
            and t.task_id not in self._releasing
            and not any(same_host(n, self._control_host) for n in t.nodes)
        )

    def _estimate(
        self, sealed: RoundSealed, observation: Observation, probe: _Probe, now: float
    ) -> None:
        window_end = now + self._config.grow.acquire_window
        starts = {size: now for size in probe.arrived}
        for size, nodes in probe.missing_nodes.items():
            result = observation.probe(nodes)
            if result is None or result.error or result.start_estimate is None:
                continue
            starts[size] = result.start_estimate
        likely = [size for size, start in starts.items() if start <= window_end]
        replicas = max(likely) if likely else None
        previous = self.capacity_estimate
        self.capacity_estimate = CapacityEstimate(sealed.round, replicas, now, starts)
        if previous is None or previous.replicas != replicas:
            log.info(
                "Capacity: %s (training %s replicas; probed for %s more nodes)",
                (
                    f"{replicas} replicas likely within {self._config.grow.acquire_window:.0f} s"
                    if replicas is not None
                    else "no larger size likely soon"
                ),
                sealed.replicas,
                sorted(probe.missing_nodes.values()),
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
        self._requested_capacity = capacity
        self._cm.set_desired_capacity(capacity)
        self._cm.release([node for task in release.values() for node in task.nodes])

    def _running_count(self, observation: Observation) -> int:
        """Running tasks, without those being released (their capacity slot is gone already)."""
        return sum(
            1
            for t in observation.tasks
            if t.state == TaskState.RUNNING and t.task_id not in self._releasing
        )

    def _set_capacity(self, capacity: int, why: str) -> Optional[int]:
        """Ask the CM for this capacity, unless it was the last one asked for; returns the
        request number, or None if nothing was asked."""
        if capacity == self._requested_capacity:
            return None
        log.info("Capacity -> %s tasks: %s", capacity, why)
        self._requested_capacity = capacity
        return self._cm.set_desired_capacity(capacity)

    def _check_settle_capacity(self) -> None:
        """After a seal, lower the capacity to what the generation needs (its running tasks and
        any missing hot spares), so no more tasks start, e.g. after a raise for a failure round.
        Waits for step 8's decision on the surplus, which keeps or releases."""
        sealed = self.last_sealed
        observation = self.last_observation
        if not self._settle_capacity or self._surplus is not None or self._acquisition is not None:
            return
        if sealed is None or observation is None or not observation.alive:
            return
        self._settle_capacity = False
        spare_tasks, _ = running_tasks_of(observation, sealed.spares)
        needed = self._running_count(observation) + max(
            0, self._config.spares.hot - len(spare_tasks)
        )
        if observation.capacity is not None and observation.capacity > needed:
            self._set_capacity(
                needed, f"round {sealed.round} sealed; no more tasks are needed for now"
            )

    def _check_acquisition(self) -> None:
        """Acquire nodes for a grow, and restart at the largest size that arrived (scale-up).

        After the cooldown, when the latest capacity estimate says a larger size is likely
        within grow.acquire_window, the EM raises the capacity so that the tasks it misses can
        start. Once the raise is applied, it checks Slurm's own estimates for those tasks: if
        they can't make even one more replica by the window's end, it lowers the capacity back.
        When the window ends, or earlier once the target's nodes have all arrived, it requests a
        restart at the largest size the arrived nodes fill, or, if that's no larger, lowers the
        capacity back; the tasks that did start are then released as late tasks.
        """
        sealed = self.last_sealed
        observation = self.last_observation
        if (
            self._cm is None
            or sealed is None
            or self.generation_started_at is None
            or self._open_round is not None
            or observation is None
            or not observation.alive
        ):
            return
        now = self._clock()
        acquisition = self._acquisition
        if acquisition is None:
            self._maybe_acquire(sealed, observation, now)
            return
        if acquisition.restart is not None:
            if acquisition.restart.done() and not acquisition.restart.result():
                self._stop_acquiring(observation, "the RM rejected the restart")
            return  # the round opens, which ends the acquisition
        if not acquisition.checked:
            if acquisition.applied_at is None:
                if (
                    acquisition.request is None
                    or observation.applied_request >= acquisition.request
                ):
                    acquisition.applied_at = observation.observed_at
                return
            if observation.observed_at <= acquisition.applied_at:
                return  # one more helper report, so Slurm has looked at the allowed tasks
            acquisition.checked = True
            reachable = self._acquirable_replicas(sealed, observation, acquisition.window_end)
            if reachable <= sealed.replicas:
                self._stop_acquiring(
                    observation,
                    f"the tasks for {acquisition.target} replicas can't start within the window "
                    f"(blocked, or estimated too late)",
                )
                return
        arrived = self._arrived_nodes(sealed, observation)
        size = self._config.replicas.largest_at_most(
            (len(sealed.active) + arrived) // self._config.replica_nodes
        )
        if now < acquisition.window_end and (size or 0) < acquisition.target:
            return
        if size is not None and size > sealed.replicas:
            log.info(
                "Round %s: %s nodes arrived for a grow; restarting at %s replicas (from %s)",
                sealed.round,
                arrived,
                size,
                sealed.replicas,
            )
            self._set_capacity(
                self._running_count(observation), "growing; no more tasks are needed"
            )
            acquisition.restart = self._rm.request_restart("grow", size)
            return
        self._stop_acquiring(
            observation,
            f"only {arrived} nodes arrived within grow.acquire_window, not enough for "
            f"{sealed.replicas + 1} replicas",
        )

    def _maybe_acquire(self, sealed: RoundSealed, observation: Observation, now: float) -> None:
        if self._surplus is not None and self._surplus.keep_until is None:
            return  # step 8 hasn't decided yet
        if self.in_cooldown():
            return
        estimate = self.capacity_estimate
        if (
            estimate is None
            or estimate.round != sealed.round
            or estimate.replicas is None
            or estimate.replicas <= sealed.replicas
            or now - estimate.estimated_at > self._config.grow.check_interval
        ):
            return
        if (
            self._last_attempt_estimate is not None
            and estimate.estimated_at <= self._last_attempt_estimate
        ):
            return  # the last attempt used this estimate already
        self._last_attempt_estimate = estimate.estimated_at
        task_nodes = self._rm.replacement_group_size or 1
        missing = (
            estimate.replicas * self._config.replica_nodes
            - len(sealed.active)
            - self._arrived_nodes(sealed, observation)
        )
        missing_tasks = -(-max(0, missing) // task_nodes)
        if observation.budget_left is not None and missing_tasks > observation.budget_left:
            log.info(
                "Round %s: not growing to %s replicas: it needs %s more tasks, and the array "
                "has %s indices left",
                sealed.round,
                estimate.replicas,
                missing_tasks,
                observation.budget_left,
            )
            return
        capacity = self._running_count(observation) + missing_tasks
        request = None
        if observation.capacity is None or observation.capacity < capacity:
            request = self._set_capacity(
                capacity,
                f"acquiring {missing_tasks} tasks to grow to {estimate.replicas} replicas",
            )
        self._acquisition = _Acquisition(
            round=sealed.round,
            target=estimate.replicas,
            window_end=now + self._config.grow.acquire_window,
            request=request,
        )
        log.info(
            "Round %s: acquiring for %s replicas (training %s) until %.0f s from now",
            sealed.round,
            estimate.replicas,
            sealed.replicas,
            self._config.grow.acquire_window,
        )

    def _acquirable_replicas(
        self, sealed: RoundSealed, observation: Observation, window_end: float
    ) -> int:
        """The largest size the active nodes, the arrived ones and the pending tasks that may
        start by window_end fill (not blocked; no estimate, or one before window_end)."""
        task_nodes = self._rm.replacement_group_size or 1
        coming = task_nodes * sum(
            1
            for t in observation.tasks
            if t.state == TaskState.PENDING
            and not t.blocked
            and (t.start_estimate is None or t.start_estimate <= window_end)
        )
        nodes = len(sealed.active) + self._arrived_nodes(sealed, observation) + coming
        return self._config.replicas.largest_at_most(nodes // self._config.replica_nodes) or 0

    def _stop_acquiring(self, observation: Observation, why: str) -> None:
        """Give up a grow: lower the capacity to the running tasks. The tasks that started for
        it are released later as tasks that started after the seal."""
        self._acquisition = None
        self._set_capacity(self._running_count(observation), f"not growing: {why}")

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
