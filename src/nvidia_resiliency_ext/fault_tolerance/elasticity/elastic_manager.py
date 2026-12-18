# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ElasticManager (EM): decides the size of each elastic round.

The EM runs in its own thread in the job-controller. It reads the RendezvousManager's (RM's)
messages from its inbox and answers with requests to the RM. For now its only decision is the
round target: the largest allowed size, set once when each round starts.

With a ClusterManager (CM), the EM starts and closes it, checks it between messages (which also
restarts a CM process that died), and logs what the scheduler reports when rounds start and seal.
It doesn't ask the CM for capacity yet.
"""

from __future__ import annotations

import logging
import queue
import threading
from concurrent.futures import Future
from typing import Optional

from ...shared_utils.log_manager import LogConfig
from .cluster_manager import ClusterManager, Observation, TaskState
from .config import ElasticityConfig
from .messages import CapacityChanged, RoundMessage, RoundSealed, RoundStarted
from .rendezvous_manager import RendezvousManager

log = logging.getLogger(LogConfig.name)


class ElasticManager:
    """Reads the RM's messages in its own thread and sends the RM and the CM its requests.

    Args:
        config: the user's elasticity config.
        rm: the rendezvous manager.
        cluster_manager: the scheduler, or None to run without one (fixed capacity).
    """

    def __init__(
        self,
        config: ElasticityConfig,
        rm: RendezvousManager,
        cluster_manager: Optional[ClusterManager] = None,
    ) -> None:
        self._config = config
        self._rm = rm
        self._cm = cluster_manager
        self._inbox: "queue.SimpleQueue[RoundMessage]" = queue.SimpleQueue()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # The latest messages and observation, for later decisions (and tests).
        self.last_capacity: Optional[CapacityChanged] = None
        self.last_sealed: Optional[RoundSealed] = None
        self.last_observation: Optional[Observation] = None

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
            if message is None:
                continue
            try:
                self._handle(message)
            except Exception:  # Keep serving later rounds.
                log.exception("Elastic manager failed to handle %s", message)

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
            self._on_round_started(message)
            self._log_cluster(f"round {message.round} started")
        elif isinstance(message, CapacityChanged):
            self.last_capacity = message
        elif isinstance(message, RoundSealed):
            self.last_sealed = message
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

    def _on_round_started(self, message: RoundStarted) -> None:
        # Policy for now: always aim for the largest allowed size.
        target = self._config.replicas.max
        if target == message.target:
            return
        result = self._rm.set_round_target(message.round, target)
        result.add_done_callback(lambda f: self._log_target_result(message.round, target, f))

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
