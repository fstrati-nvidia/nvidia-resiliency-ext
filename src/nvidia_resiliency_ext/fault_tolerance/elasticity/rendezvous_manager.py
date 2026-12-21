# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The RendezvousManager (RM): the target, reports and requests of elastic rounds.

The rounds themselves are run by the job-controller's rendezvous loop
(``_RendezvousBarrierState._host_close_round``). That loop is the RM's thread: it calls the RM when
a round opens, at each check, and when the round seals. The RM tells the ElasticManager (EM) what
happens by posting messages, and never waits for it. The EM calls the RM's request methods from its
own thread; the RM applies them on the loop's thread, so a change never lands in the middle of a
seal.
"""

from __future__ import annotations

import logging
import queue
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from ...shared_utils.log_manager import LogConfig
from ..rdzv_utils import RoundSeal
from .config import ElasticityConfig
from .messages import CapacityChanged, RoundMessage, RoundSealed, RoundStarted

log = logging.getLogger(LogConfig.name)

# A standby node as the rendezvous reports it: (address, replacement group id or None).
StandbyNode = Tuple[str, Optional[str]]


@dataclass(frozen=True)
class _TargetRequest:
    round: int
    target: int
    result: "Future[bool]"


@dataclass(frozen=True)
class _RestartRequest:
    reason: str
    target: int
    result: "Future[bool]"


class RendezvousManager:
    """Holds each elastic round's target, applies the EM's requests, and reports to the EM.

    Args:
        config: the user's elasticity config.
        replacement_group_size: nodes per array task, or None outside job arrays (then each node
            counts as one task when picking the hot spares).
        listener: receives the RM's messages; it must not block (the EM's ``post``).
    """

    def __init__(
        self,
        config: ElasticityConfig,
        replacement_group_size: Optional[int] = None,
        listener: Optional[Callable[[RoundMessage], None]] = None,
    ) -> None:
        self._config = config
        self._replacement_group_size = replacement_group_size
        self._listener = listener
        # Requests from the EM, applied on the rendezvous loop's thread.
        self._requests: "queue.SimpleQueue[_TargetRequest]" = queue.SimpleQueue()
        self._restarts: "queue.SimpleQueue[_RestartRequest]" = queue.SimpleQueue()
        # The restart the rendezvous loop took, until the round it opened for it opens.
        self._restart: Optional[_RestartRequest] = None
        # The state below is only used on the rendezvous loop's thread.
        self._open_round: Optional[int] = None
        self._target: Optional[int] = None
        self._last_sealed_replicas: Optional[int] = None
        self._last_capacity: Optional[Tuple[int, int, int]] = None

    @property
    def config(self) -> ElasticityConfig:
        return self._config

    @property
    def replacement_group_size(self) -> Optional[int]:
        """Nodes per array task, or None outside job arrays."""
        return self._replacement_group_size

    def set_listener(self, listener: Optional[Callable[[RoundMessage], None]]) -> None:
        self._listener = listener

    # --- Requests from the EM (any thread) -------------------------------------------------------

    def set_round_target(self, round_id: int, target: int) -> "Future[bool]":
        """Ask to change the target of open round ``round_id``, in replicas.

        Returns a future that the RM resolves at its next check: True if applied, False if the
        round has already sealed (or isn't the open one) or the target isn't an allowed size.
        """
        result: "Future[bool]" = Future()
        self._requests.put(_TargetRequest(round_id, target, result))
        return result

    def exclude_nodes(self, nodes: Iterable[str]) -> None:
        """Keep these nodes out of every round from now on, until ``include_nodes``.

        Not implemented yet.
        """
        raise NotImplementedError("exclude_nodes is not implemented yet")

    def include_nodes(self, nodes: Iterable[str]) -> None:
        """Undo ``exclude_nodes`` for these nodes. Not implemented yet."""
        raise NotImplementedError("include_nodes is not implemented yet")

    def request_restart(self, reason: str, target: int) -> "Future[bool]":
        """Start a planned restart (e.g. a grow): open the next round, with this target.

        The rendezvous loop takes the request while training runs, between rounds, and opens the
        next round; launchers then stop their workers and rejoin, as after a failure. Returns a
        future that the RM resolves when the loop takes the request: True if the round opens with
        this target, False if the target isn't an allowed size or a round opened first (e.g.
        after a failure).
        """
        result: "Future[bool]" = Future()
        self._restarts.put(_RestartRequest(reason, target, result))
        return result

    def take_restart_request(self) -> Optional[str]:
        """Called by the rendezvous loop while it waits between rounds: if a restart was requested,
        take it, and return its reason; the loop then opens the next round, and ``round_opened``
        gives that round the requested target. Returns None if there's none.

        Of several requests, the latest valid one counts; the earlier ones are rejected."""
        taken: Optional[_RestartRequest] = None
        while True:
            try:
                request = self._restarts.get_nowait()
            except queue.Empty:
                break
            if request.target not in self._config.replicas:
                log.info(
                    "Rejected restart to %s replicas: not an allowed size %s",
                    request.target,
                    list(self._config.replicas.allowed),
                )
                request.result.set_result(False)
                continue
            if taken is not None:
                taken.result.set_result(False)
            taken = request
        if taken is None:
            return None
        # A request taken earlier whose round hasn't opened yet is replaced.
        if self._restart is not None:
            self._restart.result.set_result(False)
        self._restart = taken
        log.info(
            "Opening the next round for a requested restart (%s), target %s replicas",
            taken.reason,
            taken.target,
        )
        return taken.reason

    # --- Calls from the rendezvous loop (the RM's thread) ----------------------------------------

    def round_opened(self, round_id: int, wait_seconds: float, deadline: float) -> int:
        """A round opened. Returns its initial target, without waiting for the EM.

        ``deadline`` is the wall-clock time (``time.time()``) after which the round may seal below
        its target. The startup round aims for the largest allowed size; later rounds for the size
        the job had before the restart.
        """
        # Requests made before this round opened were for an earlier round.
        self._reject_pending("it was made before round %s opened" % round_id)
        target = self._last_sealed_replicas if round_id > 0 else None
        if target is None:
            target = self._config.replicas.max
        restart, self._restart = self._restart, None
        if restart is not None:
            # This round opened for the requested restart.
            target = restart.target
            restart.result.set_result(True)
        else:
            # A round opened for another reason (e.g. a failure) before the loop took them.
            self._reject_restarts("round %s opened first" % round_id)
        self._open_round = round_id
        self._target = target
        self._last_capacity = None
        self._post(RoundStarted(round_id, target, wait_seconds, deadline))
        return target

    def round_target(self, round_id: int) -> int:
        """Apply the EM's pending requests and return the open round's current target."""
        assert round_id == self._open_round and self._target is not None
        while True:
            try:
                request = self._requests.get_nowait()
            except queue.Empty:
                break
            if request.round != round_id:
                self._reject(request, f"round {request.round} is not the open round {round_id}")
            elif request.target not in self._config.replicas:
                self._reject(
                    request,
                    f"{request.target} replicas is not an allowed size "
                    f"{list(self._config.replicas.allowed)}",
                )
            else:
                if request.target != self._target:
                    log.info(
                        "Round %s: target %s -> %s replicas", round_id, self._target, request.target
                    )
                self._target = request.target
                request.result.set_result(True)
        return self._target

    def capacity(self, round_id: int, joined: int, feasible: int) -> None:
        """Report the nodes present in the open round, when they change."""
        capacity = (round_id, joined, feasible)
        if capacity != self._last_capacity:
            self._last_capacity = capacity
            self._post(CapacityChanged(round_id, joined, feasible))

    def round_sealed(
        self,
        round_id: int,
        seal: RoundSeal,
        active: Sequence[str],
        standby: Sequence[StandbyNode],
    ) -> None:
        """The round sealed and was released. ``standby`` is in standby-rank order."""
        self._open_round = None
        self._target = None
        self._last_sealed_replicas = seal.replicas
        self._reject_pending("round %s has sealed" % round_id)
        spares, surplus = self._split_standby(standby)
        self._post(
            RoundSealed(
                round=round_id,
                target=seal.target_replicas,
                replicas=seal.replicas,
                reason=seal.reason,
                active=tuple(active),
                spares=tuple(spares),
                surplus=tuple(surplus),
            )
        )

    # --- Helpers ---------------------------------------------------------------------------------

    def _split_standby(self, standby: Sequence[StandbyNode]) -> Tuple[List[str], List[str]]:
        """Split standby nodes into hot spares (whole tasks, up to spares.hot) and surplus."""
        task_size = self._replacement_group_size
        tasks: "OrderedDict[Tuple[str, str], List[str]]" = OrderedDict()
        for addr, group_id in standby:
            # Outside job arrays (no group id), each node counts as one task.
            key = ("group", group_id) if group_id is not None else ("node", addr)
            tasks.setdefault(key, []).append(addr)
        spares: List[str] = []
        surplus: List[str] = []
        spare_tasks = 0
        for (kind, _), nodes in tasks.items():
            complete = kind == "node" or task_size is None or len(nodes) >= task_size
            if complete and spare_tasks < self._config.spares.hot:
                spares.extend(nodes)
                spare_tasks += 1
            else:
                surplus.extend(nodes)
        return spares, surplus

    def cancel_restart(self, why: str) -> None:
        """Called by the rendezvous loop when it couldn't open a round for the restart it took."""
        restart, self._restart = self._restart, None
        if restart is not None:
            log.info(
                "Rejected restart (%s) to %s replicas: %s", restart.reason, restart.target, why
            )
            restart.result.set_result(False)

    def _reject_restarts(self, why: str) -> None:
        while True:
            try:
                request = self._restarts.get_nowait()
            except queue.Empty:
                return
            log.info(
                "Rejected restart (%s) to %s replicas: %s", request.reason, request.target, why
            )
            request.result.set_result(False)

    def _reject_pending(self, why: str) -> None:
        while True:
            try:
                request = self._requests.get_nowait()
            except queue.Empty:
                return
            self._reject(request, why)

    @staticmethod
    def _reject(request: _TargetRequest, why: str) -> None:
        log.info("Rejected target %s for round %s: %s", request.target, request.round, why)
        request.result.set_result(False)

    def _post(self, message: RoundMessage) -> None:
        log.info("RM -> EM: %s", message)
        if self._listener is None:
            return
        try:
            self._listener(message)
        except Exception:  # A broken listener must not stop the rounds.
            log.exception("Failed to post %s to the elastic manager", type(message).__name__)
