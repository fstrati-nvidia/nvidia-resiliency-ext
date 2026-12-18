# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Messages from the RendezvousManager (RM) to the ElasticManager (EM).

The RM posts them to the EM's inbox and never waits for the EM. The EM's requests to the RM are
method calls on the RM (see ``rendezvous_manager``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union


@dataclass(frozen=True)
class RoundStarted:
    """A round opened with its initial target. The deadline is fixed from this moment."""

    round: int
    # Initial target, in replicas.
    target: int
    wait_seconds: float
    # Wall-clock time (time.time()) after which the round may seal below its target.
    deadline: float


@dataclass(frozen=True)
class CapacityChanged:
    """Nodes joined or left the open round. Only the latest one matters."""

    round: int
    # Nodes present in the round (joined, and not in an unhealthy replacement group).
    joined: int
    # The largest allowed size, in replicas, that the joined nodes can fill; 0 if below min.
    feasible: int


@dataclass(frozen=True)
class RoundSealed:
    """A round ended: its size, and what each of its nodes does."""

    round: int
    target: int
    replicas: int
    # ROUND_SEAL_TARGET_MET or ROUND_SEAL_DEADLINE (rdzv_utils).
    reason: str
    # Node addresses. active train; spares are up to spares.hot whole array tasks kept as
    # standby; surplus are the other standby nodes, which the EM may release.
    active: Tuple[str, ...]
    spares: Tuple[str, ...]
    surplus: Tuple[str, ...]


RoundMessage = Union[RoundStarted, CapacityChanged, RoundSealed]
