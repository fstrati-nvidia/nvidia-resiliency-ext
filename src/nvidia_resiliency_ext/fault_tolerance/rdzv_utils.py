# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for rendezvous configuration dictionaries and rendezvous TCPStore keys.

External clients, such as a coordinator that attaches to InJob trainer ranks without
joining the rendezvous, build store keys and parse store values only through the
helpers in this module, so a change here reaches them together with the barrier.
"""

from __future__ import annotations

import json
from typing import Any, List, Mapping, NamedTuple, Optional, Union


def rendezvous_store_prefix(run_id: str) -> str:
    """Return the TCPStore namespace for a rendezvous."""
    return f"ft_rendezvous_barrier:{run_id}"


def shutdown_key(run_id: str) -> str:
    """Return the key that holds the shutdown reason; an empty value means still open."""
    return f"{rendezvous_store_prefix(run_id)}:shutdown"


def round_done_key(run_id: str, round_id: int) -> str:
    """Return the key that opens (value 0) and releases (value 1) a round."""
    return f"{rendezvous_store_prefix(run_id)}:round_done_{round_id}"


def round_membership_key(run_id: str, round_id: int) -> str:
    """Return the key the store host writes after it releases a round."""
    return f"{rendezvous_store_prefix(run_id)}:round_membership_{round_id}"


class RoundMembership(NamedTuple):
    """The active nodes of one released round, as two parallel lists.

    ``active_nodes[i]`` is the address of the node that holds group rank
    ``active_ranks[i]``. The lists are in join order, not rank order. Addresses can
    repeat when several launchers share a node.

    This differs from the cycle-info files. There, ``active_nodes`` is a SLURM node list
    (for example ``node[001-004]``) of short host names, sorted, with each host once, and
    ``active_ranks`` is a rank range string in that host order. To compare the two, expand
    the node list with ``slurm_nodelist_to_hostnames`` and shorten each address with
    ``short_hostname``.
    """

    active_nodes: List[str]
    active_ranks: List[int]


def encode_round_membership(membership: RoundMembership) -> bytes:
    """Encode a round membership for ``round_membership_key``.

    Format rule: a field can be added without changing readers. Removing or
    changing a field must keep ``parse_round_membership`` able to read the value.
    """
    value = {
        "active_nodes": list(membership.active_nodes),
        "active_ranks": list(membership.active_ranks),
    }
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


def parse_round_membership(value: Union[bytes, str]) -> RoundMembership:
    """Parse a ``round_membership_key`` value written by ``encode_round_membership``."""
    data = json.loads(value)
    nodes, ranks = data["active_nodes"], data["active_ranks"]
    if len(nodes) != len(ranks):
        raise ValueError("Round membership lists must have the same length")
    return RoundMembership(active_nodes=nodes, active_ranks=ranks)


def round_seal_key(run_id: str, round_id: int) -> str:
    """Return the key that holds how an elastic round sealed.

    The store host writes it before it releases the round, so a reader that sees the
    round released finds it. Rounds without elasticity have no such key.
    """
    return f"{rendezvous_store_prefix(run_id)}:round_seal_{round_id}"


# Why an elastic round sealed.
ROUND_SEAL_TARGET_MET = "target_met"
ROUND_SEAL_DEADLINE = "deadline"


class RoundSeal(NamedTuple):
    """How one elastic round sealed: the size it aimed for and the size it got."""

    target_replicas: int
    replicas: int
    # Training nodes: replicas * replica_nodes.
    active_nodes: int
    # Nodes ranked but not training this round (hot spares and other leftovers).
    standby_nodes: int
    # ROUND_SEAL_TARGET_MET or ROUND_SEAL_DEADLINE.
    reason: str
    # The round's wait (its deadline), and when it sealed, both from the round's start.
    wait_seconds: float
    sealed_after_seconds: float


def encode_round_seal(seal: RoundSeal) -> bytes:
    """Encode a round seal for ``round_seal_key``.

    Format rule: a field can be added without changing readers. Removing or changing a
    field must keep ``parse_round_seal`` able to read the value.
    """
    return json.dumps(seal._asdict(), separators=(",", ":")).encode("utf-8")


def parse_round_seal(value: Union[bytes, str]) -> RoundSeal:
    """Parse a ``round_seal_key`` value written by ``encode_round_seal``."""
    data = json.loads(value)
    return RoundSeal(**{field: data[field] for field in RoundSeal._fields})


class ElasticRoundConfig(NamedTuple):
    """Sizes and waits of elastic rounds, which train a whole number of replicas.

    Each round aims for ``max_replicas``. It seals as soon as the joined nodes can fill
    that many replicas, or, once its wait has passed, at the largest number of replicas
    they can fill, if that is at least ``min_replicas``. Round 0 waits
    ``startup_wait_seconds``; later rounds wait ``recovery_wait_seconds``.
    """

    replica_nodes: int
    min_replicas: int
    max_replicas: int
    startup_wait_seconds: float
    recovery_wait_seconds: float

    def wait_seconds(self, round_id: int) -> float:
        """Return how long round ``round_id`` waits for its target before sealing smaller."""
        return self.startup_wait_seconds if round_id == 0 else self.recovery_wait_seconds

    def validate(
        self,
        min_nodes: int,
        max_nodes: int,
        segment: Optional[int],
        replacement_group_size: Optional[int],
        join_timeout_seconds: float,
    ) -> None:
        """Raise ValueError if these sizes don't fit the rendezvous settings."""
        if self.replica_nodes < 1:
            raise ValueError(f"replica_nodes ({self.replica_nodes}) must be at least 1.")
        if not 1 <= self.min_replicas <= self.max_replicas:
            raise ValueError(
                f"min_replicas ({self.min_replicas}) and max_replicas ({self.max_replicas}) "
                f"must satisfy 1 <= min_replicas <= max_replicas."
            )
        # A replica is made of whole segments, so every allowed size is too.
        for name, unit in (
            ("segment", segment),
            ("replacement_group_size", replacement_group_size),
        ):
            if unit is not None and self.replica_nodes % unit != 0:
                raise ValueError(
                    f"replica_nodes ({self.replica_nodes}) must be a multiple of {name} ({unit})."
                )
        if min_nodes != self.min_replicas * self.replica_nodes:
            raise ValueError(
                f"The minimum number of nodes ({min_nodes}) must equal "
                f"min_replicas * replica_nodes ({self.min_replicas * self.replica_nodes})."
            )
        if max_nodes < self.max_replicas * self.replica_nodes:
            raise ValueError(
                f"The maximum number of nodes ({max_nodes}) must be at least "
                f"max_replicas * replica_nodes ({self.max_replicas * self.replica_nodes})."
            )
        for name, wait in (
            ("wait_startup", self.startup_wait_seconds),
            ("wait_recovery", self.recovery_wait_seconds),
        ):
            if not 0 <= wait < join_timeout_seconds:
                raise ValueError(
                    f"{name} ({wait}s) must be at least 0 and less than the join timeout "
                    f"({join_timeout_seconds}s)."
                )


# Rendezvous config keys of ElasticRoundConfig. All or none must be set.
ELASTIC_ROUND_CONFIG_KEYS = (
    "replica_nodes",
    "min_replicas",
    "max_replicas",
    "wait_startup",
    "wait_recovery",
)


def elastic_round_config_from_rdzv_configs(
    configs: Mapping[str, Any],
) -> Optional[ElasticRoundConfig]:
    """Return the elastic round config set in a rendezvous config, or None if not set.

    The waits are in seconds. The values are not validated against the rendezvous
    settings here; call ``ElasticRoundConfig.validate`` for that.
    """
    present = [key for key in ELASTIC_ROUND_CONFIG_KEYS if configs.get(key) is not None]
    if not present:
        return None
    missing = [key for key in ELASTIC_ROUND_CONFIG_KEYS if key not in present]
    if missing:
        raise ValueError(
            f"Elastic rounds need all of {list(ELASTIC_ROUND_CONFIG_KEYS)} in the rendezvous "
            f"config; missing {missing}."
        )
    return ElasticRoundConfig(
        replica_nodes=rdzv_config_get_as_int(configs, "replica_nodes"),
        min_replicas=rdzv_config_get_as_int(configs, "min_replicas"),
        max_replicas=rdzv_config_get_as_int(configs, "max_replicas"),
        startup_wait_seconds=rdzv_config_get_as_float(configs, "wait_startup"),
        recovery_wait_seconds=rdzv_config_get_as_float(configs, "wait_recovery"),
    )


def rdzv_config_get_as_bool(
    configs: Mapping[str, Any], key: str, default: Optional[bool] = None
) -> Optional[bool]:
    """Return a raw rendezvous config value as a bool.

    This mirrors ``torch.distributed.elastic.rendezvous.RendezvousParameters.get_as_bool``
    for call sites that only have the parsed rendezvous config dictionary.
    """
    value = configs.get(key, default)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value == 1:
            return True
        if value == 0:
            return False
    elif isinstance(value, str):
        if value.lower() in ["1", "true", "t", "yes", "y"]:
            return True
        if value.lower() in ["0", "false", "f", "no", "n"]:
            return False
    raise ValueError(
        f"The rendezvous configuration option '{key}' does not represent a valid boolean value."
    )


def rdzv_config_get_as_int(
    configs: Mapping[str, Any], key: str, default: Optional[int] = None
) -> Optional[int]:
    """Return a raw rendezvous config value as an int."""
    value = configs.get(key, default)
    if value is None:
        return value
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"The rendezvous configuration option '{key}' does not represent a valid integer value."
        ) from exc


def rdzv_config_get_as_float(
    configs: Mapping[str, Any], key: str, default: Optional[float] = None
) -> Optional[float]:
    """Return a raw rendezvous config value as a float."""
    value = configs.get(key, default)
    if value is None:
        return value
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"The rendezvous configuration option '{key}' does not represent a valid float value."
        ) from exc
