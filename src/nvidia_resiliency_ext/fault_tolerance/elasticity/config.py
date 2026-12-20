# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The user's elasticity configuration: sizes, waits, growth timing and per-size arguments.

The user writes it as an ``"elasticity"`` object in a JSON file and passes the file with
``--ft-elasticity-config``::

    {
      "elasticity": {
        "replica_nodes": 512,
        "replicas": {"range": {"min": 1, "max": 6, "step": 1}},
        "spares": {"hot": 1},
        "wait": {"startup": 900, "recovery": 300},
        "grow": {
          "check_interval": 300,
          "cooldown": 7200,
          "acquire_window": 600,
          "failure_wait": 120,
          "stability_window": 600
        },
        "overrides": {
          "1": {"train": {"--global-batch-size": 256, "--lr": 1.0e-4}},
          "6": {"train": {"--global-batch-size": 1536}}
        }
      }
    }

- ``replica_nodes``: nodes per HSDP replica.
- ``replicas``: the allowed sizes, in replicas: exactly one of ``range`` (``step`` is optional)
  or ``list`` (for example ``[1, 2, 4, 6]``).
- ``spares.hot``: hot spares, in array tasks.
- ``wait`` and ``grow``: times in seconds; ``grow.stability_window`` is optional.
- ``overrides``: per replica count, training arguments merged over the base ones. Every launcher
  applies them when it starts its workers, for the size the round sealed at
  (``ElasticWorkerArgs``).

Only ``replica_nodes`` and ``replicas`` are required. Loading checks the structure and the values
on their own; ``ElasticityConfig.validate_for_launch`` checks them against the launcher settings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

# An override value: a flag value, a list of values, True (a flag with no value) or None (remove).
OverrideValue = Union[None, bool, int, float, str, Sequence[Union[int, float, str]]]


class ElasticityConfigError(ValueError):
    """The elasticity configuration is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ElasticityConfigError(message)


def _check_keys(data: Mapping[str, Any], where: str, allowed: Sequence[str]) -> None:
    unknown = sorted(set(data) - set(allowed))
    _require(not unknown, f"{where}: unknown keys {unknown}; allowed: {list(allowed)}")


def _as_mapping(value: Any, where: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{where} must be a mapping, got {value!r}")
    return value


def _as_int(value: Any, where: str, minimum: int) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
        f"{where} must be an integer >= {minimum}, got {value!r}",
    )
    return value


def _as_seconds(value: Any, where: str, minimum: float = 0.0) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool) and value >= minimum,
        f"{where} must be a number of seconds >= {minimum:g}, got {value!r}",
    )
    return float(value)


@dataclass(frozen=True)
class ReplicaSizes:
    """The allowed training sizes, in replicas: sorted, distinct, each at least 1."""

    allowed: Tuple[int, ...]

    def __post_init__(self) -> None:
        _require(bool(self.allowed), "replicas: at least one size is required")
        _require(
            all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in self.allowed),
            f"replicas: sizes must be integers >= 1, got {list(self.allowed)}",
        )
        _require(
            list(self.allowed) == sorted(set(self.allowed)),
            f"replicas: sizes must be distinct and in increasing order, got {list(self.allowed)}",
        )

    @property
    def min(self) -> int:
        return self.allowed[0]

    @property
    def max(self) -> int:
        return self.allowed[-1]

    def __contains__(self, replicas: object) -> bool:
        return replicas in self.allowed

    def largest_at_most(self, replicas: int) -> Optional[int]:
        """Return the largest allowed size <= replicas, or None if replicas < min."""
        fitting = [n for n in self.allowed if n <= replicas]
        return fitting[-1] if fitting else None

    def smallest_above(self, replicas: int) -> Optional[int]:
        """Return the smallest allowed size > replicas, or None if replicas >= max."""
        larger = [n for n in self.allowed if n > replicas]
        return larger[0] if larger else None

    @classmethod
    def from_dict(cls, data: Any) -> ReplicaSizes:
        data = _as_mapping(data, "replicas")
        _require(
            len(data) == 1 and next(iter(data)) in ("range", "list"),
            f"replicas: set exactly one of 'range' or 'list', got {sorted(data)}",
        )
        if "list" in data:
            sizes = data["list"]
            _require(
                isinstance(sizes, (list, tuple)), f"replicas.list must be a list, got {sizes!r}"
            )
            for i, n in enumerate(sizes):
                _as_int(n, f"replicas.list[{i}]", 1)
            return cls(tuple(sorted(sizes)))
        rng = _as_mapping(data["range"], "replicas.range")
        _check_keys(rng, "replicas.range", ("min", "max", "step"))
        _require("min" in rng and "max" in rng, "replicas.range needs 'min' and 'max'")
        low = _as_int(rng["min"], "replicas.range.min", 1)
        high = _as_int(rng["max"], "replicas.range.max", low)
        step = _as_int(rng.get("step", 1), "replicas.range.step", 1)
        # max is the size the job aims for, so the steps must reach it.
        _require(
            (high - low) % step == 0,
            f"replicas.range: max ({high}) must be min ({low}) plus a whole number of steps ({step})",
        )
        return cls(tuple(range(low, high + 1, step)))


@dataclass(frozen=True)
class SparesConfig:
    """Hot spares, in array tasks: standby nodes kept in the rendezvous to replace failed ones."""

    hot: int = 0


@dataclass(frozen=True)
class WaitConfig:
    """How long a round waits for its target before sealing at the largest size it can fill."""

    startup: float = 900.0
    recovery: float = 300.0


@dataclass(frozen=True)
class GrowConfig:
    """When the job looks for more capacity, and how long acquired nodes wait for a replica."""

    check_interval: float = 300.0
    cooldown: float = 7200.0
    acquire_window: float = 600.0
    # In a failure round whose target the EM raised: how long the round waits for the larger size
    # once the joined nodes fill the size before the failure. Bounded by the round's deadline.
    failure_wait: float = 120.0
    # How long the scheduler's estimate must stay unchanged before acquiring. None: don't wait.
    stability_window: Optional[float] = None


@dataclass(frozen=True)
class SizeOverrides:
    """Argument changes for one size. Keys are flags (``--name``); see ``resolve_args``."""

    train: Mapping[str, OverrideValue] = field(default_factory=dict)


# Minimum value of grow.check_interval: a check is a scheduler query.
MIN_GROW_CHECK_INTERVAL = 60.0


@dataclass(frozen=True)
class ElasticityConfig:
    """The ``elasticity:`` section of the user's configuration."""

    replica_nodes: int
    replicas: ReplicaSizes
    spares: SparesConfig = field(default_factory=SparesConfig)
    wait: WaitConfig = field(default_factory=WaitConfig)
    grow: GrowConfig = field(default_factory=GrowConfig)
    overrides: Mapping[int, SizeOverrides] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _as_int(self.replica_nodes, "replica_nodes", 1)
        unknown = sorted(n for n in self.overrides if n not in self.replicas)
        _require(
            not unknown,
            f"overrides: sizes {unknown} are not allowed sizes {list(self.replicas.allowed)}",
        )

    # --- Loading ---------------------------------------------------------------------------------

    @classmethod
    def from_dict(cls, data: Any) -> ElasticityConfig:
        """Build the config from a parsed file, with or without the top-level ``elasticity`` key."""
        data = _as_mapping(data, "elasticity config")
        if "elasticity" in data:
            _check_keys(data, "elasticity config", ("elasticity",))
            data = _as_mapping(data["elasticity"], "elasticity")
        _check_keys(
            data, "elasticity", ("replica_nodes", "replicas", "spares", "wait", "grow", "overrides")
        )
        _require("replica_nodes" in data, "elasticity: 'replica_nodes' is required")
        _require("replicas" in data, "elasticity: 'replicas' is required")

        spares = _as_mapping(data.get("spares", {}), "spares")
        _check_keys(spares, "spares", ("hot",))
        wait = _as_mapping(data.get("wait", {}), "wait")
        _check_keys(wait, "wait", ("startup", "recovery"))
        grow = _as_mapping(data.get("grow", {}), "grow")
        _check_keys(
            grow,
            "grow",
            ("check_interval", "cooldown", "acquire_window", "failure_wait", "stability_window"),
        )

        defaults_wait, defaults_grow = WaitConfig(), GrowConfig()
        stability = grow.get("stability_window")
        return cls(
            replica_nodes=data["replica_nodes"],
            replicas=ReplicaSizes.from_dict(data["replicas"]),
            spares=SparesConfig(hot=_as_int(spares.get("hot", 0), "spares.hot", 0)),
            wait=WaitConfig(
                startup=_as_seconds(wait.get("startup", defaults_wait.startup), "wait.startup"),
                recovery=_as_seconds(wait.get("recovery", defaults_wait.recovery), "wait.recovery"),
            ),
            grow=GrowConfig(
                check_interval=_as_seconds(
                    grow.get("check_interval", defaults_grow.check_interval),
                    "grow.check_interval",
                    MIN_GROW_CHECK_INTERVAL,
                ),
                cooldown=_as_seconds(grow.get("cooldown", defaults_grow.cooldown), "grow.cooldown"),
                acquire_window=_as_seconds(
                    grow.get("acquire_window", defaults_grow.acquire_window), "grow.acquire_window"
                ),
                failure_wait=_as_seconds(
                    grow.get("failure_wait", defaults_grow.failure_wait), "grow.failure_wait"
                ),
                stability_window=(
                    None if stability is None else _as_seconds(stability, "grow.stability_window")
                ),
            ),
            overrides=_parse_overrides(data.get("overrides", {})),
        )

    @classmethod
    def load(cls, path: str) -> ElasticityConfig:
        """Load the config from a JSON file."""
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except OSError as e:
            raise ElasticityConfigError(f"Cannot read the elasticity config {path}: {e}") from e
        except json.JSONDecodeError as e:
            raise ElasticityConfigError(f"{path} is not valid JSON: {e}") from e
        try:
            return cls.from_dict(data)
        except ElasticityConfigError as e:
            raise ElasticityConfigError(f"{path}: {e}") from e

    # --- Checks against the launch ---------------------------------------------------------------

    def validate_for_launch(
        self,
        min_nodes: int,
        max_nodes: int,
        segment: Optional[int],
        task_nodes: Optional[int],
        join_timeout: float,
    ) -> None:
        """Check the config against the launcher's settings.

        Args:
            min_nodes, max_nodes: from ``--nnodes``.
            segment: ``--ft-segment``, or None.
            task_nodes: nodes per array task (the replacement group size), or None outside arrays.
            join_timeout: the rendezvous join timeout, in seconds.
        """
        for name, unit in (("--ft-segment", segment), ("nodes per array task", task_nodes)):
            _require(
                unit is None or self.replica_nodes % unit == 0,
                f"replica_nodes ({self.replica_nodes}) must be a multiple of {name} ({unit})",
            )
        smallest = self.replicas.min * self.replica_nodes
        largest = self.replicas.max * self.replica_nodes
        _require(
            min_nodes == smallest,
            f"--nnodes minimum ({min_nodes}) must equal the smallest size in nodes, "
            f"replicas min * replica_nodes ({smallest})",
        )
        _require(
            max_nodes >= largest,
            f"--nnodes maximum ({max_nodes}) must be at least the largest size in nodes, "
            f"replicas max * replica_nodes ({largest})",
        )
        for name, wait in (
            ("wait.startup", self.wait.startup),
            ("wait.recovery", self.wait.recovery),
        ):
            _require(
                wait < join_timeout,
                f"{name} ({wait:g}s) must be less than the rendezvous join timeout "
                f"({join_timeout:g}s)",
            )

    # --- Rounds ----------------------------------------------------------------------------------

    def wait_seconds(self, round_id: int) -> float:
        """How long round ``round_id`` waits for its target before sealing at a smaller size."""
        return self.wait.startup if round_id == 0 else self.wait.recovery

    # --- Per-size arguments ----------------------------------------------------------------------

    def train_args(self, base_args: Sequence[str], replicas: int) -> List[str]:
        """Return the training script arguments for a size: the base ones with its overrides."""
        _require(replicas in self.replicas, f"{replicas} replicas is not an allowed size")
        overrides = self.overrides.get(replicas)
        return resolve_args(base_args, overrides.train if overrides else {})

    def all_train_args(self, base_args: Sequence[str]) -> Dict[int, List[str]]:
        """Return the training arguments of every allowed size, so each is checked at startup."""
        return {n: self.train_args(base_args, n) for n in self.replicas.allowed}

    def replicas_for_nodes(self, nodes: int) -> int:
        """Return how many replicas a round's ``nodes`` training nodes make up.

        Raises:
            ElasticityConfigError: if that isn't an allowed size. Rounds seal only at allowed
                sizes, so the job-controller then has a different config than this one.
        """
        _require(
            nodes % self.replica_nodes == 0 and nodes // self.replica_nodes in self.replicas,
            f"{nodes} training nodes is not an allowed size: replicas "
            f"{list(self.replicas.allowed)} of {self.replica_nodes} nodes. Do all nodes read the "
            "same elasticity config?",
        )
        return nodes // self.replica_nodes


@dataclass(frozen=True)
class ElasticWorkerArgs:
    """Each round's worker arguments: the launcher's, with the overrides for the round's size.

    Every launcher loads the elasticity config at startup, and finds a round's size from its
    number of training nodes, so the overrides need no other source.
    """

    config: ElasticityConfig
    # The worker arguments from this index on are the training script's, which the overrides
    # change. The ones before it are the launcher's (e.g. ``-u train.py``), which they don't.
    train_args_start: int

    def for_round(self, args: Sequence[str], nodes: int) -> Tuple[int, List[str]]:
        """Return (replicas, worker arguments) for a round of ``nodes`` training nodes."""
        replicas = self.config.replicas_for_nodes(nodes)
        launcher_args = list(args[: self.train_args_start])
        return replicas, launcher_args + self.config.train_args(
            args[self.train_args_start :], replicas
        )


def _parse_overrides(data: Any) -> Dict[int, SizeOverrides]:
    data = _as_mapping(data, "overrides")
    result: Dict[int, SizeOverrides] = {}
    for key, value in data.items():
        # JSON keys are strings.
        size = int(key) if isinstance(key, str) and key.isdigit() else key
        where = f"overrides.{key}"
        _as_int(size, f"{where} (a replica count)", 1)
        _require(size not in result, f"{where}: size {size} appears twice")
        value = _as_mapping(value, where)
        # 'launcher:' overrides are part of the design, but which settings they may change is not
        # decided yet; reject them rather than ignore them.
        _check_keys(value, where, ("train",))
        train = _as_mapping(value.get("train", {}), f"{where}.train")
        for flag, flag_value in train.items():
            _check_override(flag, flag_value, f"{where}.train")
        result[size] = SizeOverrides(train=dict(train))
    return result


def _check_override(flag: Any, value: Any, where: str) -> None:
    _require(
        isinstance(flag, str) and flag.startswith("--") and len(flag) > 2 and "=" not in flag,
        f"{where}: keys must be flags like '--name', got {flag!r}",
    )
    _require(
        value is not False,
        f"{where}.{flag}: false is not supported; use null to remove a flag",
    )
    scalars = (int, float, str)
    _require(
        value is None
        or value is True
        or isinstance(value, scalars)
        or (isinstance(value, (list, tuple)) and all(isinstance(v, scalars) for v in value)),
        f"{where}.{flag}: expected a value, a list of values, true or null, got {value!r}",
    )


def resolve_args(base_args: Sequence[str], overrides: Mapping[str, OverrideValue]) -> List[str]:
    """Merge flag overrides into a command-line argument list.

    The base list is split into flags (``--name``, ``--name=value``) and the values that follow
    each, up to the next flag. Then, for each override:

      - ``--flag: value`` (or a list of values) replaces the flag's values, in place, or adds the
        flag at the end;
      - ``--flag: true`` does the same for a flag that takes no value;
      - ``--flag: null`` removes the flag and its values.

    A flag given more than once in the base list is replaced in its first place, and the other
    occurrences are dropped. Arguments without an override are kept as they are, including the
    ``--name=value`` form and the tokens before the first flag.
    """
    # Each entry: (flag, values, written as --flag=value); flag is None for the tokens before
    # the first flag.
    entries: List[Tuple[Optional[str], List[str], bool]] = []
    for token in base_args:
        if token.startswith("--") and len(token) > 2:
            flag, sep, value = token.partition("=")
            entries.append((flag, [value] if sep else [], bool(sep)))
        elif entries:
            entries[-1][1].append(token)
        else:
            entries.append((None, [token], False))

    for flag, value in overrides.items():
        _check_override(flag, value, "override")
        positions = [i for i, entry in enumerate(entries) if entry[0] == flag]
        if value is None:
            entries = [entry for entry in entries if entry[0] != flag]
            continue
        if value is True:
            values: List[str] = []
        elif isinstance(value, (list, tuple)):
            values = [_format_value(v) for v in value]
        else:
            values = [_format_value(value)]
        if positions:
            entries[positions[0]] = (flag, values, False)
            drop = set(positions[1:])
            entries = [entry for i, entry in enumerate(entries) if i not in drop]
        else:
            entries.append((flag, values, False))

    result: List[str] = []
    for flag, values, joined in entries:
        if flag is None:
            result.extend(values)
        elif joined and len(values) == 1:
            result.append(f"{flag}={values[0]}")
        else:
            result.append(flag)
            result.extend(values)
    return result


def _format_value(value: Union[int, float, str]) -> str:
    return value if isinstance(value, str) else str(value)
