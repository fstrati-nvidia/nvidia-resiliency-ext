# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replica-granular elasticity (HSDP.1): user configuration, the RM, the EM and the CMs."""

from .backends import cluster_manager_from_env
from .cluster_manager import ClusterManager, Observation, ProbeResult, TaskInfo, TaskState
from .cluster_manager_process import ClusterManagerProcess
from .config import (
    ElasticityConfig,
    ElasticityConfigError,
    ElasticWorkerArgs,
    GrowConfig,
    ReplicaSizes,
    SizeOverrides,
    SparesConfig,
    WaitConfig,
    resolve_args,
)
from .elastic_manager import ElasticManager
from .messages import CapacityChanged, RoundMessage, RoundSealed, RoundStarted
from .rendezvous_manager import RendezvousManager
from .slurm_cluster_manager import SlurmClusterManager

__all__ = [
    "CapacityChanged",
    "ClusterManager",
    "ClusterManagerProcess",
    "ElasticManager",
    "ElasticityConfig",
    "ElasticityConfigError",
    "ElasticWorkerArgs",
    "GrowConfig",
    "Observation",
    "ProbeResult",
    "RendezvousManager",
    "ReplicaSizes",
    "RoundMessage",
    "RoundSealed",
    "RoundStarted",
    "SizeOverrides",
    "SlurmClusterManager",
    "SparesConfig",
    "TaskInfo",
    "TaskState",
    "WaitConfig",
    "cluster_manager_from_env",
    "resolve_args",
]
