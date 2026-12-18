# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Picks the ClusterManager (CM) for the scheduler the job runs under, from its environment.

The CM's settings are deployment details that the job script owns, so they come from the
environment, not from the launcher's options:

- **Slurm:** a job array whose script runs the Slurm helper and sets ``NVRX_SLURM_HELPER_DIR`` to
  the helper's directory.
- Other schedulers (Kubernetes) are added here, detected from their own environment.

Without any, there is no CM: the job keeps the capacity it was submitted with, and elastic rounds
still work with the nodes that arrive.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Mapping, Optional

from ...shared_utils.log_manager import LogConfig
from .cluster_manager import ClusterManager
from .cluster_manager_process import ClusterManagerProcess
from .slurm_cluster_manager import HELPER_DIR_ENV, SlurmClusterManager

log = logging.getLogger(LogConfig.name)


def cluster_manager_from_env(env: Optional[Mapping[str, str]] = None) -> Optional[ClusterManager]:
    """Return the CM for this job, run in a child process, or None if there is none.

    Raises:
        ValueError: if the environment asks for a CM it can't have.
    """
    env = os.environ if env is None else env
    helper_dir = env.get(HELPER_DIR_ENV)
    if helper_dir:
        if not env.get("SLURM_ARRAY_JOB_ID"):
            raise ValueError(f"{HELPER_DIR_ENV} is set, but this is not a Slurm job array")
        if not os.path.isabs(helper_dir):
            raise ValueError(f"{HELPER_DIR_ENV} must be an absolute path, got {helper_dir!r}")
        # The job-controller runs in the control task.
        control_task = env.get("SLURM_ARRAY_TASK_ID", "0")
        log.info(
            "Cluster manager: Slurm, through the Slurm helper in %s (control task %s)",
            helper_dir,
            control_task,
        )
        return ClusterManagerProcess(
            functools.partial(SlurmClusterManager, helper_dir, control_task)
        )
    log.info("No cluster manager: the job keeps the capacity it was submitted with")
    return None
