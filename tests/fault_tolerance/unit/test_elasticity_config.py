# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the user's elasticity configuration (fault_tolerance.elasticity.config)."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from nvidia_resiliency_ext.fault_tolerance import launcher
from nvidia_resiliency_ext.fault_tolerance.config import FaultToleranceConfig
from nvidia_resiliency_ext.fault_tolerance.elasticity import (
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

FULL_JSON = """
{
  "elasticity": {
    "replica_nodes": 32,
    "replicas": {"range": {"min": 1, "max": 6, "step": 1}},
    "spares": {"hot": 1},
    "wait": {"startup": 900, "recovery": 300},
    "grow": {
      "check_interval": 300,
      "cooldown": 7200,
      "acquire_window": 600,
      "failure_wait": 90,
      "stability_window": 600
    },
    "overrides": {
      "1": {"train": {"--global-batch-size": 256, "--lr": 1.0e-4}},
      "6": {"train": {"--global-batch-size": 1536}}
    }
  }
}
"""


def _write(tmp_path, text, name="elastic.json"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _config(**changes):
    data = {"replica_nodes": 4, "replicas": {"range": {"min": 1, "max": 3}}}
    data.update(changes)
    return ElasticityConfig.from_dict(data)


# --- Loading ----------------------------------------------------------------------------------


def test_load_full_json(tmp_path):
    cfg = ElasticityConfig.load(_write(tmp_path, FULL_JSON))
    assert cfg == ElasticityConfig(
        replica_nodes=32,
        replicas=ReplicaSizes((1, 2, 3, 4, 5, 6)),
        spares=SparesConfig(hot=1),
        wait=WaitConfig(startup=900.0, recovery=300.0),
        grow=GrowConfig(
            check_interval=300.0,
            cooldown=7200.0,
            acquire_window=600.0,
            failure_wait=90.0,
            stability_window=600.0,
        ),
        overrides={
            1: SizeOverrides(train={"--global-batch-size": 256, "--lr": 1.0e-4}),
            6: SizeOverrides(train={"--global-batch-size": 1536}),
        },
    )


def test_load_minimal_json_without_top_level_key_uses_defaults(tmp_path):
    text = json.dumps(
        {"replica_nodes": 2, "replicas": {"list": [4, 1, 2]}, "overrides": {"2": {"train": {}}}}
    )
    cfg = ElasticityConfig.load(_write(tmp_path, text))
    assert cfg.replicas.allowed == (1, 2, 4)
    assert (cfg.replicas.min, cfg.replicas.max) == (1, 4)
    assert cfg.spares == SparesConfig(hot=0)
    assert cfg.wait == WaitConfig()
    assert cfg.grow == GrowConfig()
    assert set(cfg.overrides) == {2}


def test_load_reports_the_file(tmp_path):
    path = _write(tmp_path, '{"elasticity": {"replicas": {"list": [1]}}}')
    with pytest.raises(ElasticityConfigError, match=f"{path}: elasticity: 'replica_nodes'"):
        ElasticityConfig.load(path)
    with pytest.raises(ElasticityConfigError, match="Cannot read"):
        ElasticityConfig.load(str(tmp_path / "missing.json"))


def test_load_rejects_yaml(tmp_path):
    path = _write(tmp_path, "elasticity: {replica_nodes: 2, replicas: {list: [1]}}")
    with pytest.raises(ElasticityConfigError, match="is not valid JSON"):
        ElasticityConfig.load(path)


def test_range_with_step():
    assert ReplicaSizes.from_dict({"range": {"min": 2, "max": 8, "step": 3}}).allowed == (2, 5, 8)


def test_largest_at_most():
    sizes = ReplicaSizes((2, 4, 6))
    assert [sizes.largest_at_most(n) for n in (1, 2, 3, 5, 9)] == [None, 2, 2, 4, 6]


def test_smallest_above():
    sizes = ReplicaSizes((2, 4, 6))
    assert [sizes.smallest_above(n) for n in (1, 2, 3, 5, 6, 9)] == [2, 4, 4, 6, None, None]


@pytest.mark.parametrize(
    "changes, match",
    [
        pytest.param({"replica_nodes": 0}, "replica_nodes must be an integer >= 1", id="nodes"),
        pytest.param(
            {"replicas": {"range": {"min": 1, "max": 3}, "list": [1]}},
            "exactly one of",
            id="range_and_list",
        ),
        pytest.param(
            {"replicas": {"range": {"min": 1, "max": 6, "step": 2}}},
            "whole number of steps",
            id="step_misses_max",
        ),
        pytest.param({"replicas": {"range": {"min": 3, "max": 2}}}, "max must be", id="max_lt_min"),
        pytest.param({"replicas": {"list": [1, 2, 2]}}, "distinct", id="list_duplicate"),
        pytest.param({"replicas": {"list": [0, 1]}}, r"list\[0\]", id="list_zero"),
        pytest.param({"replicas": {"list": []}}, "at least one size", id="list_empty"),
        pytest.param({"spares": {"hot": -1}}, "spares.hot", id="negative_spares"),
        pytest.param({"spares": {"cold": 1}}, "unknown keys", id="unknown_key"),
        pytest.param({"wait": {"startup": -5}}, "wait.startup", id="negative_wait"),
        pytest.param({"grow": {"check_interval": 30}}, "check_interval", id="check_too_often"),
        pytest.param({"overrides": {4: {"train": {}}}}, r"sizes \[4\]", id="override_size"),
        pytest.param(
            {"overrides": {1: {"launcher": {"--x": 1}}}}, "unknown keys", id="launcher_override"
        ),
        pytest.param(
            {"overrides": {1: {"train": {"--flag": False}}}}, "use null", id="override_false"
        ),
        pytest.param(
            {"overrides": {1: {"train": {"lr": 1}}}}, "flags like '--name'", id="override_key"
        ),
        pytest.param(
            {"overrides": {1: {"train": {"--x": {"a": 1}}}}}, "expected a value", id="override_dict"
        ),
    ],
)
def test_invalid_config(changes, match):
    with pytest.raises(ElasticityConfigError, match=match):
        _config(**changes)


# --- Checks against the launch ----------------------------------------------------------------


def _validate(cfg=None, min_nodes=4, max_nodes=16, segment=2, task_nodes=4, join_timeout=1200.0):
    (cfg or _config()).validate_for_launch(min_nodes, max_nodes, segment, task_nodes, join_timeout)


def test_validate_for_launch_accepts_a_good_launch():
    _validate()
    _validate(segment=None, task_nodes=None)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param({"segment": 3}, "--ft-segment", id="segment"),
        pytest.param({"task_nodes": 8}, "nodes per array task", id="task_nodes"),
        pytest.param({"min_nodes": 8}, "minimum", id="min_nodes"),
        pytest.param({"max_nodes": 11}, "maximum", id="max_nodes"),
        pytest.param({"join_timeout": 300.0}, "wait.startup", id="join_timeout"),
    ],
)
def test_validate_for_launch_rejects(kwargs, match):
    with pytest.raises(ElasticityConfigError, match=match):
        _validate(**kwargs)


# --- Per-size arguments -----------------------------------------------------------------------


BASE = ["--lr", "1e-3", "--data-path", "a", "b", "--bf16", "--seq-length=4096", "--lr", "2e-3"]


@pytest.mark.parametrize(
    "overrides, expected",
    [
        pytest.param({}, BASE, id="no_overrides"),
        pytest.param(
            {"--lr": 1.0e-4},
            ["--lr", "0.0001", "--data-path", "a", "b", "--bf16", "--seq-length=4096"],
            id="replace_in_place_and_drop_repeats",
        ),
        pytest.param(
            {"--data-path": ["c"], "--seq-length": 8192},
            ["--lr", "1e-3", "--data-path", "c", "--bf16", "--seq-length", "8192", "--lr", "2e-3"],
            id="replace_values",
        ),
        pytest.param(
            {"--bf16": None, "--data-path": None},
            ["--lr", "1e-3", "--seq-length=4096", "--lr", "2e-3"],
            id="remove",
        ),
        pytest.param(
            {"--use-x": True, "--gbs": 256, "--absent": None},
            BASE + ["--use-x", "--gbs", "256"],
            id="add",
        ),
    ],
)
def test_resolve_args(overrides, expected):
    assert resolve_args(BASE, overrides) == expected


def test_resolve_args_keeps_leading_positionals():
    assert resolve_args(["train.yaml", "--x", "1"], {"--x": 2}) == ["train.yaml", "--x", "2"]


def test_train_args_per_size():
    cfg = _config(overrides={1: {"train": {"--global-batch-size": 16, "--bf16": None}}})
    base = ["--global-batch-size", "48", "--bf16"]
    assert cfg.all_train_args(base) == {
        1: ["--global-batch-size", "16"],
        2: base,
        3: base,
    }
    with pytest.raises(ElasticityConfigError, match="not an allowed size"):
        cfg.train_args(base, 5)


def test_replicas_for_nodes():
    cfg = _config(replicas={"list": [1, 3]})
    assert cfg.replicas_for_nodes(4) == 1
    assert cfg.replicas_for_nodes(12) == 3
    # 2 replicas isn't allowed; 6 nodes isn't whole replicas; 0 is below the smallest size.
    for nodes in (8, 6, 0):
        with pytest.raises(ElasticityConfigError, match="same elasticity config"):
            cfg.replicas_for_nodes(nodes)


# The worker arguments as the launcher builds them: its own (-u, the script, --local-rank), then
# the training script's, which here start with a positional argument.
LAUNCH_ARGS = ["-u", "wrapper.py", "--local-rank=%local_rank%", "pretrain.py", "--bf16", "--n", "3"]


def test_worker_args_get_the_overrides_of_the_rounds_size():
    cfg = _config(overrides={1: {"train": {"--n": 1, "--bf16": None}}, 2: {"train": {"--n": 2}}})
    worker_args = ElasticWorkerArgs(cfg, train_args_start=3)

    launcher_args = LAUNCH_ARGS[:3]
    assert worker_args.for_round(LAUNCH_ARGS, 4) == (1, launcher_args + ["pretrain.py", "--n", "1"])
    assert worker_args.for_round(LAUNCH_ARGS, 8) == (
        2,
        launcher_args + ["pretrain.py", "--bf16", "--n", "2"],
    )
    # No override for 3 replicas: the launch arguments as they are.
    assert worker_args.for_round(LAUNCH_ARGS, 12) == (3, LAUNCH_ARGS)
    with pytest.raises(ElasticityConfigError, match="not an allowed size"):
        worker_args.for_round(LAUNCH_ARGS, 6)


def test_worker_args_leave_the_launchers_own_arguments():
    """An override of a flag the launcher also passes changes only the training script's."""
    cfg = _config(overrides={1: {"train": {"--local-rank": None}}})
    assert ElasticWorkerArgs(cfg, train_args_start=3).for_round(LAUNCH_ARGS, 4) == (
        1,
        LAUNCH_ARGS,
    )
    cfg = _config(overrides={1: {"train": {"--n": None}}})
    # Merging the whole list instead would take pretrain.py for a value of --local-rank; here it
    # is the training script's first argument, and stays.
    _, args = ElasticWorkerArgs(cfg, train_args_start=3).for_round(LAUNCH_ARGS, 4)
    assert args == LAUNCH_ARGS[:5]


# --- Launcher ---------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_slurm_array(monkeypatch):
    for name in (
        "SLURM_ARRAY_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
        "SLURM_NNODES",
        "SLURM_JOB_NUM_NODES",
    ):
        monkeypatch.delenv(name, raising=False)


def test_launcher_flag_sets_the_config_path():
    args = launcher.parse_args(
        ["--nnodes=4:16", "--ft-elasticity-config=/path/elastic.json", "train.py"]
    )
    assert FaultToleranceConfig.from_args(args).elasticity_config == "/path/elastic.json"
    assert FaultToleranceConfig().elasticity_config is None


def _check(tmp_path, text, min_nodes=32, max_nodes=224, rdzv_configs=None, segment=None):
    path = _write(tmp_path, text)
    return launcher._check_elasticity_config(
        SimpleNamespace(training_script_args=["--global-batch-size", "512"]),
        FaultToleranceConfig(elasticity_config=path, segment=segment),
        min_nodes,
        max_nodes,
        {"join_timeout": 1200} if rdzv_configs is None else rdzv_configs,
    )


def test_launcher_check_without_config_returns_none():
    assert (
        launcher._check_elasticity_config(
            SimpleNamespace(training_script_args=[]), FaultToleranceConfig(), 1, 1, {}
        )
        is None
    )


def test_launcher_check_loads_and_logs_each_size(tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        cfg = _check(tmp_path, FULL_JSON, segment=4)
    assert cfg.replicas.max == 6
    logged = caplog.text
    assert "training arguments at 1 replica(s): ['--global-batch-size', '256', '--lr'" in logged
    assert "training arguments at 3 replica(s): ['--global-batch-size', '512']" in logged
    assert "training arguments at 6 replica(s): ['--global-batch-size', '1536']" in logged


def test_launcher_check_uses_the_effective_join_timeout(tmp_path):
    # Without join_timeout in --rdzv-conf, the default (300 s) is below wait.startup (900 s).
    with pytest.raises(ElasticityConfigError, match="join timeout"):
        _check(tmp_path, FULL_JSON, rdzv_configs={})


SMALL_JSON = json.dumps(
    {
        "elasticity": {
            "replica_nodes": 1,
            "replicas": {"range": {"min": 1, "max": 2}},
            "wait": {"startup": 10, "recovery": 10},
            "overrides": {"1": {"train": {"--n": 1}}},
        }
    }
)


def _launch_config(cli_args):
    args = launcher.get_args_parser().parse_args(cli_args)
    with patch.object(launcher.LocalElasticAgent, "setup_rank_monitors_early", return_value={}):
        return launcher.config_from_args(args)


def test_launch_config_has_the_elastic_worker_args(tmp_path):
    path = _write(tmp_path, SMALL_JSON)
    config, _, cmd_args = _launch_config(
        ["--nnodes=1:3", f"--ft-elasticity-config={path}", "train.py", "--n", "2"]
    )

    worker_args = config.elastic_worker_args
    assert worker_args.config.replicas.allowed == (1, 2)
    # The training script's arguments are the last ones.
    assert cmd_args[worker_args.train_args_start :] == ["--n", "2"]
    assert worker_args.for_round(cmd_args, 1) == (1, cmd_args[:-1] + ["1"])
    assert worker_args.for_round(cmd_args, 2) == (2, cmd_args)


def test_launch_config_without_elasticity_has_no_worker_args():
    config, _, _ = _launch_config(["--nnodes=1:3", "train.py", "--n", "2"])
    assert config.elastic_worker_args is None


def test_launcher_check_uses_the_array_task_size(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "1")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_NNODES", "64")
    with pytest.raises(ElasticityConfigError, match="nodes per array task"):
        _check(tmp_path, FULL_JSON)
