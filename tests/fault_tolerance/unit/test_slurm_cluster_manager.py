# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Slurm ClusterManager, alone and with the Slurm helper over a fake Slurm."""

import json

import pytest

from nvidia_resiliency_ext.fault_tolerance.elasticity import (
    ClusterManagerProcess,
    ProbeResult,
    SlurmClusterManager,
    TaskState,
    cluster_manager_from_env,
)
from nvidia_resiliency_ext.fault_tolerance.elasticity.slurm_cluster_manager import is_blocked
from nvidia_resiliency_ext.fault_tolerance.elasticity.slurm_helper import (
    SlurmHelper,
    parse_slurm_time,
    read_json,
    write_json_atomic,
)

from .test_slurm_helper import ROWS, START, FakeSlurm

NOW = 1_000_000.0


class Clock:
    def __init__(self, now=NOW):
        self.now = now

    def __call__(self):
        return self.now


def _observed(**changes):
    observed = {
        "format": 1,
        "written_at": NOW,
        "poll": 1,
        "applied_seq": 0,
        "observed_at": NOW - 1.0,
        "throttle": 3,
        "tasks": [
            {"id": "0", "state": "RUNNING", "reason": None, "start": None, "nodes": ["n0"]},
            {"id": "1", "state": "RUNNING", "reason": None, "start": None, "nodes": ["n1", "n2"]},
            {"id": "2", "state": "RUNNING", "reason": None, "start": None, "nodes": ["n3"]},
            {"id": "3", "state": "PENDING", "reason": "Resources", "start": NOW + 60, "nodes": []},
            {"id": "6", "state": "COMPLETING", "reason": None, "start": None, "nodes": ["n6"]},
        ],
        "throttled": 4,
        "drained_nodes": ["n3"],
        "probes": [{"id": 1, "nodes": 8, "start": NOW + 300, "probed_at": NOW - 5, "error": None}],
        "last_probe_id": 1,
        "errors": ["squeue: slow"],
    }
    observed.update(changes)
    return observed


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def cm(tmp_path, clock):
    cm = SlurmClusterManager(str(tmp_path), control_task="0", clock=clock)
    write_json_atomic(cm.observed_path, _observed())
    cm.start()
    return cm


def _desired(cm):
    return read_json(cm.desired_path)


# --- observed.json -> Observation ------------------------------------------------------------------


def test_observe_maps_the_helpers_report(cm):
    observation = cm.observe()

    assert observation.alive
    assert (observation.observed_at, observation.capacity) == (NOW - 1.0, 3)
    states = {task.task_id: task.state for task in observation.tasks}
    assert states == {
        "0": TaskState.RUNNING,
        "1": TaskState.RUNNING,
        "2": TaskState.RUNNING,
        "3": TaskState.PENDING,
        "6": TaskState.ENDING,
    }
    assert observation.task_of("n2").task_id == "1"
    assert observation.tasks[3].reason == "Resources"
    assert observation.tasks[3].start_estimate == NOW + 60
    # 1 listed pending task, 4 held by the throttle: 5 array indices can still start.
    assert (observation.held_by_capacity, observation.budget_left) == (4, 5)
    assert observation.drained_nodes == ("n3",)
    assert observation.probe(8) == ProbeResult(8, NOW + 300, NOW - 5, None)
    assert observation.errors == ("squeue: slow",)
    assert not observation.tasks[3].blocked


@pytest.mark.parametrize(
    ("reason", "blocked"),
    [
        (None, False),
        ("Resources", False),
        ("Priority", False),
        ("BeginTime", False),
        ("JobArrayTaskLimit", False),  # the job's own throttle, which the EM can raise
        ("QOSMaxNodePerUserLimit", True),
        ("QOSGrpGRES", True),
        ("AssocGrpNodeLimit", True),
        ("MaxNodePerUserLimit", True),
        ("JobHeldUser", True),
        ("ReqNodeNotAvail, UnavailableNodes:n7", True),
        ("PartitionTimeLimit", True),
        ("BadConstraints", True),
    ],
)
def test_pending_reasons_that_block_a_task(reason, blocked):
    assert is_blocked(reason) is blocked


def test_observe_marks_blocked_tasks(cm, clock):
    tasks = _observed()["tasks"]
    tasks[3]["reason"] = "QOSMaxNodePerUserLimit"
    write_json_atomic(cm.observed_path, _observed(written_at=NOW + 10, poll=2, tasks=tasks))
    clock.now += 10

    assert cm.observe().tasks[3].blocked


def test_helper_errors_are_reported_once_per_poll(cm):
    assert cm.observe().errors == ("squeue: slow",)
    assert cm.observe().errors == ()
    write_json_atomic(cm.observed_path, _observed(poll=2))
    assert cm.observe().errors == ("squeue: slow",)


def test_helper_is_dead_after_three_polls_without_a_report(cm, clock):
    clock.now = NOW + 30
    assert cm.observe().alive
    clock.now = NOW + 40
    assert not cm.observe().alive


def test_no_report_yet(tmp_path, clock):
    cm = SlurmClusterManager(str(tmp_path), clock=clock)
    cm.start()
    observation = cm.observe()
    assert not observation.alive
    assert observation.tasks == ()


# --- Requests -> desired.json ----------------------------------------------------------------------


def test_each_request_writes_a_new_version(cm):
    assert cm.set_desired_capacity(2) == 1
    assert cm.probe([4, 8]) == 2
    assert cm.release(["n3"]) == 3
    assert _desired(cm) == {
        "seq": 3,
        "throttle": 2,
        "end_tasks": ["2"],
        # Probe 1 already ran (last_probe_id 1); new ids continue from there.
        "probes": [{"id": 2, "nodes": 4}, {"id": 3, "nodes": 8}],
    }
    # A released task shows as ending until it is gone.
    assert cm.observe().task_of("n3").state == TaskState.ENDING


def test_release_ends_whole_tasks_only(cm):
    seq = cm.release(["n1", "n3", "nX"])  # n1 is half of task 1; nX is unknown
    assert _desired(cm)["end_tasks"] == ["2"]
    assert seq == 1
    (error,) = cm.observe().errors[1:]
    assert "['n1', 'nX']" in error


def test_releasing_the_control_task_is_refused(cm):
    assert cm.release(["n0", "n3"]) == 0
    assert read_json(cm.desired_path) is None
    assert any("control processes" in error for error in cm.observe().errors)


def test_finished_work_is_dropped_from_the_next_version(cm):
    cm.release(["n3"])
    cm.probe([4])
    # The helper ended task 2 and ran probe 2.
    tasks = [task for task in _observed()["tasks"] if task["id"] != "2"]
    write_json_atomic(
        cm.observed_path, _observed(poll=2, applied_seq=2, tasks=tasks, last_probe_id=2)
    )
    cm.observe()
    cm.set_desired_capacity(2)
    desired = _desired(cm)
    assert (desired["end_tasks"], desired["probes"]) == ([], [])


def test_a_restarted_cm_continues_from_the_files(cm, tmp_path, clock):
    cm.set_desired_capacity(2)
    cm.probe([4])
    write_json_atomic(cm.observed_path, _observed(applied_seq=5))  # the helper saw seq 5

    restarted = SlurmClusterManager(str(tmp_path), clock=clock)
    restarted.start()
    assert restarted.seq == 5
    assert restarted.probe([16]) == 6
    desired = _desired(restarted)
    assert desired["throttle"] == 2
    assert [p["id"] for p in desired["probes"]] == [2, 3]


# --- With the helper -------------------------------------------------------------------------------


def test_cm_and_helper_through_the_files(tmp_path):
    """Lower the throttle, release a task, and probe; the helper applies it on Slurm."""
    slurm = FakeSlurm(ROWS)
    helper = SlurmHelper(str(tmp_path), "123", runner=slurm)
    cm = SlurmClusterManager(str(tmp_path))
    helper.poll()
    cm.start()
    assert cm.observe().capacity == 4

    cm.set_desired_capacity(2)
    cm.release(cm.observe().task_of("node03").nodes)  # task 2
    last = cm.probe([4])
    helper.poll()

    observation = cm.observe()
    assert observation.applied_request == last
    assert observation.capacity == 2
    assert observation.task_of("node03") is None
    assert observation.probe(4).start_estimate == parse_slurm_time(START)
    assert slurm.commands("scancel") == [["scancel", "123_2"]]
    assert observation.errors == ()


# --- Picking the CM --------------------------------------------------------------------------------


def test_no_cluster_manager_without_its_environment():
    assert cluster_manager_from_env({"SLURM_ARRAY_JOB_ID": "123"}) is None


def test_slurm_cluster_manager_from_the_environment(tmp_path):
    cm = cluster_manager_from_env(
        {
            "NVRX_SLURM_HELPER_DIR": str(tmp_path),
            "SLURM_ARRAY_JOB_ID": "123",
            "SLURM_ARRAY_TASK_ID": "0",
        }
    )
    assert isinstance(cm, ClusterManagerProcess)
    built = cm._factory()  # what the child process builds
    assert isinstance(built, SlurmClusterManager)
    assert built.desired_path == str(tmp_path / "desired.json")


@pytest.mark.parametrize(
    "env, match",
    [
        ({"NVRX_SLURM_HELPER_DIR": "/x"}, "not a Slurm job array"),
        ({"NVRX_SLURM_HELPER_DIR": "rel/dir", "SLURM_ARRAY_JOB_ID": "1"}, "absolute"),
    ],
)
def test_bad_cluster_manager_environment(env, match):
    with pytest.raises(ValueError, match=match):
        cluster_manager_from_env(env)


def test_observed_example_is_json(tmp_path):
    """The format in this file stays what the helper writes."""
    helper = SlurmHelper(str(tmp_path), "123", runner=FakeSlurm(ROWS))
    written = helper.poll()
    assert set(written) == set(_observed())
    assert json.loads(json.dumps(written)) == written
