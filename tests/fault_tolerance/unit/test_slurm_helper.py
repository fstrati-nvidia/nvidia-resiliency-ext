# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Slurm helper (elasticity/slurm_helper.py), with a fake Slurm."""

import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from nvidia_resiliency_ext.fault_tolerance.elasticity import slurm_helper
from nvidia_resiliency_ext.fault_tolerance.elasticity.slurm_helper import (
    SlurmHelper,
    expand_hostlist,
    parse_slurm_time,
    write_json_atomic,
)

START = "2026-12-18T14:05:00"


class FakeSlurm:
    """Answers the helper's commands from a small array job: task 0 runs the control processes."""

    def __init__(self, rows, throttle=4):
        # squeue rows: "task|state|reason|start|nodes"
        self.rows = list(rows)
        self.throttle = throttle
        self.throttle_sticks = True
        self.drained = []
        self.failing = set()
        self.calls = []

    def __call__(self, command):
        self.calls.append(list(command))
        name = command[0]
        if name in self.failing:
            return 1, "", f"{name}: fake failure"
        if name == "squeue":
            return 0, "".join(row + "\n" for row in self.rows), ""
        if command[:2] == ["scontrol", "show"]:
            return (
                0,
                f"JobId=124 ArrayJobId=123 ArrayTaskId=0 ArrayTaskThrottle={self.throttle} "
                "Partition=batch Account=acct QOS=normal Reservation=(null) TimeLimit=04:00:00\n",
                "",
            )
        if command[:2] == ["scontrol", "update"]:
            if self.throttle_sticks:
                self.throttle = int(command[3].split("=")[1])
            return 0, "", ""
        if name == "scancel":
            task = command[1].split("_")[1]
            self.rows = [row for row in self.rows if row.split("|")[0] != task]
            return 0, "", ""
        if name == "sinfo":
            return 0, "".join(node + "\n" for node in self.drained), ""
        if name == "sbatch":
            return 0, "", f"sbatch: Job 99 to start at {START} using 8 processors on nodes x\n"
        raise AssertionError(f"unexpected command {command}")

    def commands(self, name):
        return [call for call in self.calls if call[0] == name]


# With the throttle 4: 3 tasks started (6 is COMPLETING), so task 3 has the last slot and waits
# for resources, and 4 and 5 wait for the throttle.
ROWS = [
    "0|RUNNING|None|N/A|node00",
    "1|RUNNING|None|N/A|node[01-02]",
    "2|RUNNING|None|N/A|node03",
    "3|PENDING|Resources|2026-12-18T14:05:00|",
    "4|PENDING|JobArrayTaskLimit|N/A|",
    "5|PENDING|JobArrayTaskLimit|N/A|",
    "6|COMPLETING|None|N/A|node06",
]


@pytest.fixture
def slurm():
    return FakeSlurm(ROWS)


@pytest.fixture
def helper(tmp_path, slurm):
    return SlurmHelper(
        str(tmp_path), "123", probe_args=["--segment=1", "--exclusive"], runner=slurm
    )


def _desired(helper, **desired):
    write_json_atomic(helper.desired_path, desired)


def _read_observed(helper):
    with open(helper.observed_path, encoding="utf-8") as f:
        return json.load(f)


# --- Parsing ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hostlist, hosts",
    [
        ("node01", ["node01"]),
        ("node[01-03]", ["node01", "node02", "node03"]),
        ("node[08-10,12]", ["node08", "node09", "node10", "node12"]),
        ("a[1-2],b7", ["a1", "a2", "b7"]),
        ("rack[1-2]-n[1-2]", ["rack1-n1", "rack1-n2", "rack2-n1", "rack2-n2"]),
        ("", []),
    ],
)
def test_expand_hostlist(hostlist, hosts):
    assert expand_hostlist(hostlist) == hosts


def test_parse_slurm_time():
    assert parse_slurm_time(START) == time.mktime(time.strptime(START, "%Y-%m-%dT%H:%M:%S"))
    assert parse_slurm_time("N/A") is None
    assert parse_slurm_time("Unknown") is None


# --- Observing -------------------------------------------------------------------------------------


def test_poll_writes_what_slurm_reports(helper, slurm):
    slurm.drained = ["node02", "elsewhere"]

    observed = helper.poll()

    assert observed == _read_observed(helper)
    assert (observed["poll"], observed["applied_seq"], observed["throttle"]) == (1, 0, 4)
    tasks = {task["id"]: task for task in observed["tasks"]}
    # The pending tasks the throttle holds back are counted, not listed. Listed in index order.
    assert list(tasks) == ["0", "1", "2", "3", "6"]
    assert observed["throttled"] == 2
    assert tasks["1"]["nodes"] == ["node01", "node02"]
    assert tasks["3"] == {
        "id": "3",
        "state": "PENDING",
        "reason": "Resources",
        "start": parse_slurm_time(START),
        "nodes": [],
    }
    assert tasks["6"]["state"] == "COMPLETING"
    # Only the job's own drained nodes.
    assert observed["drained_nodes"] == ["node02"]
    assert observed["errors"] == []
    assert observed["observed_at"] <= observed["written_at"]
    # Nothing was changed.
    assert not slurm.commands("scancel") and not slurm.commands("sbatch")


def test_throttled_counts_the_tasks_beyond_the_throttle_whatever_the_reason(tmp_path):
    """Another limit blocks first, so Slurm reports it for every pending task."""
    rows = ["0|RUNNING|None|N/A|node00", "1|RUNNING|None|N/A|node01"] + [
        f"{task}|PENDING|QOSMaxNodePerUserLimit|N/A|" for task in (5, 3, 4, 2)
    ]
    observed = SlurmHelper(str(tmp_path), "123", runner=FakeSlurm(rows, throttle=3)).poll()

    # One free slot, which the lowest index gets; the other 3 wait for the throttle too.
    assert [(task["id"], task["reason"]) for task in observed["tasks"]] == [
        ("0", None),
        ("1", None),
        ("2", "QOSMaxNodePerUserLimit"),
    ]
    assert observed["throttled"] == 3


def test_pending_reason_none_is_null(tmp_path):
    """Right after an update, Slurm reports the reason None until it schedules again."""
    rows = ["0|RUNNING|None|N/A|node00", "1|PENDING|None|N/A|"]
    observed = SlurmHelper(str(tmp_path), "123", runner=FakeSlurm(rows, throttle=2)).poll()
    assert observed["tasks"][1] == {
        "id": "1",
        "state": "PENDING",
        "reason": None,
        "start": None,
        "nodes": [],
    }


def test_without_a_throttle_the_reason_tells_the_throttled_tasks(helper, slurm):
    slurm.failing.add("scontrol")
    observed = helper.poll()
    assert observed["throttle"] is None
    assert [task["id"] for task in observed["tasks"]] == ["0", "1", "2", "3", "6"]
    assert observed["throttled"] == 2  # 4 and 5, JobArrayTaskLimit


def test_squeue_failure_keeps_the_last_observation(helper, slurm):
    first = helper.poll()
    slurm.failing.add("squeue")

    second = helper.poll()

    assert second["poll"] == 2
    assert second["observed_at"] == first["observed_at"]
    assert second["tasks"] == first["tasks"]
    assert second["written_at"] >= first["written_at"]  # still a heartbeat
    assert any("squeue" in error for error in second["errors"])


def test_unreadable_desired_is_reported(helper):
    with open(helper.desired_path, "w", encoding="utf-8") as f:
        f.write("{not json")
    observed = helper.poll()
    assert any("desired.json" in error for error in observed["errors"])
    assert observed["tasks"]


# --- Applying a desired version --------------------------------------------------------------------


def test_applies_probes_then_throttle_then_ends_tasks(helper, slurm):
    _desired(
        helper,
        seq=1,
        throttle=2,
        end_tasks=["2", "0", "9"],  # 0 hosts the control processes; 9 has ended
        probes=[{"id": 1, "nodes": 4}],
    )

    observed = helper.poll()

    order = [call[0] if call[0] != "scontrol" else f"scontrol {call[1]}" for call in slurm.calls]
    assert order.index("sbatch") < order.index("scontrol update") < order.index("scancel")
    assert slurm.commands("scancel") == [["scancel", "123_2"]]
    assert observed["applied_seq"] == 1
    assert observed["throttle"] == 2
    assert "2" not in {task["id"] for task in observed["tasks"]}
    assert any("refused to end task 0" in error for error in observed["errors"])
    assert observed["probes"] == [
        {
            "id": 1,
            "nodes": 4,
            "start": parse_slurm_time(START),
            "probed_at": observed["probes"][0]["probed_at"],
            "error": None,
        }
    ]


def test_a_version_is_applied_once(helper, slurm):
    _desired(helper, seq=1, throttle=2, probes=[{"id": 1, "nodes": 4}])
    helper.poll()
    calls = len(slurm.calls)

    helper.poll()

    new = slurm.calls[calls:]
    assert not [call for call in new if call[0] == "sbatch" or call[:2] == ["scontrol", "update"]]


def test_new_probes_run_once_by_id(helper, slurm):
    _desired(helper, seq=1, probes=[{"id": 1, "nodes": 4}])
    helper.poll()
    # A later version still lists probe 1, and adds probe 2.
    _desired(helper, seq=2, probes=[{"id": 1, "nodes": 4}, {"id": 2, "nodes": 8}])
    observed = helper.poll()

    assert [call[2] for call in slurm.commands("sbatch")] == ["--nodes=4", "--nodes=8"]
    assert [probe["id"] for probe in observed["probes"]] == [1, 2]
    assert observed["last_probe_id"] == 2


def test_tasks_are_not_ended_until_the_throttle_is_lowered(helper, slurm):
    slurm.throttle_sticks = False
    _desired(helper, seq=1, throttle=2, end_tasks=["2"])

    observed = helper.poll()

    assert not slurm.commands("scancel")
    assert observed["applied_seq"] == 0
    assert any("retrying" in error for error in observed["errors"])

    slurm.throttle_sticks = True
    observed = helper.poll()
    assert slurm.commands("scancel") == [["scancel", "123_2"]]
    assert observed["applied_seq"] == 1


def test_probe_uses_the_jobs_settings(helper, slurm):
    _desired(helper, seq=1, probes=[{"id": 1, "nodes": 16}])
    helper.poll()
    (command,) = slurm.commands("sbatch")
    assert command == [
        "sbatch",
        "--test-only",
        "--nodes=16",
        "--partition=batch",
        "--account=acct",
        "--qos=normal",
        "--time=04:00:00",
        "--segment=1",
        "--exclusive",
        "--wrap=true",
    ]


def test_failed_probe_reports_the_error(helper, slurm):
    slurm.failing.add("sbatch")
    _desired(helper, seq=1, probes=[{"id": 1, "nodes": 4}])
    (probe,) = helper.poll()["probes"]
    assert probe["start"] is None
    assert "fake failure" in probe["error"]


# --- Command line ----------------------------------------------------------------------------------


def _executable(path, source):
    path.write_text(source, encoding="utf-8")
    path.chmod(0o755)


def test_command_line_polls_once(tmp_path):
    """The script as the batch script runs it: a host python3, Slurm commands on PATH."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _executable(fake_bin / "squeue", "#!/bin/bash\necho '0|RUNNING|None|N/A|node00'\n")
    _executable(fake_bin / "scontrol", "#!/bin/bash\necho 'ArrayTaskThrottle=2'\n")
    _executable(fake_bin / "sinfo", "#!/bin/bash\n")
    directory = tmp_path / "cluster"
    env = dict(os.environ, PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}")

    # -I: only the standard library, as on the host.
    subprocess.run(
        [
            sys.executable,
            "-I",
            slurm_helper.__file__,
            "--dir",
            str(directory),
            "--array-job-id",
            "123",
            "--once",
        ],
        env=env,
        check=True,
        timeout=60,
    )

    with open(directory / "observed.json", encoding="utf-8") as f:
        observed = json.load(f)
    assert observed["throttle"] == 2
    assert observed["tasks"][0]["nodes"] == ["node00"]


# --- --supervise ------------------------------------------------------------------------------------


def _wait_for(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def _in_thread(supervisor):
    thread = threading.Thread(target=supervisor.run, daemon=True)
    thread.start()
    return thread


def test_supervisor_restarts_the_helper_after_a_growing_wait(tmp_path):
    starts = tmp_path / "starts"
    child = f"import time; open({str(starts)!r}, 'a').write(f'{{time.monotonic()}}\\n'); exit(1)"
    supervisor = slurm_helper.Supervisor([sys.executable, "-c", child], 0.2, 0.8)
    thread = _in_thread(supervisor)
    try:
        _wait_for(lambda: starts.exists() and len(starts.read_text().split()) >= 4)
    finally:
        supervisor.stop()
        thread.join(10)
    assert not thread.is_alive()
    times = [float(t) for t in starts.read_text().split()]
    gaps = [b - a for a, b in zip(times, times[1:])]
    # 0.2, 0.4, then 0.8 s, plus the time a child takes to start.
    assert gaps[0] >= 0.2 and gaps[1] >= 0.4 and gaps[2] >= 0.8
    assert supervisor.restarts >= 3


def test_supervisor_stop_ends_the_helper_without_a_restart(tmp_path):
    starts = tmp_path / "starts"
    child = f"import time; open({str(starts)!r}, 'a').write('x\\n'); time.sleep(60)"
    supervisor = slurm_helper.Supervisor([sys.executable, "-c", child], 0.1, 0.1)
    thread = _in_thread(supervisor)
    _wait_for(starts.exists)
    supervisor.stop()
    thread.join(10)
    assert not thread.is_alive()
    assert starts.read_text() == "x\n"
    assert supervisor.restarts == 0


def test_the_helper_exits_when_its_supervisor_is_gone(tmp_path):
    # The test process is the parent, not pid 1: the helper exits before its first poll.
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            slurm_helper.__file__,
            "--dir",
            str(tmp_path / "cluster"),
            "--array-job-id",
            "123",
            "--parent-pid=1",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0
    assert "supervisor (pid 1) is gone" in result.stderr
    assert not (tmp_path / "cluster" / "observed.json").exists()


def test_command_line_supervise_serves_until_sigterm(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _executable(fake_bin / "squeue", "#!/bin/bash\necho '0|RUNNING|None|N/A|node00'\n")
    _executable(fake_bin / "scontrol", "#!/bin/bash\necho 'ArrayTaskThrottle=2'\n")
    _executable(fake_bin / "sinfo", "#!/bin/bash\n")
    directory = tmp_path / "cluster"
    observed = directory / "observed.json"
    env = dict(os.environ, PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    supervisor = subprocess.Popen(
        [
            sys.executable,
            "-I",
            slurm_helper.__file__,
            "--dir",
            str(directory),
            "--array-job-id",
            "123",
            "--interval",
            "0.2",
            "--supervise",
        ],
        env=env,
    )
    try:
        _wait_for(observed.exists, timeout=30.0)
        supervisor.send_signal(signal.SIGTERM)
        assert supervisor.wait(timeout=30) == 0
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
    # The helper has stopped too: observed.json no longer changes.
    written = observed.stat().st_mtime_ns
    time.sleep(1.0)
    assert observed.stat().st_mtime_ns == written
