# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ClusterManager (CM) interface, the CM child process, and the EM's use of it."""

import os
import queue
import sys
import threading
import time
from unittest.mock import MagicMock

import pytest

from nvidia_resiliency_ext.fault_tolerance.elasticity import (
    ClusterManager,
    ClusterManagerProcess,
    ElasticityConfig,
    ElasticManager,
    Observation,
    ProbeResult,
    RendezvousManager,
    TaskInfo,
    TaskState,
)
from nvidia_resiliency_ext.fault_tolerance.elasticity import cluster_manager_process as cmp
from nvidia_resiliency_ext.fault_tolerance.rdzv_utils import ROUND_SEAL_DEADLINE, RoundSeal

# --- Fake CMs (module level, so a CM child process can import them by reference) ---------------


class InMemoryClusterManager(ClusterManager):
    """A CM over a fake scheduler, following the interface's rules: requests queue, and apply in
    order at the next scheduler poll, which each ``observe()`` does. Probes estimate a start
    60 s per node from now."""

    def __init__(self, tasks, capacity, control_task="0", clock=time.time):
        self._tasks = {task.task_id: task for task in tasks}
        self._capacity = capacity
        self._control_task = control_task
        self._clock = clock
        self._queue = []
        self._next_request = 0
        self._applied = 0
        self._probes = {}
        self.started = False
        self.closed = False

    def start(self):
        self.started = True

    def close(self):
        self.closed = True

    def observe(self):
        now = self._clock()
        errors = []
        for number, (kind, value) in self._queue:
            if kind == "probe":
                for n in value:
                    self._probes[n] = ProbeResult(n, now + 60.0 * n, now)
            elif kind == "capacity":
                self._capacity = value
            else:
                errors.extend(self._release(set(value)))
            self._applied = number
        self._queue = []
        return Observation(
            observed_at=now,
            alive=True,
            applied_request=self._applied,
            capacity=self._capacity,
            tasks=tuple(self._tasks.values()),
            probes=tuple(self._probes.values()),
            errors=tuple(errors),
        )

    def probe(self, node_counts):
        return self._queue_request(("probe", tuple(node_counts)))

    def set_desired_capacity(self, tasks):
        return self._queue_request(("capacity", tasks))

    def release(self, nodes):
        return self._queue_request(("release", tuple(nodes)))

    def _release(self, nodes):
        control = self._tasks.get(self._control_task)
        if control is not None and nodes & set(control.nodes):
            return [f"release refused: task {self._control_task} hosts the control processes"]
        for task in list(self._tasks.values()):
            if task.nodes and set(task.nodes) <= nodes:
                self._tasks[task.task_id] = TaskInfo(task.task_id, TaskState.ENDING, task.nodes)
        return []

    def _queue_request(self, request):
        self._next_request += 1
        self._queue.append((self._next_request, request))
        return self._next_request


def two_running_tasks():
    """A CM factory: tasks 0 and 1 run, task 2 waits, capacity 2."""
    return InMemoryClusterManager(
        [
            TaskInfo("0", TaskState.RUNNING, ("n0",)),
            TaskInfo("1", TaskState.RUNNING, ("n1",)),
            TaskInfo("2", TaskState.PENDING, (), "JobArrayTaskLimit"),
        ],
        capacity=2,
    )


class ExitingClusterManager(InMemoryClusterManager):
    """Exits its process as soon as it is asked to release node ``crash``."""

    def release(self, nodes):
        if "crash" in nodes:
            os._exit(3)
        return super().release(nodes)


def exiting():
    return ExitingClusterManager([TaskInfo("0", TaskState.RUNNING, ("n0",))], capacity=1)


class HangingClusterManager(InMemoryClusterManager):
    """Reports once, then stops reporting: its second observe() never returns."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._observed = False

    def observe(self):
        if self._observed:
            time.sleep(3600)
        self._observed = True
        return super().observe()


def hanging():
    return HangingClusterManager([], capacity=1)


# --- Helpers ---------------------------------------------------------------------------------------


def _running(task_id, *nodes):
    return TaskInfo(task_id, TaskState.RUNNING, nodes)


def _pending(task_id, reason, start=None):
    return TaskInfo(task_id, TaskState.PENDING, (), reason, start)


def _wait_until(condition, timeout=60.0, interval=0.05):
    deadline = time.monotonic() + timeout
    while True:
        value = condition()
        if value:
            return value
        assert time.monotonic() < deadline, "timed out"
        time.sleep(interval)


# --- The interface -------------------------------------------------------------------------------


def test_the_interface_is_abstract():
    with pytest.raises(TypeError):
        ClusterManager()

    class Partial(ClusterManager):
        def observe(self):
            return Observation(0.0, True)

    with pytest.raises(TypeError):
        Partial()


def test_observation_helpers():
    observation = Observation(
        observed_at=1.0,
        alive=True,
        tasks=(
            _running("0", "n0"),
            _running("1", "n1", "n2"),
            _pending("2", "Resources", start=100.0),
            _pending("3", "JobArrayTaskLimit"),
            _pending("4", "JobArrayTaskLimit"),
            TaskInfo("5", TaskState.ENDING, ("n5",)),
        ),
        probes=(
            ProbeResult(2, 50.0, 1.0),
            ProbeResult(4, None, 1.0, "no"),
            ProbeResult(2, 60.0, 2.0),
        ),
    )
    assert [observation.count(state) for state in TaskState] == [3, 2, 1]
    assert observation.pending_reasons() == {"Resources": 1, "JobArrayTaskLimit": 2}
    assert observation.task_of("n2").task_id == "1"
    assert observation.task_of("n9") is None
    # The latest result for each node count.
    assert observation.probe(2).start_estimate == 60.0
    assert observation.probe(4).error == "no"
    assert observation.probe(8) is None


def test_requests_show_only_in_the_observation_in_order():
    now = [0.0]
    cm = InMemoryClusterManager(
        [_running("0", "n0"), _running("1", "n1"), _running("2", "n2"), _pending("3", "Priority")],
        capacity=4,
        clock=lambda: now[0],
    )
    # Release task 2: lower the capacity first, then end it.
    assert (cm.set_desired_capacity(2), cm.release(["n2"]), cm.probe([1, 2])) == (1, 2, 3)

    now[0] = 10.0
    observation = cm.observe()
    assert observation.applied_request == 3
    assert observation.capacity == 2
    assert observation.task_of("n2").state == TaskState.ENDING
    assert observation.probe(2) == ProbeResult(2, 130.0, 10.0)


def test_releasing_the_control_task_is_refused_in_the_observation():
    cm = InMemoryClusterManager([_running("0", "n0"), _running("1", "n1")], capacity=2)
    cm.release(["n1", "n0"])
    observation = cm.observe()
    assert "control processes" in observation.errors[0]
    assert observation.task_of("n1").state == TaskState.RUNNING


# --- The child's loop, in this process -------------------------------------------------------------


def _serve_in_thread(cm, report, report_interval=0.05, first_request=1):
    requests = queue.Queue()
    thread = threading.Thread(
        target=cmp.serve, args=(cm, requests, report, report_interval, first_request), daemon=True
    )
    thread.start()
    return requests, thread


def test_serve_applies_requests_in_order_and_reports_in_the_em_numbering():
    cm = two_running_tasks()
    reports = queue.Queue()
    requests, thread = _serve_in_thread(cm, reports.put, first_request=11)
    # The EM side numbers its requests from 11 (requests 1-10 went to an earlier child).
    requests.put(cmp._Request(11, "set_desired_capacity", (1,)))
    requests.put(cmp._Request(12, "release", (("n1",),)))
    requests.put(cmp._Request(13, "no_such_call", ()))

    errors = []
    observation = reports.get(timeout=5)
    while observation.applied_request < 13:
        errors += observation.errors
        observation = reports.get(timeout=5)
    errors += observation.errors
    assert observation.capacity == 1
    assert observation.task_of("n1").state == TaskState.ENDING
    assert any("no_such_call" in e for e in errors)

    requests.put(None)
    thread.join(5)
    assert not thread.is_alive()
    assert cm.started and cm.closed


def test_serve_stops_when_the_em_side_is_gone():
    cm = two_running_tasks()

    def report(observation):
        raise ConnectionRefusedError("no job-controller")

    _, thread = _serve_in_thread(cm, report)
    thread.join(5)
    assert not thread.is_alive()
    assert cm.closed


def test_request_numbers_skip_failed_calls():
    numbers = cmp._RequestNumbers(applied=10)
    numbers.add(1, 11)
    numbers.add(None, 12)  # the call raised
    numbers.add(2, 13)
    assert numbers.applied(0) == 10
    assert numbers.applied(1) == 12
    assert numbers.applied(2) == 13


# --- The child process (needs Unix domain sockets) -------------------------------------------------


@pytest.fixture
def child_path(monkeypatch):
    """Let the CM child import this module's fake CMs, as this process does."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))


def _process(factory, **kwargs):
    kwargs.setdefault("report_interval", 0.1)
    kwargs.setdefault("start_timeout", 30.0)
    kwargs.setdefault("restart_wait", (0.2, 1.0))
    return ClusterManagerProcess(factory, **kwargs)


def test_process_forwards_requests_and_reports(child_path):
    cm = _process(two_running_tasks)
    assert cm.observe().alive is False  # not started
    cm.start()
    try:
        first = _wait_until(lambda: cm.observe().alive and cm.observe())
        assert (first.capacity, first.count(TaskState.RUNNING)) == (2, 2)

        number = cm.set_desired_capacity(3)
        cm.release(["n1"])
        probe = cm.probe([4])
        assert (number, probe) == (1, 3)
        observation = _wait_until(lambda: (o := cm.observe()).applied_request >= 3 and o)
        assert observation.capacity == 3
        assert observation.task_of("n1").state == TaskState.ENDING
        assert observation.probe(4).nodes == 4
    finally:
        cm.close()
    assert cm._proc.returncode == 0  # it exited on its own when asked to stop
    assert not os.path.exists(cm._requests.socket_path)
    assert not os.path.exists(cm._reports.socket_path)


def test_requests_wait_for_a_new_child(child_path):
    cm = _process(two_running_tasks)
    cm.start()
    try:
        # Sent before the child's first report: held, then applied.
        cm.set_desired_capacity(1)
        observation = _wait_until(lambda: (o := cm.observe()).applied_request >= 1 and o)
        assert observation.capacity == 1
    finally:
        cm.close()


def test_process_is_restarted_after_it_exits(child_path):
    cm = _process(exiting)
    cm.start()
    try:
        _wait_until(lambda: cm.observe().alive)
        cm.set_desired_capacity(5)
        cm.release(["crash"])  # the child exits
        _wait_until(lambda: not cm.observe().alive)
        # Restarted; the last capacity is sent again, and the lost requests count as applied.
        observation = _wait_until(lambda: (o := cm.observe()).alive and o.capacity == 5 and o)
        assert cm.restarts == 1
        assert observation.applied_request >= 2
    finally:
        cm.close()


def test_hung_process_is_killed_and_restarted(child_path):
    cm = _process(hanging, stale_after=1.0)
    cm.start()
    try:
        first = cm._proc
        _wait_until(lambda: cm.observe().alive)
        # It reported once, then went silent: killed, then restarted.
        _wait_until(lambda: (cm.observe(), cm._proc is not first)[1])
        assert first.returncode is not None
        assert cm.restarts == 1
    finally:
        cm.close()


def test_requests_without_a_process_are_lost_but_numbered():
    cm = _process(two_running_tasks)
    assert cm.set_desired_capacity(2) == 1
    assert cm.probe([1]) == 2
    cm.close()


# --- The EM's use of the CM ------------------------------------------------------------------------


def _config():
    return ElasticityConfig.from_dict(
        {"replica_nodes": 1, "replicas": {"range": {"min": 1, "max": 2}}}
    )


def test_em_starts_checks_and_closes_the_cm():
    cm = two_running_tasks()
    rm = RendezvousManager(_config(), None)
    em = ElasticManager(rm.config, rm, cluster_manager=cm)
    em.start()
    try:
        assert cm.started
        _wait_until(lambda: em.last_observation is not None)
        assert em.last_observation.capacity == 2
        rm.round_opened(0, 60.0, 0.0)
        rm.round_sealed(
            0, RoundSeal(2, 1, 1, 1, ROUND_SEAL_DEADLINE, 60.0, 60.0), ["n0"], [("n1", None)]
        )
        _wait_until(lambda: em.last_sealed is not None)
    finally:
        em.stop()
    assert cm.closed


def test_em_survives_a_failing_cm():
    cm = MagicMock(spec=ClusterManager)
    cm.start.side_effect = RuntimeError("no scheduler")
    cm.observe.side_effect = RuntimeError("no scheduler")
    cm.close.side_effect = RuntimeError("no scheduler")
    rm = RendezvousManager(_config(), None)
    em = ElasticManager(rm.config, rm, cluster_manager=cm)
    em.start()
    try:
        rm.round_opened(0, 60.0, 0.0)
        rm.round_sealed(
            0, RoundSeal(2, 1, 1, 0, ROUND_SEAL_DEADLINE, 60.0, 60.0), ["n0"], standby=[]
        )
        # The recovery round starts at 1; the EM still raises it to 2.
        assert rm.round_opened(1, 30.0, 0.0) == 1
        _wait_until(lambda: rm.round_target(1) == 2)
        _wait_until(lambda: cm.observe.call_count >= 2)
    finally:
        em.stop()
    assert em.last_observation is None
