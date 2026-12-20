# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the RendezvousManager (RM) and ElasticManager (EM), without a rendezvous.

The rendezvous loop's calls to the RM are made here by hand; tests with a real round are in
test_barrier_elastic_rounds.py.
"""

import dataclasses
import time
from unittest.mock import MagicMock

import pytest

from nvidia_resiliency_ext.fault_tolerance.elasticity import (
    CapacityChanged,
    ClusterManager,
    ElasticityConfig,
    ElasticManager,
    Observation,
    ProbeResult,
    RendezvousManager,
    RoundSealed,
    RoundStarted,
    TaskInfo,
    TaskState,
)
from nvidia_resiliency_ext.fault_tolerance.elasticity.elastic_manager import (
    reachable_replicas,
    running_tasks_of,
    same_host,
)
from nvidia_resiliency_ext.fault_tolerance.rdzv_utils import (
    ROUND_SEAL_DEADLINE,
    ROUND_SEAL_TARGET_MET,
    RoundSeal,
)


def _config(hot=0, replicas=None):
    return ElasticityConfig.from_dict(
        {
            "replica_nodes": 2,
            "replicas": replicas or {"range": {"min": 1, "max": 3}},
            "spares": {"hot": hot},
            "wait": {"startup": 60, "recovery": 30},
        }
    )


def _rm(replacement_group_size=None, **config):
    messages = []
    rm = RendezvousManager(_config(**config), replacement_group_size, listener=messages.append)
    return rm, messages


def _seal(replicas, target=3, reason=ROUND_SEAL_DEADLINE):
    return RoundSeal(target, replicas, replicas * 2, 0, reason, 60.0, 60.5)


def _wait_until(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


# --- RM: targets -----------------------------------------------------------------------


def test_startup_round_aims_for_max_and_later_rounds_for_the_last_size():
    rm, messages = _rm()
    assert rm.round_opened(0, 60.0, 1000.0) == 3
    assert messages == [RoundStarted(0, 3, 60.0, 1000.0)]
    rm.round_sealed(0, _seal(2), active=[], standby=[])

    assert rm.round_opened(1, 30.0, 2000.0) == 2
    assert messages[-1] == RoundStarted(1, 2, 30.0, 2000.0)


def test_set_round_target_applies_at_the_next_check():
    rm, _ = _rm()
    rm.round_opened(0, 60.0, 0.0)
    result = rm.set_round_target(0, 1)
    assert not result.done()
    assert rm.round_target(0) == 1
    assert result.result(timeout=0) is True


@pytest.mark.parametrize(
    "round_id, target",
    [pytest.param(0, 4, id="not_an_allowed_size"), pytest.param(1, 2, id="not_the_open_round")],
)
def test_set_round_target_rejects(round_id, target):
    rm, _ = _rm()
    rm.round_opened(0, 60.0, 0.0)
    result = rm.set_round_target(round_id, target)
    assert rm.round_target(0) == 3
    assert result.result(timeout=0) is False


def test_requests_pending_at_the_seal_are_rejected():
    rm, _ = _rm()
    rm.round_opened(0, 60.0, 0.0)
    result = rm.set_round_target(0, 2)
    rm.round_sealed(0, _seal(3, reason=ROUND_SEAL_TARGET_MET), active=[], standby=[])
    assert result.result(timeout=0) is False


def test_requests_made_between_rounds_are_rejected_when_the_next_opens():
    rm, _ = _rm()
    rm.round_opened(0, 60.0, 0.0)
    rm.round_sealed(0, _seal(3), active=[], standby=[])
    late = rm.set_round_target(0, 2)
    early = rm.set_round_target(1, 2)
    rm.round_opened(1, 30.0, 0.0)
    assert late.result(timeout=0) is False
    assert early.result(timeout=0) is False
    assert rm.round_target(1) == 3


def test_not_implemented_requests_raise():
    rm, _ = _rm()
    with pytest.raises(NotImplementedError):
        rm.exclude_nodes(["a"])
    with pytest.raises(NotImplementedError):
        rm.include_nodes(["a"])
    with pytest.raises(NotImplementedError):
        rm.request_restart("grow", 3, exclude=["a"])


# --- RM: reports -----------------------------------------------------------------------


def test_capacity_is_posted_only_when_it_changes():
    rm, messages = _rm()
    rm.round_opened(0, 60.0, 0.0)
    for joined, feasible in [(1, 0), (1, 0), (2, 1), (2, 1), (5, 2)]:
        rm.capacity(0, joined, feasible)
    assert messages[1:] == [
        CapacityChanged(0, 1, 0),
        CapacityChanged(0, 2, 1),
        CapacityChanged(0, 5, 2),
    ]
    # A new round reports again, even with the same numbers.
    rm.round_opened(1, 30.0, 0.0)
    rm.capacity(1, 5, 2)
    assert messages[-1] == CapacityChanged(1, 5, 2)


@pytest.mark.parametrize(
    "hot, spares, surplus",
    [
        pytest.param(0, (), ("a1", "a2", "b1", "c1", "c2"), id="no_spares"),
        # b has one node of 2: it is skipped, the next complete task is the spare.
        pytest.param(1, ("a1", "a2"), ("b1", "c1", "c2"), id="one_spare"),
        pytest.param(2, ("a1", "a2", "c1", "c2"), ("b1",), id="incomplete_task_is_surplus"),
    ],
)
def test_round_sealed_splits_standby_by_task(hot, spares, surplus):
    rm, messages = _rm(replacement_group_size=2, hot=hot)
    rm.round_opened(0, 60.0, 0.0)
    standby = [("a1", "A"), ("a2", "A"), ("b1", "B"), ("c1", "C"), ("c2", "C")]
    rm.round_sealed(0, _seal(1), active=["x1", "x2"], standby=standby)
    assert messages[-1] == RoundSealed(
        0, 3, 1, ROUND_SEAL_DEADLINE, ("x1", "x2"), tuple(spares), tuple(surplus)
    )


def test_round_sealed_without_tasks_counts_each_node():
    rm, messages = _rm(hot=1)
    rm.round_opened(0, 60.0, 0.0)
    rm.round_sealed(0, _seal(1), active=["x1", "x2"], standby=[("s1", None), ("s2", None)])
    assert (messages[-1].spares, messages[-1].surplus) == (("s1",), ("s2",))


def test_a_failing_listener_does_not_stop_the_rm():
    def listener(message):
        raise RuntimeError("boom")

    rm = RendezvousManager(_config(), None, listener=listener)
    assert rm.round_opened(0, 60.0, 0.0) == 3


# --- EM --------------------------------------------------------------------------------


def test_em_keeps_the_size_before_a_failure_as_the_target():
    rm = RendezvousManager(_config(), None)
    em = ElasticManager(rm.config, rm)
    em.start()
    try:
        rm.round_opened(0, 60.0, 0.0)
        rm.round_sealed(0, _seal(1), active=["x1", "x2"], standby=[])
        _wait_until(lambda: em.last_sealed is not None)
        # The recovery round starts at the last size, 1, and the EM leaves it there.
        assert rm.round_opened(1, 30.0, 0.0) == 1
        _wait_until(lambda: em._open_round is not None)
        _settle()
        assert rm.round_target(1) == 1
    finally:
        em.stop()
    assert em.last_sealed.replicas == 1


def test_each_seal_starts_the_cooldown():
    clock = _Clock()
    rm = RendezvousManager(_config(), None)
    em = ElasticManager(rm.config, rm, clock=clock)
    em.start()
    try:
        assert em.in_cooldown()  # nothing trains yet
        rm.round_opened(0, 60.0, 0.0)
        rm.round_sealed(0, _seal(2), active=[], standby=[])
        _wait_until(lambda: em.generation_started_at == NOW)
        clock.now += 7199.0  # grow.cooldown is 7200 s by default
        assert em.in_cooldown()
        clock.now += 1.0
        assert not em.in_cooldown()
        # A restart ends the generation; the next seal starts the clock again.
        rm.round_opened(1, 30.0, 0.0)
        _wait_until(lambda: em.generation_started_at is None)
        assert em.in_cooldown()
        rm.round_sealed(1, _seal(2), active=[], standby=[])
        _wait_until(lambda: em.generation_started_at == clock.now)
        assert em.in_cooldown()
    finally:
        em.stop()


def test_em_records_capacity_and_seal():
    rm = RendezvousManager(_config(), None)
    em = ElasticManager(rm.config, rm)
    em.start()
    try:
        rm.round_opened(0, 60.0, 0.0)
        rm.capacity(0, 4, 2)
        rm.round_sealed(0, _seal(2), active=["x1", "x2", "x3", "x4"], standby=[])
        _wait_until(lambda: em.last_sealed is not None)
    finally:
        em.stop()
    assert em.last_capacity == CapacityChanged(0, 4, 2)
    assert em.last_sealed.active == ("x1", "x2", "x3", "x4")


def test_em_stop_detaches_from_the_rm():
    rm = RendezvousManager(_config(), None)
    em = ElasticManager(rm.config, rm)
    em.start()
    em.stop()
    rm.round_opened(0, 60.0, 0.0)  # nothing is posted to a stopped EM
    assert em._inbox.empty()
    with pytest.raises(RuntimeError):
        em.start()


# --- EM: does waiting for the target still help? (startup step 5) -----------------------
#
# Replicas of 2 nodes, 1 to 3 of them; one node per array task. Nodes n0 and n1 have joined, so the
# joined nodes fill 1 replica, and the round waits for 3 until its deadline, 600 s from NOW. The
# EM checks when the round opens, then every grow.check_interval (300 s by default).

NOW = 1_000_000.0
WAIT = 600.0
DEADLINE = NOW + WAIT
JOINED = [TaskInfo("0", TaskState.RUNNING, ("n0",)), TaskInfo("1", TaskState.RUNNING, ("n1",))]


def _pending(task_id, reason="Resources", start=None, blocked=False):
    return TaskInfo(task_id, TaskState.PENDING, (), reason, start, blocked)


def _qos_blocked(task_id):
    return _pending(task_id, "QOSMaxNodePerUserLimit", blocked=True)


def _observation(*tasks, alive=True, held=0):
    return Observation(NOW, alive, tasks=tuple(JOINED) + tasks, held_by_capacity=held)


def test_reachable_counts_joined_coming_and_startable_nodes():
    def reachable(*tasks, joined=2, target=3):
        return reachable_replicas(_config(), _observation(*tasks), joined, target, DEADLINE, 1)

    assert reachable() == 1
    # Pending tasks that may start by the deadline: waiting for resources, or no estimate.
    assert reachable(_pending("2"), _pending("3", start=DEADLINE - 1)) == 2
    assert reachable(*[_pending(str(i)) for i in range(2, 6)]) == 3  # never above the target
    # Blocked, or estimated after the deadline: they don't count.
    assert reachable(_qos_blocked("2"), _pending("3", start=DEADLINE + 1)) == 1
    # A running task whose node hasn't joined yet still comes.
    assert reachable(TaskInfo("2", TaskState.RUNNING, ("n2",)), _pending("3")) == 2
    # Ending tasks don't come back.
    assert reachable(TaskInfo("2", TaskState.ENDING, ("n2",)), _pending("3")) == 1
    # Below the smallest size: 0. One joined node, nothing else coming.
    assert reachable_replicas(_config(), Observation(NOW, True), 1, 3, DEADLINE, 1) == 0


class _Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


def _em_with_cm(observation):
    """An EM over a real RM and a CM that always reports ``observation``; round 0 open, with 2
    nodes (1 replica) joined. The EM's check at the round's start has run."""
    cm = MagicMock(spec=ClusterManager)
    cm.observe.return_value = observation
    clock = _Clock()
    rm = RendezvousManager(_config(), replacement_group_size=1)
    em = ElasticManager(rm.config, rm, cluster_manager=cm, clock=clock)
    em.start()
    rm.round_opened(0, WAIT, DEADLINE)
    rm.capacity(0, 2, 1)
    _wait_until(lambda: em.last_capacity is not None)
    time.sleep(0.1)  # the loop's check after the message has run
    return em, rm, clock


def _target_after_next_check(em, rm, clock, seconds=60.0):
    clock.now += seconds
    # The EM checks within one loop pass (0.5 s); its request applies at the RM's next check.
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        target = rm.round_target(0)
        if target != 3:
            return target
        time.sleep(0.05)
    return rm.round_target(0)


@pytest.mark.parametrize(
    ("missing", "target"),
    [
        pytest.param([_qos_blocked(str(i)) for i in range(2, 6)], 1, id="blocked_by_a_limit"),
        pytest.param([_pending(str(i), start=DEADLINE + 60) for i in (2, 3)], 1, id="too_late"),
        pytest.param([_pending("2"), _qos_blocked("3"), _qos_blocked("4")], 1, id="one_short"),
        pytest.param([_pending("2"), _pending("3"), _qos_blocked("4")], 2, id="one_replica_more"),
        pytest.param([_pending("2"), _pending("3"), _pending("4"), _pending("5")], 3, id="all"),
    ],
)
def test_em_lowers_the_target_to_what_can_still_join(missing, target):
    em, rm, clock = _em_with_cm(_observation(*missing))
    try:
        # Nothing changes before the next check, grow.check_interval (300 s by default) later.
        assert _target_after_next_check(em, rm, clock, seconds=0.0) == 3
        assert _target_after_next_check(em, rm, clock, seconds=300.0) == target
    finally:
        em.stop()


@pytest.mark.parametrize(
    "observation",
    [
        pytest.param(_observation(_qos_blocked("2"), alive=False), id="cm_not_alive"),
        pytest.param(None, id="no_cm"),
    ],
)
def test_em_keeps_the_target_without_a_live_cm(observation):
    if observation is None:
        clock = _Clock()
        rm = RendezvousManager(_config(), replacement_group_size=1)
        em = ElasticManager(rm.config, rm, clock=clock)
        em.start()
        rm.round_opened(0, WAIT, DEADLINE)
        rm.capacity(0, 2, 1)
        _wait_until(lambda: em.last_capacity is not None)
    else:
        em, rm, clock = _em_with_cm(observation)
    try:
        assert _target_after_next_check(em, rm, clock, seconds=300.0) == 3
    finally:
        em.stop()


def test_em_keeps_the_target_below_the_smallest_size_and_after_the_deadline():
    em, rm, clock = _em_with_cm(_observation(_qos_blocked("2")))
    try:
        rm.capacity(0, 1, 0)  # a node left: below the smallest size, the round waits on
        _wait_until(lambda: em.last_capacity.feasible == 0)
        assert _target_after_next_check(em, rm, clock, seconds=300.0) == 3
        rm.capacity(0, 2, 1)
        _wait_until(lambda: em.last_capacity.feasible == 1)
        # 600 s on, at the deadline: the RM seals at 1 replica on its own; the EM doesn't step in.
        assert _target_after_next_check(em, rm, clock, seconds=300.0) == 3
    finally:
        em.stop()


# --- EM: the surplus nodes after a seal (startup step 8) ---------------------------------------
#
# Replicas of 2 nodes, 1 to 3 of them; one node per array task, task i on Slurm node "n<i>". The
# rendezvous knows the nodes by their full names, "n<i>.cluster". The control processes (and the
# EM) run on n0. grow.acquire_window is 600 s by default.


def _addr(i):
    return f"n{i}.cluster"


def _running(*indices):
    return tuple(TaskInfo(str(i), TaskState.RUNNING, (f"n{i}",)) for i in indices)


def _sealed(replicas, active, spares=(), surplus=(), round_id=0):
    return RoundSealed(
        round=round_id,
        target=3,
        replicas=replicas,
        reason=ROUND_SEAL_DEADLINE,
        active=tuple(_addr(i) for i in active),
        spares=tuple(_addr(i) for i in spares),
        surplus=tuple(_addr(i) for i in surplus),
    )


class _FakeCM:
    """A CM whose observation the test sets; requests are recorded by a MagicMock."""

    def __init__(self, observation):
        self.observation = observation
        self.calls = MagicMock(spec=ClusterManager)
        self.calls.probe.return_value = 5

    def observe(self):
        return self.observation

    def __getattr__(self, name):
        return getattr(self.calls, name)


def _em_after_seal(observation, sealed, hot=0):
    cm = _FakeCM(observation)
    clock = _Clock()
    rm = RendezvousManager(_config(hot=hot), replacement_group_size=1)
    em = ElasticManager(rm.config, rm, cluster_manager=cm, clock=clock, control_host="n0")
    em.start()
    em.post(sealed)
    _wait_until(lambda: em.last_sealed is not None)
    return em, cm, clock


def _settle():
    time.sleep(0.7)  # more than one pass of the EM's loop


def _released(cm):
    """The (capacity, released nodes) the EM asked for, checking capacity came first."""
    requests = ("set_desired_capacity", "release")
    names = [call[0] for call in cm.calls.mock_calls if call[0] in requests]
    assert names == ["set_desired_capacity", "release"]
    return cm.calls.set_desired_capacity.call_args[0][0], sorted(cm.calls.release.call_args[0][0])


def test_same_host_and_running_tasks_of():
    assert same_host("n1", "n1") and same_host("n1", "n1.cluster")
    assert same_host("n1.cluster", "n1") and not same_host("n1", "n10.cluster")
    observation = Observation(NOW, True, tasks=_running(1, 2) + (_pending("3"),))
    tasks, unknown = running_tasks_of(observation, [_addr(1), _addr(2), _addr(3), "10.0.0.9"])
    assert sorted(tasks) == ["1", "2"]
    assert unknown == [_addr(3), "10.0.0.9"]


def test_surplus_at_the_largest_size_is_released_at_once():
    observation = Observation(NOW, True, capacity=8, tasks=_running(*range(8)))
    em, cm, _ = _em_after_seal(observation, _sealed(3, range(6), spares=[6], surplus=[7]), hot=1)
    try:
        _wait_until(lambda: cm.calls.release.called)
        assert _released(cm) == (7, ["n7"])
        cm.calls.probe.assert_not_called()
    finally:
        em.stop()


def test_surplus_is_released_when_the_probe_says_the_rest_comes_too_late():
    # 1 replica trains (n0, n1); n2 is surplus; 2 replicas need 1 more node.
    observation = Observation(NOW, True, capacity=4, tasks=_running(0, 1, 2))
    em, cm, _ = _em_after_seal(observation, _sealed(1, [0, 1], surplus=[2]))
    try:
        _wait_until(lambda: cm.calls.probe.called)
        assert cm.calls.probe.call_args[0][0] == [1]
        _settle()
        cm.calls.release.assert_not_called()  # the probe hasn't run yet
        cm.observation = Observation(
            NOW,
            True,
            applied_request=5,
            capacity=4,
            tasks=_running(0, 1, 2),
            probes=(ProbeResult(1, NOW + 3600, NOW),),
        )
        _wait_until(lambda: cm.calls.release.called)
        assert _released(cm) == (2, ["n2"])
    finally:
        em.stop()


@pytest.mark.parametrize(
    "probe",
    [ProbeResult(1, None, NOW), ProbeResult(1, None, NOW, error="sbatch: error")],
    ids=["no_estimate", "error"],
)
def test_surplus_is_released_without_a_probe_estimate(probe):
    observation = Observation(NOW, True, capacity=4, tasks=_running(0, 1, 2))
    em, cm, _ = _em_after_seal(observation, _sealed(1, [0, 1], surplus=[2]))
    try:
        _wait_until(lambda: cm.calls.probe.called)
        cm.observation = Observation(
            NOW, True, applied_request=5, capacity=4, tasks=_running(0, 1, 2), probes=(probe,)
        )
        _wait_until(lambda: cm.calls.release.called)
        assert _released(cm) == (2, ["n2"])
    finally:
        em.stop()


def test_surplus_is_released_without_a_probe_when_the_capacity_is_full():
    # The capacity (3 tasks) is full: the missing task can't start unless the EM raises it, which
    # is a grow. Free nodes in the cluster don't help.
    observation = Observation(
        NOW,
        True,
        applied_request=5,
        capacity=3,
        tasks=_running(0, 1, 2),
        probes=(ProbeResult(1, NOW + 60, NOW),),
    )
    em, cm, _ = _em_after_seal(observation, _sealed(1, [0, 1], surplus=[2]))
    try:
        _wait_until(lambda: cm.calls.release.called)
        assert _released(cm) == (2, ["n2"])
        cm.calls.probe.assert_not_called()
    finally:
        em.stop()


def test_surplus_is_kept_while_the_rest_is_likely_then_released():
    observation = Observation(
        NOW,
        True,
        applied_request=5,
        capacity=4,
        tasks=_running(0, 1, 2),
        probes=(ProbeResult(1, NOW + 60, NOW),),
    )
    em, cm, clock = _em_after_seal(observation, _sealed(1, [0, 1], surplus=[2]))
    try:
        _wait_until(lambda: cm.calls.probe.called)
        _settle()
        cm.calls.release.assert_not_called()
        cm.calls.set_desired_capacity.assert_not_called()
        clock.now += 600.0  # grow.acquire_window, and no larger round started
        _wait_until(lambda: cm.calls.release.called)
        assert _released(cm) == (2, ["n2"])
    finally:
        em.stop()


@pytest.mark.parametrize(
    "starting",
    [
        pytest.param(_running(3), id="running_not_joined_yet"),
        pytest.param((_pending("3", start=NOW + 100),), id="pending_with_an_estimate"),
    ],
)
def test_surplus_is_kept_without_a_probe_when_the_rest_is_starting(starting):
    observation = Observation(NOW, True, capacity=4, tasks=_running(0, 1, 2) + starting)
    em, cm, _ = _em_after_seal(observation, _sealed(1, [0, 1], surplus=[2]))
    try:
        _settle()
        cm.calls.probe.assert_not_called()
        cm.calls.release.assert_not_called()
    finally:
        em.stop()


def test_a_new_round_drops_the_kept_surplus():
    observation = Observation(NOW, True, capacity=4, tasks=_running(0, 1, 2, 3))
    em, cm, clock = _em_after_seal(observation, _sealed(1, [0, 1], surplus=[2]))
    try:
        _settle()
        em.post(RoundStarted(1, 1, 30.0, NOW + 630.0))
        clock.now += 600.0
        _settle()
        cm.calls.release.assert_not_called()
    finally:
        em.stop()


def test_the_control_task_and_unknown_nodes_are_never_released():
    # At the largest size; the surplus holds n0 (the control task), n7, and a node Slurm doesn't
    # list as running.
    observation = Observation(NOW, True, capacity=9, tasks=_running(*range(1, 8)) + _running(0))
    sealed = _sealed(3, range(1, 7), surplus=[0, 7])
    sealed = dataclasses.replace(sealed, surplus=sealed.surplus + ("n9.cluster",))
    em, cm, _ = _em_after_seal(observation, sealed)
    try:
        _wait_until(lambda: cm.calls.release.called)
        assert _released(cm) == (7, ["n7"])
    finally:
        em.stop()


def test_surplus_waits_for_a_live_cm():
    observation = Observation(NOW, False, capacity=8, tasks=_running(*range(8)))
    em, cm, _ = _em_after_seal(observation, _sealed(3, range(6), surplus=[6, 7]))
    try:
        _settle()
        cm.calls.release.assert_not_called()
        cm.observation = Observation(NOW, True, capacity=8, tasks=_running(*range(8)))
        _wait_until(lambda: cm.calls.release.called)
        assert _released(cm) == (6, ["n6", "n7"])
    finally:
        em.stop()


# --- EM: tasks that start after the seal ---------------------------------------------------------
#
# Round 0 sealed at 1 replica on tasks 0 and 1, with no surplus. Task 4 then starts (e.g. a cold spare
# after the round sealed smaller): it runs outside the round, so the EM releases it once it has
# done so for LATE_TASK_GRACE (60 s).


def test_a_task_that_starts_after_the_seal_is_released():
    observation = Observation(NOW, True, capacity=3, tasks=_running(0, 1, 4))
    em, cm, clock = _em_after_seal(observation, _sealed(1, [0, 1]))
    try:
        _settle()
        cm.calls.release.assert_not_called()  # its launcher may not have joined yet
        clock.now += 60.0
        _wait_until(lambda: cm.calls.release.called)
        assert _released(cm) == (2, ["n4"])
        # It still runs until the helper ends it; it isn't released twice.
        _settle()
        assert cm.calls.release.call_count == 1
    finally:
        em.stop()


def test_tasks_that_start_after_the_seal_fill_missing_hot_spares():
    # spares.hot is 1, and the round sealed without a spare: task 4 becomes it; task 5 is released.
    observation = Observation(NOW, True, capacity=4, tasks=_running(0, 1, 4, 5))
    em, cm, clock = _em_after_seal(observation, _sealed(1, [0, 1]), hot=1)
    try:
        clock.now += 60.0
        _wait_until(lambda: cm.calls.release.called)
        assert _released(cm) == (3, ["n5"])
    finally:
        em.stop()


def test_the_control_task_is_not_a_late_task():
    # The control processes' task (n0) runs outside the round.
    observation = Observation(NOW, True, capacity=3, tasks=_running(0, 1, 2))
    em, cm, clock = _em_after_seal(observation, _sealed(1, [1, 2]))
    try:
        clock.now += 60.0
        _settle()
        cm.calls.release.assert_not_called()
    finally:
        em.stop()


def test_late_tasks_wait_while_the_surplus_is_kept():
    # Surplus n2 is kept: a probe says the 2nd replica's last node comes soon. Task 4, which
    # started after the seal, may be that node, so it isn't released before the surplus.
    observation = Observation(
        NOW,
        True,
        applied_request=5,
        capacity=5,
        tasks=_running(0, 1, 2, 4),
        probes=(ProbeResult(1, NOW + 60, NOW),),
    )
    em, cm, clock = _em_after_seal(observation, _sealed(1, [0, 1], surplus=[2]))
    try:
        clock.now += 60.0
        _settle()
        cm.calls.release.assert_not_called()
    finally:
        em.stop()
