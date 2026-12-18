# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the RendezvousManager (RM) and ElasticManager (EM), without a rendezvous.

The rendezvous loop's calls to the RM are made here by hand; tests with a real round are in
test_barrier_elastic_rounds.py.
"""

import time

import pytest

from nvidia_resiliency_ext.fault_tolerance.elasticity import (
    CapacityChanged,
    ElasticityConfig,
    ElasticManager,
    RendezvousManager,
    RoundSealed,
    RoundStarted,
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


def test_em_sets_max_when_a_round_starts_below_it():
    rm = RendezvousManager(_config(), None)
    em = ElasticManager(rm.config, rm)
    em.start()
    try:
        rm.round_opened(0, 60.0, 0.0)
        rm.round_sealed(0, _seal(1), active=["x1", "x2"], standby=[])
        _wait_until(lambda: em.last_sealed is not None)
        # The recovery round starts at the last size, 1; the EM asks for max, 3.
        assert rm.round_opened(1, 30.0, 0.0) == 1
        _wait_until(lambda: rm.round_target(1) == 3)
    finally:
        em.stop()
    assert em.last_sealed.replicas == 1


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
