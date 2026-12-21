# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for elastic rendezvous rounds: sealing at an allowed number of replicas.

The store host seals a round at its target, held by the RendezvousManager (RM), as soon as
the joined nodes fill it, or, once the round's wait has passed, at the largest allowed size
they fill. These tests drive _host_close_round on a seeded in-process store, and check what
the RM reports to the ElasticManager (EM).
"""

import time
from unittest.mock import patch

import pytest
from torch.distributed import HashStore
from torch.distributed.elastic.rendezvous.api import RendezvousGracefulExitError

from nvidia_resiliency_ext.fault_tolerance import (
    ft_rendezvous_barrier as ft_rendezvous_barrier_module,
)
from nvidia_resiliency_ext.fault_tolerance.elasticity import (
    CapacityChanged,
    ElasticityConfig,
    ElasticManager,
    RendezvousManager,
    RoundSealed,
    RoundStarted,
)
from nvidia_resiliency_ext.fault_tolerance.ft_rendezvous_barrier import (
    GroupRankStatus,
    RendezvousTimeoutError,
    _NodeDesc,
    _NodeDescGenerator,
    _RendezvousBarrierState,
)
from nvidia_resiliency_ext.fault_tolerance.rdzv_utils import (
    ROUND_SEAL_DEADLINE,
    ROUND_SEAL_TARGET_MET,
    RoundSeal,
    encode_round_seal,
    parse_round_seal,
    round_seal_key,
)

JOIN_TIMEOUT_SECS = 2.0
CONTROL_NODE = _NodeDesc("control", 10, 0)


def _config(replica_nodes=2, replicas=None, startup=1.0, recovery=1.0, hot=0):
    return ElasticityConfig.from_dict(
        {
            "replica_nodes": replica_nodes,
            "replicas": replicas or {"range": {"min": 1, "max": 2}},
            "spares": {"hot": hot},
            "wait": {"startup": startup, "recovery": recovery},
        }
    )


def _rm(replacement_group_size=None, **config):
    """An RM whose messages are collected in rm.messages."""
    rm = RendezvousManager(_config(**config), replacement_group_size)
    rm.messages = []
    rm.set_listener(rm.messages.append)
    return rm


def _make_state(rm, segment=None, replacement_group_size=None, run_id="elastic"):
    state = _RendezvousBarrierState(
        store=HashStore(),
        run_id=run_id,
        is_store_host=True,
        join_timeout_seconds=JOIN_TIMEOUT_SECS,
        segment=segment,
        replacement_group_size=replacement_group_size,
        rendezvous_manager=rm,
    )
    # Check the snapshot on every pass instead of once a second.
    state._compute_step2_poll_interval = lambda min_nodes, segment_check_interval: 0.0
    return state


def _node(i, domain="none", group=None):
    """Participant i: a distinct address and infra rank, in a domain and replacement group."""
    return (_NodeDesc(f"node{i}", 100 + i, 0), i, domain, group)


def _seed(state, participants):
    """Join the participants to the state's current round, as Step 1 would."""
    for slot, (node_desc, infra_rank, domain_id, group) in enumerate(participants, start=1):
        state.store.add(state.join_count_key, 1)
        state.store.set(
            f"{state.prefix}:slot_{slot}",
            state._pack_participant_value(node_desc, infra_rank, domain_id, state._round, group),
        )


def _close(state, min_nodes, max_nodes):
    state._rendezvous_start_time = time.monotonic()
    state._host_close_round(CONTROL_NODE, min_nodes, max_nodes, segment_check_interval=0.0)


def _rank_fields(state, slot):
    """(rank, total, round, world) written to a slot's rank key."""
    return state._unpack_rank_fields(state.store.get(f"{state.prefix}:slot_{slot}_rank"))


def _seal(state):
    return parse_round_seal(state.store.get(round_seal_key(state.run_id, state._round)))


def _of_type(messages, message_type):
    return [m for m in messages if isinstance(m, message_type)]


# --- Sealing ---------------------------------------------------------------------------


def test_seals_at_target_as_soon_as_it_is_met():
    """2 replicas of 2 nodes plus a spare: seals at 2 replicas well before the wait."""
    state = _make_state(_rm(startup=1.5))
    _seed(state, [_node(i) for i in range(5)])

    start = time.monotonic()
    _close(state, min_nodes=2, max_nodes=5)

    assert time.monotonic() - start < 1.0
    seal = _seal(state)
    assert seal.reason == ROUND_SEAL_TARGET_MET
    assert (seal.target_replicas, seal.replicas) == (2, 2)
    assert (seal.active_nodes, seal.standby_nodes) == (4, 1)
    assert seal.wait_seconds == 1.5
    assert state._last_round_seal == seal
    # Every rank value carries the world size; ranks 0-3 train, the spare is standby.
    fields = [_rank_fields(state, slot) for slot in range(1, 6)]
    assert sorted(rank for rank, _, _, _ in fields) == [0, 1, 2, 3, 4]
    assert {world for _, _, _, world in fields} == {4}
    assert state.store.get(state.round_done_key) == b"1"


def test_seals_smaller_when_the_wait_passes():
    """3 nodes fill only 1 replica of 2 nodes: seals at 1 replica after the wait."""
    state = _make_state(_rm(startup=0.3))
    _seed(state, [_node(i) for i in range(3)])

    _close(state, min_nodes=2, max_nodes=5)

    seal = _seal(state)
    assert seal.reason == ROUND_SEAL_DEADLINE
    assert (seal.target_replicas, seal.replicas) == (2, 1)
    assert (seal.active_nodes, seal.standby_nodes) == (2, 1)
    assert seal.sealed_after_seconds >= 0.3
    assert {_rank_fields(state, slot)[3] for slot in range(1, 4)} == {2}


def test_seals_at_the_largest_allowed_size_not_the_largest_fillable():
    """Allowed sizes 1 and 3, target 3: nodes for 2 replicas seal at 1, the largest allowed."""
    state = _make_state(_rm(replicas={"list": [1, 3]}, startup=0.2))
    _seed(state, [_node(i) for i in range(5)])  # 2 replicas of 2 nodes, plus one

    _close(state, min_nodes=2, max_nodes=6)

    seal = _seal(state)
    assert (seal.reason, seal.target_replicas, seal.replicas) == (ROUND_SEAL_DEADLINE, 3, 1)
    assert (seal.active_nodes, seal.standby_nodes) == (2, 3)


def test_recovery_rounds_use_the_recovery_wait():
    """Rounds after round 0 wait wait.recovery, not wait.startup."""
    state = _make_state(_rm(startup=1.9, recovery=0.2))
    state._round = 1
    _seed(state, [_node(i) for i in range(3)])

    start = time.monotonic()
    _close(state, min_nodes=2, max_nodes=5)

    assert time.monotonic() - start < 1.5
    seal = _seal(state)
    assert (seal.reason, seal.replicas, seal.wait_seconds) == (ROUND_SEAL_DEADLINE, 1, 0.2)


def test_waits_until_join_timeout_below_min_replicas():
    """No allowed size fits after the wait: no seal, the join timeout ends the round."""
    rm = _rm(replicas={"range": {"min": 2, "max": 2}}, startup=0.1)
    state = _make_state(rm, replacement_group_size=2)
    # 4 nodes joined, but only group A is complete: 1 replica, below the minimum 2.
    _seed(state, [_node(0, group="A"), _node(1, group="A"), _node(2, group="B"), _node(3)])

    with pytest.raises(RendezvousTimeoutError):
        _close(state, min_nodes=4, max_nodes=4)

    assert state.store.get(state.round_done_key) == b"0"
    assert not state.store.check([round_seal_key(state.run_id, state._round)])
    # All 4 nodes are present, but they fill no allowed size.
    assert _of_type(rm.messages, CapacityChanged)[-1] == CapacityChanged(0, 4, 0)
    assert not _of_type(rm.messages, RoundSealed)


def test_incomplete_segments_do_not_count():
    """Segments of 2: domain x has 2 nodes, y and z one each. Only 1 replica is fillable."""
    state = _make_state(_rm(startup=0.2), segment=2)
    _seed(state, [_node(0, "x"), _node(1, "x"), _node(2, "y"), _node(3, "z")])

    _close(state, min_nodes=2, max_nodes=4)

    seal = _seal(state)
    assert (seal.reason, seal.replicas, seal.active_nodes) == (ROUND_SEAL_DEADLINE, 1, 2)
    ranks = {slot: _rank_fields(state, slot)[0] for slot in range(1, 5)}
    assert sorted([ranks[1], ranks[2]]) == [0, 1]  # the complete segment trains
    assert ranks[3] >= 2 and ranks[4] >= 2


def test_incomplete_replacement_groups_do_not_count():
    """Groups of 2: only A is complete, so B and C are standby and 1 replica trains."""
    state = _make_state(_rm(startup=0.2), replacement_group_size=2)
    _seed(state, [_node(i, group="AABC"[i]) for i in range(4)])

    _close(state, min_nodes=2, max_nodes=4)

    seal = _seal(state)
    assert (seal.replicas, seal.active_nodes, seal.standby_nodes) == (1, 2, 2)
    assert sorted([_rank_fields(state, 1)[0], _rank_fields(state, 2)[0]]) == [0, 1]


def test_unhealthy_replacement_group_does_not_count():
    """A group marked unhealthy is left out: its nodes can't fill the target."""
    state = _make_state(_rm(startup=0.2), replacement_group_size=2)
    _seed(state, [_node(i, group="AABB"[i]) for i in range(4)])
    state._mark_replacement_group_unhealthy("B")

    _close(state, min_nodes=2, max_nodes=4)

    seal = _seal(state)
    assert (seal.reason, seal.replicas) == (ROUND_SEAL_DEADLINE, 1)
    # B's slots were never ranked.
    assert not state.store.check([f"{state.prefix}:slot_3_rank"])


def test_without_elastic_rounds_train_min_nodes_and_write_no_seal():
    """The fixed-size path: min_nodes trains at once, no seal key, world = min_nodes."""
    state = _make_state(None)
    _seed(state, [_node(i) for i in range(3)])

    _close(state, min_nodes=2, max_nodes=3)

    assert state.store.get(state.round_done_key) == b"1"
    assert not state.store.check([round_seal_key(state.run_id, state._round)])
    assert state._last_round_seal is None
    assert {_rank_fields(state, slot)[3] for slot in range(1, 4)} == {2}


# --- What the RM reports, and the EM's target ------------------------------------------


def test_rm_reports_the_round_start_capacity_and_seal():
    """Target 3, 5 nodes in tasks of 2 (T0 T0 T1 T1 T2): seals at 2 after the wait. T2 has
    one node only, so it is surplus, not a hot spare."""
    rm = _rm(replacement_group_size=2, replicas={"range": {"min": 1, "max": 3}}, startup=0.3, hot=1)
    state = _make_state(rm, replacement_group_size=2)
    groups = ["T0", "T0", "T1", "T1", "T2"]
    _seed(state, [_node(i, group=groups[i]) for i in range(5)])

    before = time.time()
    _close(state, min_nodes=2, max_nodes=6)

    started, capacity, sealed = rm.messages
    assert (started.round, started.target, started.wait_seconds) == (0, 3, 0.3)
    # Wall-clock time of the barrier's own deadline, which has passed.
    assert before + 0.25 < started.deadline <= time.time()
    # 5 nodes present, 2 complete tasks: 2 replicas fillable.
    assert capacity == CapacityChanged(0, 5, 2)
    assert (sealed.round, sealed.target, sealed.replicas, sealed.reason) == (
        0,
        3,
        2,
        ROUND_SEAL_DEADLINE,
    )
    assert sorted(sealed.active) == ["node0", "node1", "node2", "node3"]
    assert (sealed.spares, sealed.surplus) == ((), ("node4",))


def test_rm_splits_standby_into_hot_spares_and_surplus():
    """1 replica trains; the other complete task is the hot spare, T1's lone node surplus."""
    rm = _rm(replacement_group_size=2, replicas={"range": {"min": 1, "max": 1}}, hot=1)
    state = _make_state(rm, replacement_group_size=2)
    groups = ["T0", "T0", "T1", "T2", "T2"]  # T1 has one node only
    _seed(state, [_node(i, group=groups[i]) for i in range(5)])

    _close(state, min_nodes=2, max_nodes=6)

    (sealed,) = _of_type(rm.messages, RoundSealed)
    assert (sealed.replicas, sealed.reason) == (1, ROUND_SEAL_TARGET_MET)
    active = set(sealed.active)
    assert active in ({"node0", "node1"}, {"node3", "node4"})
    spare_task = {"node3", "node4"} if active == {"node0", "node1"} else {"node0", "node1"}
    assert set(sealed.spares) == spare_task
    assert sealed.surplus == ("node2",)


def test_target_set_during_the_round_is_used():
    """Target 3 by default; the EM lowers it to 2 as the round starts, so 4 nodes seal at
    once (target_met) instead of after the wait."""
    rm = _rm(replicas={"range": {"min": 1, "max": 3}}, startup=1.5)
    results = []

    def on_message(message):
        rm.messages.append(message)
        if isinstance(message, RoundStarted):
            results.append(rm.set_round_target(message.round, 2))

    rm.set_listener(on_message)
    state = _make_state(rm)
    _seed(state, [_node(i) for i in range(4)])

    start = time.monotonic()
    _close(state, min_nodes=2, max_nodes=6)

    assert time.monotonic() - start < 1.0
    seal = _seal(state)
    assert (seal.reason, seal.target_replicas, seal.replicas) == (ROUND_SEAL_TARGET_MET, 2, 2)
    assert results[0].result(timeout=0) is True


def test_elastic_manager_target_2_sealed_at_1():
    """The basic elastic case, with the EM thread: target max=2, 3 nodes, seals at 1."""
    rm = RendezvousManager(_config(startup=0.3), None)
    em = ElasticManager(rm.config, rm)
    state = _make_state(rm)
    _seed(state, [_node(i) for i in range(3)])
    em.start()
    try:
        _close(state, min_nodes=2, max_nodes=5)
        deadline = time.monotonic() + 2.0
        while em.last_sealed is None and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        em.stop()

    sealed = em.last_sealed
    assert (sealed.target, sealed.replicas, sealed.reason) == (2, 1, ROUND_SEAL_DEADLINE)
    assert len(sealed.active) == 2 and len(sealed.surplus) == 1
    assert em.last_capacity == CapacityChanged(0, 3, 1)


# --- Restarts requested by the EM ----------------------------------------------------------


def _sealed_at_1_of_3():
    """Round 0 sealed at 1 replica (of 1 to 3), on 3 nodes; the host waits between rounds."""
    rm = _rm(replicas={"range": {"min": 1, "max": 3}}, startup=0.2, recovery=1.5)
    state = _make_state(rm)
    _seed(state, [_node(i) for i in range(3)])
    _close(state, min_nodes=2, max_nodes=8)
    assert _seal(state).replicas == 1
    return rm, state


@pytest.mark.parametrize("synced", [False, True], ids=["round_closed", "scan_advanced"])
def test_requested_restart_opens_the_next_round_with_its_target(synced):
    """A grow: the host opens round 1 from its wait between rounds, and round 1 aims for the
    requested size; the nodes that arrived during training fill it, so it seals at once."""
    rm, state = _sealed_at_1_of_3()
    if synced:
        state._sync_from_per_round_state()  # _round is 1 before the round opens
        assert state._round == 1 and not state.store.check([state.round_done_key])
    result = rm.request_restart("grow", 3)

    state._wait_for_rendezvous_open(CONTROL_NODE)

    assert state._round == 1 and state.store.get(state.round_done_key) == b"0"
    _seed(state, [_node(i) for i in range(6)])
    start = time.monotonic()
    _close(state, min_nodes=2, max_nodes=8)
    assert time.monotonic() - start < 1.0
    seal = _seal(state)
    assert (seal.reason, seal.target_replicas, seal.replicas) == (ROUND_SEAL_TARGET_MET, 3, 3)
    assert result.result(timeout=0) is True
    started = _of_type(rm.messages, RoundStarted)[-1]
    assert (started.round, started.target) == (1, 3)


def test_a_failure_round_opened_first_rejects_the_restart():
    """A launcher opened round 1 after a failure before the host took the request: the round
    keeps the failure round's target, the size before the failure."""
    rm, state = _sealed_at_1_of_3()
    state.open_rendezvous()  # as a launcher does after a failure
    result = rm.request_restart("grow", 3)
    state._sync_from_per_round_state()

    state._wait_for_rendezvous_open(CONTROL_NODE)

    assert result.result(timeout=0) is False
    assert rm.round_opened(1, 1.5, 0.0) == 1


# --- Participants ----------------------------------------------------------------------


def test_wait_for_round_done_reads_the_world_size():
    state = _make_state(None)
    rank_key = f"{state.prefix}:slot_1_rank"
    state.store.set(state.round_done_key, b"1")
    state._rendezvous_start_time = time.monotonic()

    state.store.set(rank_key, state._pack_rank_value(3, 5, state._round, world_size=4))
    assert state._wait_for_round_done(CONTROL_NODE, rank_key) == (3, 5)
    assert state.active_world_size == 4

    # A value from an older store host has no world size.
    state.store.set(rank_key, state._pack_rank_value(1, 5, state._round))
    assert state._wait_for_round_done(CONTROL_NODE, rank_key) == (1, 5)
    assert state.active_world_size is None


@pytest.mark.parametrize(
    "world_size, rank, active",
    [
        pytest.param(4, 3, True, id="below_sealed_size"),
        pytest.param(2, 3, False, id="above_sealed_size"),
        pytest.param(None, 1, True, id="no_world_size_below_min_nodes"),
        pytest.param(None, 2, False, id="no_world_size_at_min_nodes"),
    ],
)
def test_perform_rendezvous_active_below_the_world_size(world_size, rank, active):
    """A rank is active below the round's world size, or below min_nodes without one."""
    state = _RendezvousBarrierState(HashStore(), "elastic_participant", False)

    def wait_for_round_done(node_desc, rank_key):
        state._active_world_size = world_size
        return rank, 5

    with (
        patch.object(
            state, "_wait_for_rendezvous_open", side_effect=[None, RendezvousGracefulExitError()]
        ),
        patch.object(state, "_wait_for_round_done", side_effect=wait_for_round_done),
        patch.object(state, "_round_fenced_compare_set"),
        patch.object(ft_rendezvous_barrier_module, "get_infrastructure_rank", return_value=0),
    ):
        if active:
            assert state.perform_rendezvous(_NodeDescGenerator().generate(), 2, 5) == (rank, 5)
        else:
            with pytest.raises(RendezvousGracefulExitError):
                state.perform_rendezvous(_NodeDescGenerator().generate(), 2, 5)


def test_unassigned_rank_value_carries_no_world_size():
    value = _RendezvousBarrierState._pack_rank_value(GroupRankStatus.UNASSIGNED.value, 0, 7)
    assert _RendezvousBarrierState._unpack_rank_fields(value) == (
        GroupRankStatus.UNASSIGNED.value,
        0,
        7,
        None,
    )


def test_round_seal_round_trips():
    seal = RoundSeal(3, 2, 32, 17, ROUND_SEAL_DEADLINE, 300.0, 300.5)
    assert parse_round_seal(encode_round_seal(seal)) == seal
