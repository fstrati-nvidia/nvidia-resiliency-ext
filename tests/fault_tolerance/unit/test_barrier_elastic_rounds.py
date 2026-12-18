# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for elastic rendezvous rounds: sealing at a whole number of replicas.

The store host seals a round at its target as soon as the joined nodes fill it, or, once
the round's wait has passed, at the largest number of replicas they fill, if at least
min_replicas. These tests drive _host_close_round on a seeded in-process store.
"""

import time
from unittest.mock import patch

import pytest
from torch.distributed import HashStore
from torch.distributed.elastic.rendezvous.api import RendezvousGracefulExitError

from nvidia_resiliency_ext.fault_tolerance import (
    ft_rendezvous_barrier as ft_rendezvous_barrier_module,
)
from nvidia_resiliency_ext.fault_tolerance.ft_rendezvous_barrier import (
    FtRendezvousBarrierHandler,
    GroupRankStatus,
    RendezvousTimeoutError,
    _NodeDesc,
    _NodeDescGenerator,
    _RendezvousBarrierState,
)
from nvidia_resiliency_ext.fault_tolerance.rdzv_utils import (
    ROUND_SEAL_DEADLINE,
    ROUND_SEAL_TARGET_MET,
    ElasticRoundConfig,
    RoundSeal,
    elastic_round_config_from_rdzv_configs,
    encode_round_seal,
    parse_round_seal,
    round_seal_key,
)

JOIN_TIMEOUT_SECS = 2.0
CONTROL_NODE = _NodeDesc("control", 10, 0)


def _elastic(replica_nodes=2, min_replicas=1, max_replicas=2, startup=1.0, recovery=1.0):
    return ElasticRoundConfig(
        replica_nodes=replica_nodes,
        min_replicas=min_replicas,
        max_replicas=max_replicas,
        startup_wait_seconds=startup,
        recovery_wait_seconds=recovery,
    )


def _make_state(elastic, segment=None, replacement_group_size=None, run_id="elastic"):
    state = _RendezvousBarrierState(
        store=HashStore(),
        run_id=run_id,
        is_store_host=True,
        join_timeout_seconds=JOIN_TIMEOUT_SECS,
        segment=segment,
        replacement_group_size=replacement_group_size,
        elastic=elastic,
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


# --- Sealing ---------------------------------------------------------------------------


def test_seals_at_target_as_soon_as_it_is_met():
    """2 replicas of 2 nodes plus a spare: seals at 2 replicas well before the wait."""
    state = _make_state(_elastic(startup=1.5))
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
    state = _make_state(_elastic(startup=0.3))
    _seed(state, [_node(i) for i in range(3)])

    _close(state, min_nodes=2, max_nodes=5)

    seal = _seal(state)
    assert seal.reason == ROUND_SEAL_DEADLINE
    assert (seal.target_replicas, seal.replicas) == (2, 1)
    assert (seal.active_nodes, seal.standby_nodes) == (2, 1)
    assert seal.sealed_after_seconds >= 0.3
    assert {_rank_fields(state, slot)[3] for slot in range(1, 4)} == {2}


def test_recovery_rounds_use_the_recovery_wait():
    """Rounds after round 0 wait wait_recovery, not wait_startup."""
    state = _make_state(_elastic(startup=1.9, recovery=0.2))
    state._round = 1
    _seed(state, [_node(i) for i in range(3)])

    start = time.monotonic()
    _close(state, min_nodes=2, max_nodes=5)

    assert time.monotonic() - start < 1.5
    seal = _seal(state)
    assert (seal.reason, seal.replicas, seal.wait_seconds) == (ROUND_SEAL_DEADLINE, 1, 0.2)


def test_waits_until_join_timeout_below_min_replicas():
    """Fewer than min_replicas after the wait: no seal, the join timeout ends the round."""
    state = _make_state(
        _elastic(min_replicas=2, max_replicas=2, startup=0.1), replacement_group_size=2
    )
    # 4 nodes joined, but only group A is complete: 1 replica, below min_replicas.
    _seed(state, [_node(0, group="A"), _node(1, group="A"), _node(2, group="B"), _node(3)])

    with pytest.raises(RendezvousTimeoutError):
        _close(state, min_nodes=4, max_nodes=4)

    assert state.store.get(state.round_done_key) == b"0"
    assert not state.store.check([round_seal_key(state.run_id, state._round)])


def test_incomplete_segments_do_not_count():
    """Segments of 2: domain x has 2 nodes, y and z one each. Only 1 replica is fillable."""
    state = _make_state(_elastic(startup=0.2), segment=2)
    _seed(state, [_node(0, "x"), _node(1, "x"), _node(2, "y"), _node(3, "z")])

    _close(state, min_nodes=2, max_nodes=4)

    seal = _seal(state)
    assert (seal.reason, seal.replicas, seal.active_nodes) == (ROUND_SEAL_DEADLINE, 1, 2)
    ranks = {slot: _rank_fields(state, slot)[0] for slot in range(1, 5)}
    assert sorted([ranks[1], ranks[2]]) == [0, 1]  # the complete segment trains
    assert ranks[3] >= 2 and ranks[4] >= 2


def test_incomplete_replacement_groups_do_not_count():
    """Groups of 2: only A is complete, so B and C are standby and 1 replica trains."""
    state = _make_state(_elastic(startup=0.2), replacement_group_size=2)
    _seed(state, [_node(i, group="AABC"[i]) for i in range(4)])

    _close(state, min_nodes=2, max_nodes=4)

    seal = _seal(state)
    assert (seal.replicas, seal.active_nodes, seal.standby_nodes) == (1, 2, 2)
    assert sorted([_rank_fields(state, 1)[0], _rank_fields(state, 2)[0]]) == [0, 1]


def test_unhealthy_replacement_group_does_not_count():
    """A group marked unhealthy is left out: its nodes can't fill the target."""
    state = _make_state(_elastic(startup=0.2), replacement_group_size=2)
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


# --- Config ----------------------------------------------------------------------------


def test_config_from_rdzv_configs():
    assert elastic_round_config_from_rdzv_configs({"segment": 4}) is None
    config = elastic_round_config_from_rdzv_configs(
        {
            "replica_nodes": "16",
            "min_replicas": "1",
            "max_replicas": "3",
            "wait_startup": "900",
            "wait_recovery": "300",
        }
    )
    assert config == ElasticRoundConfig(16, 1, 3, 900.0, 300.0)
    assert (config.wait_seconds(0), config.wait_seconds(1), config.wait_seconds(5)) == (
        900.0,
        300.0,
        300.0,
    )


def test_config_needs_all_keys():
    with pytest.raises(ValueError, match="missing"):
        elastic_round_config_from_rdzv_configs({"replica_nodes": 16, "max_replicas": 3})


def _validate(config, min_nodes=16, max_nodes=64, segment=4, group=16, join_timeout=1000.0):
    config.validate(min_nodes, max_nodes, segment, group, join_timeout)


def test_config_validate_accepts_a_good_config():
    _validate(_elastic(replica_nodes=16, min_replicas=1, max_replicas=3, startup=900, recovery=300))


@pytest.mark.parametrize(
    "config, kwargs, match",
    [
        pytest.param(_elastic(replica_nodes=0), {}, "at least 1", id="no_nodes"),
        pytest.param(_elastic(16, 2, 1), {}, "min_replicas", id="min_above_max"),
        pytest.param(_elastic(16, 1, 3), {"segment": 6}, "multiple of segment", id="segment"),
        pytest.param(
            _elastic(16, 1, 3), {"group": 32}, "replacement_group_size", id="replacement_group"
        ),
        pytest.param(_elastic(16, 1, 3), {"min_nodes": 32}, "minimum number", id="min_nodes"),
        pytest.param(_elastic(16, 1, 3), {"max_nodes": 40}, "maximum number", id="max_nodes"),
        pytest.param(
            _elastic(16, 1, 3, startup=1000), {}, "wait_startup", id="startup_wait_too_long"
        ),
        pytest.param(_elastic(16, 1, 3, recovery=-1), {}, "wait_recovery", id="negative_wait"),
    ],
)
def test_config_validate_rejects(config, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _validate(config, **kwargs)


def test_handler_rejects_an_elastic_config_that_does_not_fit():
    # min_nodes 4 != min_replicas 1 * replica_nodes 2
    with pytest.raises(ValueError, match="minimum number of nodes"):
        FtRendezvousBarrierHandler.from_backend(
            "elastic_handler", HashStore(), None, min_nodes=4, max_nodes=8, elastic=_elastic()
        )


def test_round_seal_round_trips():
    seal = RoundSeal(3, 2, 32, 17, ROUND_SEAL_DEADLINE, 300.0, 300.5)
    assert parse_round_seal(encode_round_seal(seal)) == seal
