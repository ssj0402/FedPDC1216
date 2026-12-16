import numpy as np

from client import ClientDescriptor
from topology import DescriptorCache, initial_grouping, maybe_refresh


def _descriptor(client, vector, round_idx=1):
    return ClientDescriptor(
        client_id=client,
        collected_round=round_idx,
        kind="label_hist",
        vector=np.asarray(vector, dtype=np.float64),
    )


def _two_cluster_cache(round_idx=1):
    cache = DescriptorCache()
    for client in (0, 1, 2):
        cache.update(_descriptor(client, [1.0, 0.0], round_idx))
    for client in (3, 4, 5):
        cache.update(_descriptor(client, [0.0, 1.0], round_idx))
    return cache


def _topology_cfg(policy="periodic", min_clusters=1):
    return {
        "policy": policy,
        "period": 1,
        "online": {"min_interval": 1},
        "dbscan": {"eps": 0.2, "min_samples": 2, "metric": "euclidean"},
        "stale_after": 3,
        "noise": "assign_nearest",
        "accept": {
            "min_clusters": min_clusters,
            "max_clusters": 8,
            "min_cluster_size": 1,
        },
        "alignment": {"min_overlap": 1},
        "migration": {
            "mode": "hard",
            "blend_weight": 0.5,
            "blend_rounds": 1,
            "blend_side": "server",
        },
        "initial": {"fallback_single_cluster": True},
    }


def test_initial_grouping_and_stable_ids():
    cache = _two_cluster_cache()
    cfg = _topology_cfg()
    initial = initial_grouping(cache.fresh_entries(1, None), cfg, round_idx=1)
    assert len(initial.expert_members) == 2
    old_ids = set(initial.expert_members)
    assert old_ids == {1, 2}

    cache.update(_descriptor(0, [0.0, 1.0], round_idx=2))
    result = maybe_refresh(
        round_idx=2,
        topology_cfg=cfg,
        cache=cache,
        old_assignments=initial.assignments,
        next_expert_id=initial.next_expert_id,
        last_refresh_round=1,
        last_snapshot={},
    )
    assert result.triggered and result.reclustered and result.accepted
    assert result.detector_triggers == 1
    assert result.recluster_runs == 1
    assert result.accepted_candidates == 1
    assert result.client_expert_changes == 1
    assert set(result.expert_members) == old_ids
    assert result.assignments[0] == initial.assignments[3]
    assert [event.client for event in result.migration_events] == [0]


def test_rejected_candidate_keeps_state_and_separates_counters():
    cache = _two_cluster_cache()
    cfg = _topology_cfg(min_clusters=10)
    initial = initial_grouping(cache.fresh_entries(1, None), _topology_cfg(), round_idx=1)
    result = maybe_refresh(
        round_idx=2,
        topology_cfg=cfg,
        cache=cache,
        old_assignments=initial.assignments,
        next_expert_id=initial.next_expert_id,
        last_refresh_round=1,
        last_snapshot={},
    )
    assert result.triggered
    assert result.reclustered
    assert not result.accepted
    assert result.assignments == initial.assignments
    assert result.detector_triggers == 1
    assert result.recluster_runs == 1
    assert result.accepted_candidates == 0
    assert result.client_expert_changes == 0


def test_fixed_policy_never_triggers():
    cache = _two_cluster_cache()
    initial = initial_grouping(cache.fresh_entries(1, None), _topology_cfg(), round_idx=1)
    result = maybe_refresh(
        round_idx=2,
        topology_cfg=_topology_cfg(policy="fixed"),
        cache=cache,
        old_assignments=initial.assignments,
        next_expert_id=initial.next_expert_id,
        last_refresh_round=0,
        last_snapshot={},
    )
    assert not result.triggered
    assert not result.reclustered
    assert result.detector_triggers == 0
    assert result.recluster_runs == 0
    assert result.client_expert_changes == 0


def test_replay_rebuilds_assignments_and_migrations():
    from topology import replay_refresh

    source = {
        2: {
            "event": "topology_round",
            "round": 2,
            "triggered": True,
            "reclustered": True,
            "accepted": True,
            "assignment_after": {"0": 2, "1": 1, "2": 2},
            "parent_of": {"1": 1, "2": 2},
            "next_expert_id": 3,
            "migration_events": [
                {
                    "client": 0,
                    "old_expert": 1,
                    "new_expert": 2,
                    "round": 2,
                    "mode": "blend",
                    "weight": 0.5,
                    "blend_rounds": 1,
                    "blend_side": "server",
                    "logic": "blend",
                }
            ],
        }
    }
    result = replay_refresh(
        round_idx=2,
        events=source,
        old_assignments={0: 1, 1: 1, 2: 2},
        next_expert_id=3,
        migration_cfg={"mode": "blend", "blend_weight": 0.5, "blend_rounds": 1, "blend_side": "server"},
    )
    assert result.accepted
    assert result.assignments[0] == 2
    assert result.client_expert_changes == 1
    assert result.migration_events[0].mode == "blend"
    assert result.log["replay"] is True
