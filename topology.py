"""Refresh decision, DBSCAN, expert alignment and migration registration.

The three quantities reviewers care about are deliberately separate:

* ``detector_triggers``      - the policy asked to refresh
* ``recluster_runs``         - DBSCAN was actually executed on fresh descriptors
* ``client_expert_changes``  - a client's stable expert id changed

A rejected candidate increments the first two but not the third.
"""

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.cluster import DBSCAN

from client import ClientDescriptor


# ---------------------------------------------------------------------------
# descriptor cache
# ---------------------------------------------------------------------------


class DescriptorCache:
    """Round-stamped descriptor cache.  Never reads client data itself."""

    def __init__(self) -> None:
        self.entries: Dict[int, ClientDescriptor] = {}

    def update(self, descriptor: ClientDescriptor) -> None:
        previous = self.entries.get(descriptor.client_id)
        if previous is None or descriptor.collected_round >= previous.collected_round:
            self.entries[descriptor.client_id] = descriptor

    def get(self, client_id: int) -> ClientDescriptor | None:
        return self.entries.get(int(client_id))

    def fresh_entries(
        self,
        round_idx: int,
        max_age: int | None,
    ) -> Dict[int, ClientDescriptor]:
        result: Dict[int, ClientDescriptor] = {}
        for client, descriptor in self.entries.items():
            age = round_idx - descriptor.collected_round
            if max_age is None or age <= max_age:
                result[client] = descriptor
        return result

    def snapshot(self, round_idx: int, max_age: int | None = None) -> Dict[int, np.ndarray]:
        return {
            client: desc.vector.copy()
            for client, desc in self.fresh_entries(round_idx, max_age).items()
        }

    def clients(self) -> Tuple[int, ...]:
        return tuple(sorted(self.entries))


# ---------------------------------------------------------------------------
# result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MigrationEvent:
    client: int
    old_expert: int
    new_expert: int
    round: int
    mode: str
    weight: float
    blend_rounds: int
    blend_side: str
    logic: str = "hard"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "event": "client_migration",
            "client": self.client,
            "old_expert": self.old_expert,
            "new_expert": self.new_expert,
            "round": self.round,
            "mode": self.mode,
            "weight": self.weight,
            "blend_rounds": self.blend_rounds,
            "blend_side": self.blend_side,
            "logic": self.logic,
        }


@dataclass
class RefreshResult:
    triggered: bool
    reclustered: bool
    accepted: bool
    assignments: Dict[int, int]
    migration_events: List[MigrationEvent] = field(default_factory=list)
    cluster_to_expert: Dict[int, int] = field(default_factory=dict)
    expert_members: Dict[int, List[int]] = field(default_factory=dict)
    created_experts: List[int] = field(default_factory=list)
    removed_experts: List[int] = field(default_factory=list)
    parent_of: Dict[int, int | None] = field(default_factory=dict)
    split_parents: List[int] = field(default_factory=list)
    merge_old_experts: List[int] = field(default_factory=list)
    next_expert_id: int = 1
    detector_triggers: int = 0
    recluster_runs: int = 0
    accepted_candidates: int = 0
    client_expert_changes: int = 0
    log: Dict[str, Any] = field(default_factory=dict)

    def event_dict(self) -> Dict[str, Any]:
        return dict(self.log)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _invert(assignments: Mapping[int, int]) -> Dict[int, List[int]]:
    members: Dict[int, List[int]] = {}
    for client, expert in assignments.items():
        members.setdefault(int(expert), []).append(int(client))
    for value in members.values():
        value.sort()
    return dict(sorted(members.items()))


def _distance(a: np.ndarray, b: np.ndarray, metric: str) -> float:
    if metric == "cosine":
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na == 0 or nb == 0:
            return 1.0
        return 1.0 - float(np.dot(a, b) / (na * nb))
    return float(np.linalg.norm(a - b))


def _movement_stats(
    cache: DescriptorCache,
    last_snapshot: Mapping[int, np.ndarray],
    round_idx: int,
    max_age: int | None,
    metric: str,
) -> Dict[str, Any]:
    distances: List[float] = []
    for client, descriptor in cache.fresh_entries(round_idx, max_age).items():
        previous = last_snapshot.get(client)
        if previous is not None and np.shape(previous) == np.shape(descriptor.vector):
            distances.append(_distance(descriptor.vector, previous, metric))
    if not distances:
        return {"n": 0, "mean": 0.0, "p90": 0.0, "max": 0.0}
    arr = np.asarray(distances, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
    }


def _dbscan_labels(
    vectors: np.ndarray,
    cfg: Mapping[str, Any],
) -> np.ndarray:
    db = cfg.get("dbscan", cfg)
    eps = float(db.get("eps", 0.35))
    min_samples = int(db.get("min_samples", 3))
    metric = str(db.get("metric", "euclidean"))
    if metric == "cosine":
        # DBSCAN's cosine metric needs normalised rows for stable eps.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms
    model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
    return model.fit_predict(vectors)


def _cluster_members(labels: np.ndarray, clients: Sequence[int]) -> Dict[int, List[int]]:
    members: Dict[int, List[int]] = {}
    for client, label in zip(clients, labels):
        if int(label) < 0:
            continue
        members.setdefault(int(label), []).append(int(client))
    for value in members.values():
        value.sort()
    return dict(sorted(members.items()))


def _noise_clients(labels: np.ndarray, clients: Sequence[int]) -> List[int]:
    return [int(c) for c, label in zip(clients, labels) if int(label) < 0]


def _nearest_cluster(
    client: int,
    descriptor: ClientDescriptor,
    cluster_vectors: Mapping[int, np.ndarray],
    metric: str,
) -> int:
    best_label = -1
    best_distance = float("inf")
    for label, vector in cluster_vectors.items():
        dist = _distance(descriptor.vector, vector, metric)
        if dist < best_distance:
            best_distance = dist
            best_label = int(label)
    return best_label


def _match_clusters(
    old_members: Mapping[int, List[int]],
    new_members: Mapping[int, List[int]],
    min_overlap: int,
) -> Tuple[Dict[int, int], List[Tuple[int, int, int]]]:
    """Maximum-overlap one-to-one matching.

    Returns ``new_cluster -> old_expert`` plus the scored candidate pairs.
    """
    old_ids = sorted(old_members)
    new_labels = sorted(new_members)
    if not old_ids or not new_labels:
        return {}, []
    overlap = np.zeros((len(old_ids), len(new_labels)), dtype=np.int64)
    for r, old_id in enumerate(old_ids):
        old_set = set(old_members[old_id])
        for c, label in enumerate(new_labels):
            overlap[r, c] = len(old_set.intersection(new_members[label]))
    pairs: List[Tuple[int, int, int]] = []
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        rows, cols = linear_sum_assignment(-overlap)
        for r, c in zip(rows, cols):
            score = int(overlap[r, c])
            if score >= int(min_overlap):
                pairs.append((old_ids[int(r)], new_labels[int(c)], score))
    except Exception:  # pragma: no cover - greedy fallback
        used_old: set[int] = set()
        used_new: set[int] = set()
        flat = sorted(
            (
                (int(overlap[r, c]), old_ids[r], new_labels[c])
                for r in range(len(old_ids))
                for c in range(len(new_labels))
            ),
            reverse=True,
        )
        for score, old_id, label in flat:
            if score < int(min_overlap):
                break
            if old_id in used_old or label in used_new:
                continue
            used_old.add(old_id)
            used_new.add(label)
            pairs.append((old_id, label, score))
    return {label: old_id for old_id, label, _ in pairs}, pairs


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------


def decide_refresh(
    round_idx: int,
    policy_cfg: Mapping[str, Any],
    cache: DescriptorCache,
    last_refresh_round: int,
    last_snapshot: Mapping[int, np.ndarray],
    stale_after: int | None,
) -> Tuple[bool, Dict[str, Any]]:
    policy = str(policy_cfg.get("policy", "fixed"))
    metric = str(policy_cfg.get("dbscan", {}).get("metric", "euclidean"))
    log: Dict[str, Any] = {"policy": policy, "round": round_idx}

    if policy == "fixed":
        log.update({"triggered": False, "reason": "fixed_policy"})
        return False, log

    if policy == "periodic":
        period = int(policy_cfg.get("period", 10))
        elapsed = round_idx - last_refresh_round
        triggered = elapsed >= period
        log.update(
            {
                "triggered": triggered,
                "period": period,
                "elapsed": elapsed,
                "reason": "period_elapsed" if triggered else "period_wait",
            }
        )
        return triggered, log

    if policy == "online":
        online = policy_cfg.get("online", {})
        min_interval = int(online.get("min_interval", 1))
        threshold = float(online.get("move_threshold", 0.25))
        fraction = float(online.get("trigger_fraction", 0.2))
        mean_threshold = float(online.get("mean_threshold", 0.0))
        max_threshold = float(online.get("max_threshold", 0.0))
        start_round = int(online.get("start_round", 0))
        elapsed = round_idx - last_refresh_round
        if round_idx < start_round:
            log.update(
                {
                    "triggered": False,
                    "min_interval": min_interval,
                    "elapsed": elapsed,
                    "start_round": start_round,
                    "reason": "warmup",
                }
            )
            return False, log
        stats = _movement_stats(cache, last_snapshot, round_idx, stale_after, metric)
        moved_fraction = 0.0
        if stats["n"] > 0:
            distances = []
            for client, descriptor in cache.fresh_entries(round_idx, stale_after).items():
                previous = last_snapshot.get(client)
                if previous is not None and np.shape(previous) == np.shape(descriptor.vector):
                    distances.append(_distance(descriptor.vector, previous, metric))
            moved_fraction = float(np.mean(np.asarray(distances) > threshold)) if distances else 0.0
        mean_moved = mean_threshold > 0.0 and stats["mean"] >= mean_threshold
        max_moved = max_threshold > 0.0 and stats["max"] >= max_threshold
        triggered = elapsed >= min_interval and (
            moved_fraction >= fraction or mean_moved or max_moved
        )
        log.update(
            {
                "triggered": triggered,
                "min_interval": min_interval,
                "elapsed": elapsed,
                "move_threshold": threshold,
                "trigger_fraction": fraction,
                "mean_threshold": mean_threshold,
                "max_threshold": max_threshold,
                "max_moved": max_moved,
                "moved_fraction": moved_fraction,
                "movement": stats,
                "reason": "descriptor_drift" if triggered else "below_trigger",
            }
        )
        return triggered, log

    raise ValueError(f"unknown refresh policy {policy!r}")


# ---------------------------------------------------------------------------
# initial grouping
# ---------------------------------------------------------------------------


def _cluster_candidate(
    descriptors: Mapping[int, ClientDescriptor],
    cfg: Mapping[str, Any],
    fallback_single_cluster: bool,
    round_idx: int,
) -> Tuple[Dict[int, int], Dict[int, List[int]], Dict[str, Any]]:
    """DBSCAN candidate assignments, with explicit noise handling."""
    clients = sorted(descriptors)
    if not clients:
        return {}, {}, {"reason": "no_descriptors", "n": 0}
    vectors = np.stack([descriptors[c].vector for c in clients])
    labels = _dbscan_labels(vectors, cfg)
    members = _cluster_members(labels, clients)
    noise = _noise_clients(labels, clients)
    metric = str(cfg.get("dbscan", {}).get("metric", "euclidean"))
    details: Dict[str, Any] = {
        "round": round_idx,
        "n_descriptors": len(clients),
        "n_clusters": len(members),
        "noise_clients": noise,
        "cluster_sizes": {str(k): len(v) for k, v in members.items()},
    }

    if not members and fallback_single_cluster and clients:
        members = {0: list(clients)}
        details["fallback_single_cluster"] = True
        noise = []

    cluster_vectors: Dict[int, np.ndarray] = {}
    for label, member_ids in members.items():
        cluster_vectors[label] = np.mean(
            np.stack([descriptors[c].vector for c in member_ids]), axis=0
        )

    assignment: Dict[int, int] = {}
    for label, member_ids in members.items():
        for client in member_ids:
            assignment[client] = label

    noise_mode = str(cfg.get("noise", "keep"))
    if noise_mode == "assign_nearest" and cluster_vectors:
        for client in noise:
            label = _nearest_cluster(client, descriptors[client], cluster_vectors, metric)
            if label >= 0:
                assignment[client] = label
                members.setdefault(label, []).append(client)
        for value in members.values():
            value.sort()
        details["noise_resolved"] = "assign_nearest"
    else:
        details["noise_resolved"] = "keep_previous_or_global"

    return assignment, members, details


def initial_grouping(
    descriptors: Mapping[int, ClientDescriptor],
    topology_cfg: Mapping[str, Any],
    round_idx: int = 1,
    all_clients: Sequence[int] | None = None,
) -> RefreshResult:
    """Create the initial expert pool: global expert 0 plus cluster experts 1..K."""
    initial_cfg = dict(topology_cfg.get("initial", {}))
    if str(initial_cfg.get("mode", "dbscan")) == "global":
        clients = sorted(int(c) for c in (all_clients if all_clients is not None else descriptors.keys()))
        assignment = {c: 0 for c in clients}
        members = {0: clients} if clients else {}
        return RefreshResult(
            triggered=False,
            reclustered=False,
            accepted=True,
            assignments=assignment,
            expert_members=members,
            next_expert_id=1,
            detector_triggers=0,
            recluster_runs=0,
            accepted_candidates=1,
            client_expert_changes=0,
            log={
                "event": "initial_grouping",
                "mode": "global",
                "expert_sizes": {"0": len(clients)} if clients else {},
            },
        )
    fallback = bool(initial_cfg.get("fallback_single_cluster", True))
    assignment, members, details = _cluster_candidate(
        descriptors, topology_cfg, fallback_single_cluster=fallback, round_idx=round_idx
    )
    if not members:
        # No usable descriptors: every client starts on the global expert.
        assignment = {client: 0 for client in descriptors}
        members = {0: sorted(descriptors)} if descriptors else {}
        details["fallback_global"] = True

    cluster_to_expert: Dict[int, int] = {}
    expert_members: Dict[int, List[int]] = {}
    next_id = 1
    for label in sorted(members):
        expert_id = next_id
        next_id += 1
        cluster_to_expert[label] = expert_id
        expert_members[expert_id] = sorted(members[label])
    final_assignment = {
        client: cluster_to_expert[label] for client, label in assignment.items()
    }
    noise_to_global = sorted(
        client for client in descriptors if client not in final_assignment
    )
    if noise_to_global:
        for client in noise_to_global:
            final_assignment[int(client)] = 0
        expert_members.setdefault(0, []).extend(int(c) for c in noise_to_global)
        expert_members[0] = sorted(expert_members[0])
        details["noise_assigned_to_global"] = noise_to_global
    details.update(
        {
            "event": "initial_grouping",
            "cluster_to_expert": {str(k): v for k, v in cluster_to_expert.items()},
            "expert_sizes": {str(k): len(v) for k, v in expert_members.items()},
        }
    )
    return RefreshResult(
        triggered=False,
        reclustered=True,
        accepted=True,
        assignments=final_assignment,
        cluster_to_expert=cluster_to_expert,
        expert_members=expert_members,
        next_expert_id=next_id,
        recluster_runs=1,
        accepted_candidates=1,
        client_expert_changes=0,
        log=details,
    )


# ---------------------------------------------------------------------------
# online refresh
# ---------------------------------------------------------------------------


def maybe_refresh(
    round_idx: int,
    topology_cfg: Mapping[str, Any],
    cache: DescriptorCache,
    old_assignments: Mapping[int, int],
    next_expert_id: int,
    last_refresh_round: int,
    last_snapshot: Mapping[int, np.ndarray],
) -> RefreshResult:
    """Run algorithm 2 and return a fully auditable result."""
    stale_after = topology_cfg.get("stale_after", None)
    stale_after = None if stale_after is None else int(stale_after)
    triggered, trigger_log = decide_refresh(
        round_idx,
        topology_cfg,
        cache,
        last_refresh_round,
        last_snapshot,
        stale_after,
    )
    old_assignments = {int(c): int(e) for c, e in old_assignments.items()}
    old_members = _invert(old_assignments)
    log: Dict[str, Any] = {
        "event": "topology_round",
        "round": round_idx,
        "trigger": trigger_log,
        "triggered": triggered,
    }
    if not triggered:
        return RefreshResult(
            triggered=False,
            reclustered=False,
            accepted=False,
            assignments=dict(old_assignments),
            expert_members=old_members,
            next_expert_id=int(next_expert_id),
            log=log,
        )

    fresh = cache.fresh_entries(round_idx, stale_after)
    missing_clients = sorted(set(old_assignments) - set(fresh))
    log["fresh_clients"] = sorted(fresh)
    log["missing_or_stale_clients"] = missing_clients
    if not fresh:
        log.update({"reclustered": False, "reason": "no_fresh_descriptors"})
        return RefreshResult(
            triggered=True,
            reclustered=False,
            accepted=False,
            assignments=dict(old_assignments),
            expert_members=old_members,
            next_expert_id=int(next_expert_id),
            detector_triggers=1,
            log=log,
        )

    fallback = bool(topology_cfg.get("online", {}).get("fallback_single_cluster", False))
    candidate_assignment, candidate_members, cluster_details = _cluster_candidate(
        fresh, topology_cfg, fallback_single_cluster=fallback, round_idx=round_idx
    )
    log.update({"reclustered": True, "candidate": cluster_details})

    accept_cfg = topology_cfg.get("accept", {})
    min_clusters = int(accept_cfg.get("min_clusters", 1))
    max_clusters = int(accept_cfg.get("max_clusters", 10**9))
    min_size = int(accept_cfg.get("min_cluster_size", 1))
    sizes = [len(v) for v in candidate_members.values()]
    rejection: str | None = None
    if not candidate_members:
        rejection = "no_candidate_clusters"
    elif len(candidate_members) < min_clusters:
        rejection = "too_few_clusters"
    elif len(candidate_members) > max_clusters:
        rejection = "too_many_clusters"
    elif sizes and min(sizes) < min_size:
        rejection = "cluster_too_small"

    if rejection is not None and not bool(accept_cfg.get("accept_rejected", False)):
        log.update(
            {
                "recluster_runs": 1,
                "accepted": False,
                "rejection": rejection,
                "candidate_sizes": sizes,
            }
        )
        return RefreshResult(
            triggered=True,
            reclustered=True,
            accepted=False,
            assignments=dict(old_assignments),
            expert_members=old_members,
            next_expert_id=int(next_expert_id),
            detector_triggers=1,
            recluster_runs=1,
            log=log,
        )

    alignment_cfg = topology_cfg.get("alignment", {})
    min_overlap = int(alignment_cfg.get("min_overlap", 1))
    candidates_no_noise = {
        label: member_ids
        for label, member_ids in candidate_members.items()
        if all(c in candidate_assignment for c in member_ids)
    }
    matches, scored_pairs = _match_clusters(
        old_members, candidates_no_noise, min_overlap=min_overlap
    )

    # Build stable expert ids.  DBSCAN labels are temporary and never reused.
    cluster_to_expert: Dict[int, int] = {}
    parent_of: Dict[int, int | None] = {}
    created: List[int] = []
    used_old = set(matches.values())
    for label in sorted(candidate_members):
        if label in matches:
            expert_id = int(matches[label])
            cluster_to_expert[label] = expert_id
            parent_of[expert_id] = expert_id
        else:
            expert_id = int(next_expert_id)
            next_expert_id += 1
            cluster_to_expert[label] = expert_id
            created.append(expert_id)
            overlaps = []
            for old_id, old_clients in old_members.items():
                score = len(set(old_clients).intersection(candidate_members[label]))
                if score > 0:
                    overlaps.append((score, old_id))
            parent_of[expert_id] = max(overlaps)[1] if overlaps else None

    removed = sorted(old_id for old_id in old_members if old_id not in used_old)
    split_parents = sorted(
        {
            parent
            for parent in parent_of.values()
            if parent is not None
            and sum(1 for value in parent_of.values() if value == parent) > 1
        }
    )
    merge_old = sorted(
        {
            old_id
            for _, label, _ in scored_pairs
            for old_id in old_members
            if old_id != matches.get(label)
            and set(old_members[old_id]).intersection(candidate_members[label])
        }
    )

    metric = str(topology_cfg.get("dbscan", {}).get("metric", "euclidean"))
    cluster_vectors = {
        label: np.mean(np.stack([fresh[c].vector for c in member_ids]), axis=0)
        for label, member_ids in candidate_members.items()
    }
    assignment: Dict[int, int] = {}
    for client, expert_id in old_assignments.items():
        assignment[client] = expert_id
    for client, label in candidate_assignment.items():
        assignment[client] = cluster_to_expert[label]

    migration_cfg = topology_cfg.get("migration", {})
    mode = str(migration_cfg.get("mode", "hard"))
    blend_weight = float(migration_cfg.get("blend_weight", 0.5))
    blend_rounds = int(migration_cfg.get("blend_rounds", 1))
    blend_side = str(migration_cfg.get("blend_side", "server"))
    paper_cfg = migration_cfg.get("paper", {})

    events: List[MigrationEvent] = []
    for client in sorted(assignment):
        old_expert = old_assignments.get(client)
        new_expert = assignment[client]
        if old_expert is None or old_expert == new_expert:
            continue
        if mode == "hard":
            weight = 1.0
            logic = "hard"
        elif mode == "blend":
            weight = blend_weight
            logic = "blend"
        elif mode == "paper":
            label = candidate_assignment.get(client)
            if label is None or label not in cluster_vectors:
                weight = blend_weight
                logic = "paper_fallback_blend"
            else:
                similarity = 1.0 - _distance(fresh[client].vector, cluster_vectors[label], metric)
                floor = float(paper_cfg.get("confidence_floor", 0.0))
                weight = float(np.clip((similarity - floor) / max(1e-9, 1.0 - floor), 0.0, 1.0))
                weight = max(weight, float(paper_cfg.get("min_weight", 0.0)))
                logic = "paper_confidence_blend_reconstruction"
        else:
            raise ValueError(f"unknown migration mode {mode!r}")
        events.append(
            MigrationEvent(
                client=int(client),
                old_expert=int(old_expert),
                new_expert=int(new_expert),
                round=round_idx,
                mode=mode,
                weight=float(weight),
                blend_rounds=blend_rounds,
                blend_side=blend_side,
                logic=logic,
            )
        )

    expert_members = _invert(assignment)
    log.update(
        {
            "recluster_runs": 1,
            "accepted": True,
            "cluster_to_expert": {str(k): v for k, v in cluster_to_expert.items()},
            "created_experts": created,
            "removed_experts": removed,
            "split_parents": split_parents,
            "merge_old_experts": merge_old,
            "expert_sizes": {str(k): len(v) for k, v in expert_members.items()},
            "scored_matches": [
                {"old_expert": old, "new_cluster": label, "overlap": score}
                for old, label, score in scored_pairs
            ],
            "migration_events": [event.as_dict() for event in events],
            "client_expert_changes": len(events),
            "assignment_after": {str(c): int(e) for c, e in assignment.items()},
            "parent_of": {str(k): v for k, v in parent_of.items()},
            "next_expert_id": int(next_expert_id),
        }
    )
    return RefreshResult(
        triggered=True,
        reclustered=True,
        accepted=True,
        assignments=assignment,
        migration_events=events,
        cluster_to_expert=cluster_to_expert,
        expert_members=expert_members,
        created_experts=created,
        removed_experts=removed,
        parent_of=parent_of,
        split_parents=split_parents,
        merge_old_experts=merge_old,
        next_expert_id=int(next_expert_id),
        detector_triggers=1,
        recluster_runs=1,
        accepted_candidates=1,
        client_expert_changes=len(events),
        log=log,
    )


# ---------------------------------------------------------------------------
# event replay (secondary experiment only; never a replacement for closed loop)
# ---------------------------------------------------------------------------


def load_replay_events(path: str | Path) -> Dict[int, Dict[str, Any]]:
    """Load the last topology event for each round from a source run."""
    events: Dict[int, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            body = json.loads(line)
            if body.get("event") != "topology_round":
                continue
            round_idx = int(body.get("round", -1))
            if round_idx < 0:
                continue
            events[round_idx] = body
    return events


def replay_refresh(
    round_idx: int,
    events: Mapping[int, Mapping[str, Any]],
    old_assignments: Mapping[int, int],
    next_expert_id: int,
    migration_cfg: Mapping[str, Any] | None = None,
) -> RefreshResult:
    """Rebuild one refresh decision from a source run's event log.

    This is for the B-event replay control in C.  It replays grouping and
    migration decisions only; it does not read true drift times.
    """
    old_assignments = {int(c): int(e) for c, e in old_assignments.items()}
    old_members = _invert(old_assignments)
    source = events.get(int(round_idx))
    if source is None:
        return RefreshResult(
            triggered=False,
            reclustered=False,
            accepted=False,
            assignments=dict(old_assignments),
            expert_members=old_members,
            next_expert_id=int(next_expert_id),
            log={"event": "topology_round", "round": round_idx, "replay": True,
                 "reason": "missing_source_event"},
        )
    accepted = bool(source.get("accepted", False)) and "assignment_after" in source
    log = dict(source)
    log["event"] = "topology_round"
    log["round"] = int(round_idx)
    log["replay"] = True
    if not accepted:
        return RefreshResult(
            triggered=bool(source.get("triggered", False)),
            reclustered=bool(source.get("reclustered", False)),
            accepted=False,
            assignments=dict(old_assignments),
            expert_members=old_members,
            next_expert_id=int(next_expert_id),
            detector_triggers=int(bool(source.get("triggered", False))),
            recluster_runs=int(bool(source.get("reclustered", False))),
            log=log,
        )

    assignment = {int(c): int(e) for c, e in source["assignment_after"].items()}
    # Replay the *grouping changes*, but apply the receiving run's migration
    # policy (hard / blend / paper) to those changes.
    migration = dict(migration_cfg or {})
    mode = str(migration.get("mode", "hard"))
    blend_weight = float(migration.get("blend_weight", 0.5))
    blend_rounds = int(migration.get("blend_rounds", 1))
    blend_side = str(migration.get("blend_side", "server"))
    events_list: List[MigrationEvent] = []
    for client in sorted(assignment):
        old_expert = old_assignments.get(client)
        new_expert = assignment[client]
        if old_expert is None or old_expert == new_expert:
            continue
        if mode == "hard":
            weight, logic = 1.0, "hard"
        elif mode == "blend":
            weight, logic = blend_weight, "blend"
        elif mode == "paper":
            weight, logic = blend_weight, "paper_replay_fallback_blend"
        else:
            raise ValueError(f"unknown migration mode {mode!r}")
        events_list.append(
            MigrationEvent(
                client=int(client),
                old_expert=int(old_expert),
                new_expert=int(new_expert),
                round=int(round_idx),
                mode=mode,
                weight=float(weight),
                blend_rounds=blend_rounds,
                blend_side=blend_side,
                logic=logic,
            )
        )
    parent_of = {int(k): (None if v is None else int(v)) for k, v in source.get("parent_of", {}).items()}
    log["migration_events"] = [event.as_dict() for event in events_list]
    log["client_expert_changes"] = len(events_list)
    return RefreshResult(
        triggered=bool(source.get("triggered", True)),
        reclustered=bool(source.get("reclustered", True)),
        accepted=True,
        assignments=assignment,
        migration_events=events_list,
        cluster_to_expert={int(k): int(v) for k, v in source.get("cluster_to_expert", {}).items()},
        expert_members=_invert(assignment),
        created_experts=[int(v) for v in source.get("created_experts", [])],
        removed_experts=[int(v) for v in source.get("removed_experts", [])],
        parent_of=parent_of,
        next_expert_id=max(int(source.get("next_expert_id", next_expert_id)), int(next_expert_id)),
        detector_triggers=1,
        recluster_runs=int(bool(source.get("reclustered", True))),
        accepted_candidates=1,
        client_expert_changes=len(events_list),
        log=log,
    )
