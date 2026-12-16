"""Expert pool, ownership, transitions and within-expert aggregation.

Stable expert ids are owned here.  DBSCAN labels are translated by
``topology`` before they ever reach this module, so a temporary cluster number
cannot become an expert id.

Transition accounting is explicit: if the server blends old/new experts and
sends one state, ``Payload.objects_sent == 1``.  If the client downloads two
experts and blends locally, ``objects_sent == 2`` and both states are charged.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from sklearn.cluster import DBSCAN

from client import (
    ClientResult,
    blend_states,
    build_model,
    select_keys,
    state_hash,
    tensor_bytes,
)
from topology import MigrationEvent, RefreshResult


@dataclass
class ExpertState:
    expert_id: int
    state: Dict[str, torch.Tensor]
    members: List[int] = field(default_factory=list)
    created_round: int = 0
    parent_id: int | None = None
    active: bool = True
    updates_received: int = 0
    inherited_from: int | None = None

    def clone_state(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state.items()}


@dataclass
class Transition:
    client: int
    old_expert: int
    new_expert: int
    rounds_left: int
    weight: float
    side: str
    logic: str


@dataclass
class Payload:
    client: int
    expert_ids: List[int]
    states: List[Dict[str, torch.Tensor]]
    weights: List[float]
    objects_sent: int
    bytes: int
    transition: bool

    def as_dict(self) -> Dict[str, Any]:
        return {
            "client": self.client,
            "expert_ids": list(self.expert_ids),
            "objects_sent": self.objects_sent,
            "bytes": self.bytes,
            "transition": self.transition,
            "weights": list(self.weights),
            "state_hashes": [state_hash(s) for s in self.states],
        }


class Server:
    def __init__(
        self,
        input_shape: Sequence[int],
        num_classes: int,
        seed: int,
        config: Mapping[str, Any],
    ) -> None:
        self.input_shape = tuple(int(v) for v in input_shape)
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.config = dict(config)
        model_cfg = dict(self.config.get("model", {}))
        model = build_model(
            self.input_shape,
            self.num_classes,
            seed=self.seed,
            arch=str(model_cfg.get("arch", "smallcnn")),
            width=model_cfg.get("width"),
        )
        self.s0_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.s0_hash = state_hash(self.s0_state)
        self.experts: Dict[int, ExpertState] = {
            0: ExpertState(
                expert_id=0,
                state=self.clone_s0(),
                members=[],
                created_round=0,
                parent_id=None,
                active=True,
                inherited_from=None,
            )
        }
        self.assignment: Dict[int, int] = {}
        self.transitions: Dict[int, Transition] = {}
        self.next_expert_id = 1
        self.topology_history: List[Dict[str, Any]] = []

    def clone_s0(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.s0_state.items()}

    # ------------------------------------------------------------------
    # topology application / inheritance
    # ------------------------------------------------------------------
    def _inherit_state(self, parent_id: int | None) -> Tuple[Dict[str, torch.Tensor], int | None]:
        if parent_id is not None and parent_id in self.experts:
            return self.experts[parent_id].clone_state(), parent_id
        return self.clone_s0(), None

    def sync_topology(self, result: RefreshResult, round_idx: int) -> Dict[str, Any]:
        created: List[int] = []
        # Materialise experts named by the candidate, inheriting from a matched
        # old expert when possible and otherwise from the global expert.
        for expert_id in sorted(int(e) for e in result.expert_members):
            if expert_id not in self.experts:
                state, inherited = self._inherit_state(result.parent_of.get(expert_id))
                self.experts[expert_id] = ExpertState(
                    expert_id=expert_id,
                    state=state,
                    members=[],
                    created_round=round_idx,
                    parent_id=result.parent_of.get(expert_id),
                    active=True,
                    inherited_from=inherited,
                )
                created.append(expert_id)

        self.assignment = {int(c): int(e) for c, e in result.assignments.items()}

        # Clients that kept a stale/missing descriptor can still point at an old
        # expert.  Materialise it if necessary, then derive membership from the
        # authoritative assignment rather than from the candidate clusters.
        for expert_id in sorted(set(self.assignment.values())):
            if expert_id not in self.experts:
                state, inherited = self._inherit_state(None)
                self.experts[expert_id] = ExpertState(
                    expert_id=expert_id,
                    state=state,
                    members=[],
                    created_round=round_idx,
                    parent_id=None,
                    active=True,
                    inherited_from=inherited,
                )
                created.append(expert_id)

        members_by_expert: Dict[int, List[int]] = {}
        for client, expert_id in sorted(self.assignment.items()):
            members_by_expert.setdefault(int(expert_id), []).append(int(client))

        deactivated: List[int] = []
        for expert_id, expert in self.experts.items():
            members = sorted(members_by_expert.get(expert_id, []))
            expert.members = members
            if expert_id == 0:
                expert.active = True
            elif members:
                expert.active = True
            elif expert.active:
                expert.active = False
                deactivated.append(expert_id)

        self.next_expert_id = max(
            int(result.next_expert_id),
            max(self.experts) + 1 if self.experts else 1,
        )

        registered_transitions: List[Dict[str, Any]] = []
        for event in result.migration_events:
            if event.mode == "hard":
                self.transitions.pop(event.client, None)
                continue
            self.transitions[event.client] = Transition(
                client=event.client,
                old_expert=event.old_expert,
                new_expert=event.new_expert,
                rounds_left=max(1, int(event.blend_rounds)),
                weight=float(event.weight),
                side=str(event.blend_side),
                logic=str(event.logic),
            )
            registered_transitions.append(event.as_dict())

        info = {
            "event": "server_sync_topology",
            "round": round_idx,
            "created_experts": created,
            "deactivated_experts": deactivated,
            "transitions": registered_transitions,
            "expert_count": len([e for e in self.experts.values() if e.active]),
            "expert_ids": sorted(e.expert_id for e in self.experts.values() if e.active),
        }
        self.topology_history.append(info)
        return info

    # ------------------------------------------------------------------
    # downlink
    # ------------------------------------------------------------------
    def _download(self, state: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        scopes = self.config.get("comm", {}).get("download_keys", ["backbone", "head"])
        selected = select_keys(state, scopes)
        if not selected:
            raise RuntimeError("download scope selected no parameters")
        return selected

    def build_payload(self, client: int, round_idx: int) -> Payload:
        if client not in self.assignment:
            raise KeyError(f"client {client} has no expert assignment")
        final_expert = int(self.assignment[client])
        transition = self.transitions.get(int(client))
        if transition and transition.rounds_left > 0:
            old_expert = self.experts[transition.old_expert]
            new_expert = self.experts[transition.new_expert]
            if transition.side == "server":
                blended = blend_states(
                    [old_expert.state, new_expert.state],
                    [1.0 - transition.weight, transition.weight],
                )
                states = [self._download(blended)]
                weights = [1.0]
            elif transition.side == "client":
                states = [
                    self._download(old_expert.state),
                    self._download(new_expert.state),
                ]
                weights = [1.0 - transition.weight, transition.weight]
            else:
                raise ValueError(f"unknown blend_side {transition.side!r}")
            return Payload(
                client=int(client),
                expert_ids=[int(transition.old_expert), int(transition.new_expert)],
                states=states,
                weights=weights,
                objects_sent=len(states),
                bytes=sum(tensor_bytes(state) for state in states),
                transition=True,
            )

        expert = self.experts[final_expert]
        states = [self._download(expert.state)]
        return Payload(
            client=int(client),
            expert_ids=[final_expert],
            states=states,
            weights=[1.0],
            objects_sent=1,
            bytes=tensor_bytes(states[0]),
            transition=False,
        )

    def consume_participation(self, client: int) -> None:
        transition = self.transitions.get(int(client))
        if transition is None:
            return
        transition.rounds_left -= 1
        if transition.rounds_left <= 0:
            self.transitions.pop(int(client), None)

    # ------------------------------------------------------------------
    # uplink / aggregation
    # ------------------------------------------------------------------
    def _aggregate_expert(
        self,
        expert_id: int,
        results: Sequence[ClientResult],
    ) -> Dict[str, torch.Tensor]:
        if not results:
            return self.experts[expert_id].clone_state()
        total = float(sum(max(1, r.n_samples) for r in results))
        keys = sorted({key for result in results for key in result.uploaded_state})
        base = self.experts[expert_id].state
        aggregated: Dict[str, torch.Tensor] = {}
        for key in keys:
            acc = None
            weight_sum = 0.0
            for result in results:
                if key not in result.uploaded_state:
                    continue
                weight = float(max(1, result.n_samples))
                value = result.uploaded_state[key].to(torch.float32)
                if acc is None:
                    acc = torch.zeros_like(value)
                acc.add_(value, alpha=weight)
                weight_sum += weight
            if acc is None or weight_sum <= 0:
                continue
            aggregated[key] = (acc / weight_sum).to(dtype=base[key].dtype)
        return aggregated

    def aggregate(
        self,
        round_idx: int,
        results: Sequence[ClientResult],
        share_backbone: bool = False,
    ) -> Dict[str, Any]:
        by_expert: Dict[int, List[ClientResult]] = {}
        for result in results:
            expert_id = int(self.assignment[result.client_id])
            by_expert.setdefault(expert_id, []).append(result)

        updated_experts: List[int] = []
        for expert_id, expert_results in sorted(by_expert.items()):
            if expert_id not in self.experts:
                raise KeyError(f"update for unknown expert {expert_id}")
            aggregated = self._aggregate_expert(expert_id, expert_results)
            expert = self.experts[expert_id]
            for key, value in aggregated.items():
                expert.state[key] = value.detach().cpu().clone()
            expert.updates_received += len(expert_results)
            updated_experts.append(expert_id)

        shared_backbone = False
        if share_backbone and updated_experts:
            backbone_keys = [
                key for key in self.experts[updated_experts[0]].state if key.startswith("backbone.")
            ]
            weights = {
                expert_id: float(sum(max(1, r.n_samples) for r in by_expert[expert_id]))
                for expert_id in updated_experts
            }
            total = sum(weights.values())
            averaged: Dict[str, torch.Tensor] = {}
            for key in backbone_keys:
                acc = None
                for expert_id in updated_experts:
                    value = self.experts[expert_id].state[key].to(torch.float32)
                    if acc is None:
                        acc = torch.zeros_like(value)
                    acc.add_(value, alpha=weights[expert_id] / total)
                averaged[key] = acc
            for expert_id in updated_experts:
                for key, value in averaged.items():
                    self.experts[expert_id].state[key] = value.to(
                        dtype=self.experts[expert_id].state[key].dtype
                    ).clone()
            shared_backbone = True

        return {
            "event": "aggregate",
            "round": round_idx,
            "updated_experts": updated_experts,
            "updates_per_expert": {
                str(e): len(by_expert[e]) for e in sorted(by_expert)
            },
            "share_backbone": shared_backbone,
            "expert_state_hashes": {
                str(e): state_hash(self.experts[e].state) for e in sorted(updated_experts)
            },
        }

    # ------------------------------------------------------------------
    # evaluation / inspection
    # ------------------------------------------------------------------
    def model_state_for(self, client: int) -> Dict[str, torch.Tensor]:
        expert_id = int(self.assignment.get(int(client), 0))
        return self.experts[expert_id].clone_state()

    def global_state(self) -> Dict[str, torch.Tensor]:
        return self.experts[0].clone_state()

    def active_expert_ids(self) -> List[int]:
        return sorted(e.expert_id for e in self.experts.values() if e.active)

    def assignments_by_expert(self) -> Dict[int, List[int]]:
        result: Dict[int, List[int]] = {}
        for client, expert in sorted(self.assignment.items()):
            result.setdefault(int(expert), []).append(int(client))
        return result


# ---------------------------------------------------------------------------
# FedCCFA baseline server (classifier clustering + feature alignment)
# ---------------------------------------------------------------------------


class FedCCFAServer(Server):
    """Server-side FedCCFA logic operating on the shared manifest protocol.

    Representation parameters (``backbone.*``) are globally aggregated.
    Classifier parameters (``head.*``) are personalized per client and clustered
    per label using the Madd distance from the official implementation.
    """

    def __init__(
        self,
        input_shape: Sequence[int],
        num_classes: int,
        seed: int,
        config: Mapping[str, Any],
        num_clients: int,
    ) -> None:
        super().__init__(input_shape, num_classes, seed, config)
        self.num_clients = int(num_clients)
        self.fedccfa_cfg = dict(config.get("fedccfa", {}))
        self.global_backbone_state = {
            k: v.detach().cpu().clone()
            for k, v in self.s0_state.items()
            if k.startswith("backbone.")
        }
        self.init_head_state = {
            k: v.detach().cpu().clone()
            for k, v in self.s0_state.items()
            if k.startswith("head.")
        }
        self.client_heads: Dict[int, Dict[str, torch.Tensor]] = {
            client: {k: v.clone() for k, v in self.init_head_state.items()}
            for client in range(self.num_clients)
        }
        self.global_protos: List[torch.Tensor | None] = [None] * int(num_classes)
        self.assignment = {client: 0 for client in range(self.num_clients)}

    def model_state_for(self, client: int) -> Dict[str, torch.Tensor]:
        state = {k: v.detach().cpu().clone() for k, v in self.global_backbone_state.items()}
        head = self.client_heads.get(int(client), self.init_head_state)
        state.update({k: v.detach().cpu().clone() for k, v in head.items()})
        return state

    def global_state(self) -> Dict[str, torch.Tensor]:
        state = {k: v.detach().cpu().clone() for k, v in self.global_backbone_state.items()}
        state.update({k: v.detach().cpu().clone() for k, v in self.init_head_state.items()})
        return state

    def active_expert_ids(self) -> List[int]:
        return [0]

    def assignments_by_expert(self) -> Dict[int, List[int]]:
        return {0: list(range(self.num_clients))}

    def aggregate_representation(self, results: Sequence[Any]) -> Dict[str, Any]:
        if not results:
            return {"event": "fedccfa_aggregate_rep", "updated": False}
        total = float(sum(max(1, int(r.n_samples)) for r in results))
        for key, base_value in self.global_backbone_state.items():
            acc = None
            for result in results:
                value = result.backbone_state[key].to(torch.float32)
                if acc is None:
                    acc = torch.zeros_like(value)
                acc.add_(value, alpha=float(max(1, int(result.n_samples))))
            if acc is not None:
                self.global_backbone_state[key] = (acc / total).to(dtype=base_value.dtype).clone()
        return {
            "event": "fedccfa_aggregate_rep",
            "updated": True,
            "num_clients": len(results),
            "total_samples": int(total),
        }

    def aggregate_prototypes(self, results: Sequence[Any]) -> Dict[str, Any]:
        weights_mode = str(self.fedccfa_cfg.get("weights", "uniform"))
        for label in range(self.num_classes):
            contributors = [
                r
                for r in results
                if label in r.local_protos and int(r.label_distribution[label]) > 0
            ]
            if not contributors:
                continue
            if weights_mode == "uniform":
                proto = torch.stack([r.local_protos[label] for r in contributors]).to(torch.float32).mean(dim=0)
            else:
                total_weight = float(sum(int(r.label_distribution[label]) for r in contributors))
                proto = torch.zeros_like(contributors[0].local_protos[label], dtype=torch.float32)
                for r in contributors:
                    proto.add_(r.local_protos[label].to(torch.float32), alpha=float(int(r.label_distribution[label])) / max(1.0, total_weight))
            self.global_protos[label] = proto.detach().cpu()
        return {"event": "fedccfa_aggregate_protos", "labels": sum(p is not None for p in self.global_protos)}

    @staticmethod
    def _madd(vecs: Sequence[np.ndarray]) -> np.ndarray:
        num = len(vecs)
        res = np.zeros((num, num), dtype=np.float64)
        if num <= 1:
            return res
        norms = [float(np.linalg.norm(v)) for v in vecs]

        def cos_sim(a: np.ndarray, b: np.ndarray, na: float, nb: float) -> float:
            if na == 0 or nb == 0:
                return 0.0
            return float(np.dot(a, b) / (na * nb))

        if num == 2:
            dist = 1.0 - cos_sim(vecs[0], vecs[1], norms[0], norms[1])
            res[0, 1] = res[1, 0] = dist
            return res
        for i in range(num):
            for j in range(i + 1, num):
                dist = 0.0
                for z in range(num):
                    if z == i or z == j:
                        continue
                    dist += abs(
                        cos_sim(vecs[i], vecs[z], norms[i], norms[z])
                        - cos_sim(vecs[j], vecs[z], norms[j], norms[z])
                    )
                res[i, j] = res[j, i] = dist / max(1, num - 2)
        return res

    def merge_classifiers(self, results: Sequence[Any]) -> Dict[str, Any]:
        weights_mode = str(self.fedccfa_cfg.get("weights", "uniform"))
        eps = float(self.fedccfa_cfg.get("eps", 0.1))
        new_heads = {
            int(r.client_id): {k: v.detach().cpu().clone() for k, v in r.trained_head.items()}
            for r in results
        }
        proto_updates: Dict[int, Dict[int, torch.Tensor]] = {
            int(r.client_id): {} for r in results
        }
        stats = {
            "event": "fedccfa_merge_classifiers",
            "labels_clustered": 0,
            "label_clusters": 0,
            "clients_in_merges": 0,
            "download_bytes": 0,
            "download_objects": 0,
        }
        for label in range(self.num_classes):
            contributors = [
                r
                for r in results
                if int(r.label_distribution[label]) > 0 and label in r.local_protos
            ]
            if len(contributors) < 2:
                continue
            vecs: List[np.ndarray] = []
            for r in contributors:
                weight = r.balanced_head["head.weight"][label].detach().cpu().numpy().ravel()
                bias = r.balanced_head["head.bias"][label].detach().cpu().numpy().ravel()
                vecs.append(np.concatenate([weight, bias]))
            dist = self._madd(vecs)
            labels = DBSCAN(eps=eps, min_samples=1, metric="precomputed").fit_predict(dist)
            for cluster_id in sorted(set(int(v) for v in labels)):
                if cluster_id < 0:
                    continue
                idxs = np.where(labels == cluster_id)[0]
                if len(idxs) <= 1:
                    continue
                members = [contributors[int(i)] for i in idxs]
                if weights_mode == "uniform":
                    agg_w = torch.stack(
                        [m.balanced_head["head.weight"][label].to(torch.float32) for m in members]
                    ).mean(dim=0)
                    agg_b = torch.stack(
                        [m.balanced_head["head.bias"][label].to(torch.float32) for m in members]
                    ).mean(dim=0)
                    agg_proto = torch.stack(
                        [m.local_protos[label].to(torch.float32) for m in members]
                    ).mean(dim=0)
                else:
                    total_weight = float(sum(int(m.label_distribution[label]) for m in members))
                    agg_w = torch.zeros_like(members[0].balanced_head["head.weight"][label], dtype=torch.float32)
                    agg_b = torch.zeros_like(members[0].balanced_head["head.bias"][label], dtype=torch.float32)
                    agg_proto = torch.zeros_like(members[0].local_protos[label], dtype=torch.float32)
                    for m in members:
                        alpha = float(int(m.label_distribution[label])) / max(1.0, total_weight)
                        agg_w.add_(m.balanced_head["head.weight"][label].to(torch.float32), alpha=alpha)
                        agg_b.add_(m.balanced_head["head.bias"][label].to(torch.float32), alpha=alpha)
                        agg_proto.add_(m.local_protos[label].to(torch.float32), alpha=alpha)
                label_download = (
                    int(agg_w.numel() * agg_w.element_size())
                    + int(agg_b.numel() * agg_b.element_size())
                    + int(agg_proto.numel() * agg_proto.element_size())
                )
                for member in members:
                    cid = int(member.client_id)
                    head = new_heads[cid]
                    head["head.weight"][label] = agg_w.to(dtype=head["head.weight"].dtype).clone()
                    head["head.bias"][label] = agg_b.to(dtype=head["head.bias"].dtype).clone()
                    proto_updates[cid][label] = agg_proto.detach().cpu().clone()
                    stats["download_bytes"] += label_download
                    stats["download_objects"] += 1
                stats["labels_clustered"] += 1
                stats["label_clusters"] += 1
                stats["clients_in_merges"] += len(members)
        return {
            "new_heads": new_heads,
            "proto_updates": proto_updates,
            "stats": stats,
        }
