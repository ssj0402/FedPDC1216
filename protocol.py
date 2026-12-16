"""Data protocol for FedPDC.

This module is the *only* producer of experiment inputs.  A manifest is built
once, hashed, stored read-only, and then consumed identically by every method.
No method may regenerate client shards or participant lists from a seed.

Visibility contract
-------------------
Algorithm code (topology / server / run) may only ask for:

  * ``manifest.participants_for(round)``
  * ``manifest.client_indices(round, client)`` / ``get_client_data``
  * ``manifest.eval_client_ids`` / ``get_eval_data``

The real drift schedule is intentionally *not* exposed by the ``Manifest``
object.  Post-hoc analysis must call ``open_drift_schedule_for_analysis`` which
is explicit in its name and never imported by the refresh path.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

MANIFEST_FORMAT = 2
HASH_FIELD = "content_hash"


class ProtocolError(RuntimeError):
    """Raised when a manifest or the data protocol is violated."""


# ---------------------------------------------------------------------------
# canonical hashing helpers
# ---------------------------------------------------------------------------


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _without_hash(payload: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in payload.items() if k != HASH_FIELD}


# ---------------------------------------------------------------------------
# dataset loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    split: str
    x: np.ndarray
    y: np.ndarray
    num_classes: int
    input_shape: Tuple[int, int, int]

    def __len__(self) -> int:
        return int(self.y.shape[0])


_DATASET_CACHE: Dict[str, DatasetBundle] = {}


def _synthetic_bundle(spec: Mapping[str, Any], split: str) -> DatasetBundle:
    if split not in {"train", "test"}:
        raise ValueError(f"unknown split {split!r}")
    seed = int(spec["seed"])
    num_classes = int(spec.get("num_classes", 10))
    channels = int(spec.get("channels", 3))
    height = int(spec.get("height", 16))
    width = int(spec.get("width", 16))
    total = int(spec[f"num_{split}"])
    noise = float(spec.get("noise", 1.0))
    separation = float(spec.get("separation", 2.2))

    proto_rng = np.random.default_rng(seed)
    proto = proto_rng.normal(size=(num_classes, channels, height, width)).astype(np.float32)
    proto *= separation

    sample_rng = np.random.default_rng(seed + (0 if split == "train" else 7919))
    counts = np.full(num_classes, total // num_classes, dtype=np.int64)
    counts[: total % num_classes] += 1
    labels = np.repeat(np.arange(num_classes, dtype=np.int64), counts)
    sample_rng.shuffle(labels)
    x = proto[labels] + sample_rng.normal(size=(total, channels, height, width)).astype(np.float32) * noise
    return DatasetBundle(
        name="synthetic",
        split=split,
        x=x.astype(np.float32),
        y=labels.astype(np.int64),
        num_classes=num_classes,
        input_shape=(channels, height, width),
    )


def _torchvision_bundle(spec: Mapping[str, Any], split: str) -> DatasetBundle:
    try:
        from torchvision import datasets  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise ProtocolError("torchvision is required for real datasets") from exc

    name = str(spec["name"]).lower()
    root = str(spec.get("root", "data"))
    download = bool(spec.get("download", False))
    factory = {
        "cifar10": datasets.CIFAR10,
        "cifar100": datasets.CIFAR100,
        "fashionmnist": datasets.FashionMNIST,
        "mnist": datasets.MNIST,
    }.get(name)
    if factory is None:
        raise ProtocolError(f"unsupported dataset {name!r}")
    is_train = split == "train"
    ds = factory(root=root, train=is_train, download=download)
    raw = np.asarray(ds.data, dtype=np.float32) / 255.0
    raw = (raw - 0.5) / 0.5
    if raw.ndim == 4 and raw.shape[-1] in (1, 3):
        raw = raw.transpose(0, 3, 1, 2)
    elif raw.ndim == 3:
        raw = raw[:, None, :, :]
    labels = np.asarray(ds.targets, dtype=np.int64)
    num_classes = 100 if name == "cifar100" else 10
    return DatasetBundle(
        name=name,
        split=split,
        x=np.ascontiguousarray(raw.astype(np.float32)),
        y=labels,
        num_classes=num_classes,
        input_shape=tuple(int(v) for v in raw.shape[1:]),
    )


def load_dataset(spec: Mapping[str, Any], split: str) -> DatasetBundle:
    """Load a split deterministically.  The same spec always yields the same data."""
    key = canonical_json({"spec": dict(spec), "split": split})
    if key not in _DATASET_CACHE:
        name = str(spec.get("name", "synthetic")).lower()
        if name == "synthetic":
            _DATASET_CACHE[key] = _synthetic_bundle(spec, split)
        else:
            _DATASET_CACHE[key] = _torchvision_bundle(spec, split)
    return _DATASET_CACHE[key]


# ---------------------------------------------------------------------------
# manifest construction
# ---------------------------------------------------------------------------


def _phase_for(phases: Sequence[Mapping[str, Any]], round_idx: int) -> Mapping[str, Any]:
    for phase in phases:
        if int(phase["start_round"]) <= round_idx <= int(phase["end_round"]):
            return phase
    raise ProtocolError(f"round {round_idx} is not covered by any phase")


def _sample_indices(
    rng: np.random.Generator,
    pools: Sequence[np.ndarray],
    size: int,
) -> List[int]:
    pool = np.concatenate([np.asarray(p, dtype=np.int64) for p in pools]) if pools else np.empty(0, dtype=np.int64)
    if pool.size == 0:
        raise ProtocolError("empty class pool while sampling client shard")
    replace = pool.size < size
    chosen = rng.choice(pool, size=size, replace=replace)
    return sorted(int(v) for v in chosen)


def build_manifest(protocol_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Build the complete immutable manifest from a protocol config."""
    seed = int(protocol_cfg["seed"])
    rounds = int(protocol_cfg["rounds"])
    num_clients = int(protocol_cfg["num_clients"])
    per_round = int(protocol_cfg.get("participants_per_round", max(1, num_clients // 4)))
    shard_size = int(protocol_cfg.get("shard_size", 200))
    num_groups = int(protocol_cfg.get("num_groups", 4))
    drift_rounds = [int(r) for r in protocol_cfg.get("drift_rounds", [])]
    drift_clients = int(protocol_cfg.get("drift_clients_per_round", max(1, num_clients // 10)))
    eval_client_count = int(protocol_cfg.get("eval_clients", min(20, num_clients)))
    eval_samples = int(protocol_cfg.get("eval_samples_per_client", 100))
    dataset_spec = dict(protocol_cfg["dataset"])

    train = load_dataset(dataset_spec, "train")
    test = load_dataset(dataset_spec, "test")
    num_classes = int(train.num_classes)
    if num_groups < 1:
        raise ProtocolError("num_groups must be >= 1")
    if num_groups > num_classes:
        raise ProtocolError("num_groups cannot exceed the number of classes")
    if per_round > num_clients:
        raise ProtocolError("participants_per_round cannot exceed num_clients")
    if eval_client_count > num_clients:
        raise ProtocolError("eval_clients cannot exceed num_clients")

    class_indices: List[np.ndarray] = [
        np.flatnonzero(train.y == cls).astype(np.int64) for cls in range(num_classes)
    ]
    test_class_indices: List[np.ndarray] = [
        np.flatnonzero(test.y == cls).astype(np.int64) for cls in range(num_classes)
    ]
    class_group = {cls: cls % num_groups for cls in range(num_classes)}
    group_pools: Dict[int, List[np.ndarray]] = {g: [] for g in range(num_groups)}
    test_group_pools: Dict[int, List[np.ndarray]] = {g: [] for g in range(num_groups)}
    for cls, group in class_group.items():
        group_pools[group].append(class_indices[cls])
        test_group_pools[group].append(test_class_indices[cls])

    # Base group per client, then deterministic group switches at drift rounds.
    group_of = {client: client % num_groups for client in range(num_clients)}
    phase_changes: Dict[int, List[Tuple[int, int]]] = {client: [] for client in range(num_clients)}
    drift_events: List[Dict[str, Any]] = []
    for round_idx in sorted(set(drift_rounds)):
        rng = np.random.default_rng(seed + 101 * round_idx + 17)
        candidates = np.arange(num_clients, dtype=np.int64)
        rng.shuffle(candidates)
        chosen = [int(c) for c in candidates[:drift_clients]]
        event_clients = []
        for client in chosen:
            old_group = group_of[client]
            if num_groups == 1:
                new_group = 0
            else:
                offset = int(rng.integers(1, num_groups))
                new_group = (old_group + offset) % num_groups
            group_of[client] = new_group
            phase_changes[client].append((round_idx, new_group))
            event_clients.append(
                {"client": client, "old_group": old_group, "new_group": new_group}
            )
        drift_events.append({"round": round_idx, "clients": event_clients})

    client_phases: Dict[str, List[Dict[str, Any]]] = {}
    for client in range(num_clients):
        changes = phase_changes[client]
        starts = [(1, client % num_groups)] + changes
        phases: List[Dict[str, Any]] = []
        for idx, (start, group) in enumerate(starts):
            end = (starts[idx + 1][0] - 1) if idx + 1 < len(starts) else rounds
            if start > end:
                continue
            rng = np.random.default_rng(seed + 100003 * (client + 1) + 1009 * start)
            indices = _sample_indices(rng, group_pools[group], shard_size)
            phases.append(
                {
                    "start_round": int(start),
                    "end_round": int(end),
                    "group": int(group),
                    "classes": sorted(cls for cls, g in class_group.items() if g == group),
                    "indices": indices,
                }
            )
        client_phases[str(client)] = phases

    # Participant list: materialised once, never re-drawn at runtime.
    participants: List[List[int]] = [[]]
    for round_idx in range(1, rounds + 1):
        rng = np.random.default_rng(seed + 700001 * round_idx + 31)
        participants.append(sorted(int(c) for c in rng.choice(num_clients, size=per_round, replace=False)))

    # Fixed evaluation roster and fixed evaluation samples.
    eval_rng = np.random.default_rng(seed + 900001)
    eval_client_ids = sorted(int(c) for c in eval_rng.choice(num_clients, size=eval_client_count, replace=False))
    # Evaluation follows each fixed client's *current* test distribution.
    # The roster is frozen, but the held-out phase moves with the client's data.
    eval_sets: Dict[str, Dict[str, Any]] = {}
    eval_phases: Dict[str, List[Dict[str, Any]]] = {}
    for client in eval_client_ids:
        phases = client_phases[str(client)]
        entries: List[Dict[str, Any]] = []
        for phase in phases:
            start = int(phase["start_round"])
            group = int(phase["group"])
            rng = np.random.default_rng(seed + 130003 * (client + 1) + 1009 * start)
            pools = test_group_pools[group]
            size = min(eval_samples, int(test.y.shape[0]))
            chosen = _sample_indices(rng, pools, size)
            entries.append(
                {
                    "start_round": int(phase["start_round"]),
                    "end_round": int(phase["end_round"]),
                    "group": group,
                    "indices": chosen,
                    "labels": [int(test.y[i]) for i in chosen],
                }
            )
        eval_phases[str(client)] = entries
        first = entries[0]
        eval_sets[str(client)] = {
            "indices": list(first["indices"]),
            "labels": list(first["labels"]),
        }

    payload: Dict[str, Any] = {
        "format_version": MANIFEST_FORMAT,
        "seed": seed,
        "rounds": rounds,
        "num_clients": num_clients,
        "participants_per_round": per_round,
        "shard_size": shard_size,
        "num_groups": num_groups,
        "dataset": dataset_spec,
        "num_classes": num_classes,
        "input_shape": [int(v) for v in train.input_shape],
        "client_phases": client_phases,
        "participants": participants,
        "eval_client_ids": eval_client_ids,
        "eval_sets": eval_sets,
        "eval_phases": eval_phases,
        # Analysis-only payload.  Kept in the file for reproducibility, but not
        # reachable through Manifest public accessors.
        "drift_events": drift_events,
        "train_size": int(train.y.shape[0]),
        "test_size": int(test.y.shape[0]),
    }
    payload[HASH_FIELD] = sha256_json(payload)
    return payload


def save_manifest(payload: Mapping[str, Any], path: str | os.PathLike[str], overwrite: bool = False) -> str:
    """Atomically write a manifest and make it read-only.  Returns its hash."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise ProtocolError(f"manifest already exists (immutable): {target}")
    body = dict(payload)
    if HASH_FIELD not in body:
        body[HASH_FIELD] = sha256_json(body)
    if body[HASH_FIELD] != sha256_json(_without_hash(body)):
        raise ProtocolError("manifest content_hash does not match its payload")
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(body, handle, sort_keys=True, indent=2)
            handle.write("\n")
        os.replace(tmp_name, target)
        os.chmod(target, 0o444)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return str(body[HASH_FIELD])


def load_or_create_manifest(
    protocol_cfg: Mapping[str, Any],
    path: str | os.PathLike[str],
) -> "Manifest":
    target = Path(path)
    if target.exists():
        return Manifest.load(target)
    payload = build_manifest(protocol_cfg)
    try:
        save_manifest(payload, target)
    except ProtocolError:
        # Another process may have won the creation race.  Because manifests
        # are deterministic, loading the winner is the correct behaviour.
        if not target.exists():
            raise
    return Manifest.load(target)


# ---------------------------------------------------------------------------
# Manifest runtime view
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Manifest:
    payload: Mapping[str, Any] = field(repr=False)
    path: str
    content_hash: str
    _drift_schedule: List[Dict[str, Any]] = field(
        default_factory=list, repr=False, compare=False
    )
    _client_phases: Mapping[str, Any] = field(
        default_factory=dict, repr=False, compare=False
    )
    _eval_phases: Mapping[str, Any] = field(
        default_factory=dict, repr=False, compare=False
    )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "Manifest":
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if int(raw.get("format_version", -1)) != MANIFEST_FORMAT:
            raise ProtocolError("unsupported manifest format_version")
        stored = raw.get(HASH_FIELD)
        if stored != sha256_json(_without_hash(raw)):
            raise ProtocolError(f"manifest hash mismatch: {path}")
        # Remove the true drift schedule *and* phase boundaries from the
        # algorithm-facing payload.  Both remain reachable only through private
        # accessors used by the data protocol / explicit analysis entry point.
        analysis_drift = raw.get("drift_events", [])
        phases = raw.get("client_phases", {})
        eval_phases = raw.get("eval_phases", {})
        payload = {
            k: v
            for k, v in raw.items()
            if k not in {"drift_events", "client_phases", "eval_phases"}
        }
        return cls(
            payload=payload,
            path=str(path),
            content_hash=str(stored),
            _drift_schedule=analysis_drift,
            _client_phases=phases,
            _eval_phases=eval_phases,
        )

    # ---- algorithm-safe accessors ----------------------------------------
    @property
    def seed(self) -> int:
        return int(self.payload["seed"])

    @property
    def rounds(self) -> int:
        return int(self.payload["rounds"])

    @property
    def num_clients(self) -> int:
        return int(self.payload["num_clients"])

    @property
    def num_classes(self) -> int:
        return int(self.payload["num_classes"])

    @property
    def dataset_spec(self) -> Mapping[str, Any]:
        return self.payload["dataset"]

    @property
    def input_shape(self) -> Tuple[int, int, int]:
        return tuple(int(v) for v in self.payload["input_shape"])

    def participants_for(self, round_idx: int) -> Tuple[int, ...]:
        return tuple(int(c) for c in self.payload["participants"][round_idx])

    def all_participants(self) -> Tuple[int, ...]:
        seen = set()
        for round_idx in range(1, self.rounds + 1):
            seen.update(self.participants_for(round_idx))
        return tuple(sorted(seen))

    def client_indices(self, round_idx: int, client: int) -> Tuple[int, ...]:
        phases = self._client_phases[str(client)]
        phase = _phase_for(phases, round_idx)
        return tuple(int(i) for i in phase["indices"])

    def client_classes(self, round_idx: int, client: int) -> Tuple[int, ...]:
        phases = self._client_phases[str(client)]
        phase = _phase_for(phases, round_idx)
        return tuple(int(c) for c in phase["classes"])

    def get_client_data(self, round_idx: int, client: int) -> Tuple[np.ndarray, np.ndarray]:
        bundle = load_dataset(self.dataset_spec, "train")
        indices = np.asarray(self.client_indices(round_idx, client), dtype=np.int64)
        return bundle.x[indices], bundle.y[indices]

    @property
    def eval_client_ids(self) -> Tuple[int, ...]:
        return tuple(int(c) for c in self.payload["eval_client_ids"])

    def get_eval_data(self, client: int, round_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        bundle = load_dataset(self.dataset_spec, "test")
        phases = self._eval_phases[str(client)]
        entry = _phase_for(phases, round_idx)
        indices = np.asarray(entry["indices"], dtype=np.int64)
        return bundle.x[indices], np.asarray(entry["labels"], dtype=np.int64)

    def eval_classes(self, client: int, round_idx: int) -> Tuple[int, ...]:
        phases = self._eval_phases[str(client)]
        entry = _phase_for(phases, round_idx)
        return tuple(sorted({int(label) for label in entry["labels"]}))

    def num_test_samples(self) -> int:
        return int(self.payload["test_size"])

    # ---- forbidden-by-convention analysis API ----------------------------
    def _analysis_drift_events(self) -> List[Dict[str, Any]]:
        """Private: do not call from refresh/server code."""
        return json.loads(json.dumps(self._drift_schedule))


def open_drift_schedule_for_analysis(manifest: Manifest) -> List[Dict[str, Any]]:
    """Explicit post-hoc entry point.  Never import this in topology.py/run loop."""
    return manifest._analysis_drift_events()


# ---------------------------------------------------------------------------
# small utilities shared with the rest of the project
# ---------------------------------------------------------------------------


def descriptor_from_labels(labels: Iterable[int], num_classes: int) -> np.ndarray:
    hist = np.zeros(num_classes, dtype=np.float64)
    for label in labels:
        hist[int(label)] += 1.0
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist.astype(np.float32)


def ensure_manifest(protocol_cfg: Mapping[str, Any], path: str | os.PathLike[str]) -> Manifest:
    return load_or_create_manifest(protocol_cfg, path)
