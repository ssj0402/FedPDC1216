"""Client-side descriptor generation and local optimisation.

Parameter ownership is explicit:

* downloaded keys  : the subset the server is allowed to send this round
* trained keys     : all model parameters are optimised locally
* uploaded keys    : the subset the server is allowed to receive
* local-only state : SGD momentum, RNG state and the client's private model
                     cache; never serialised into an upload message.

Every comparator (A/B/C/P) calls the *same* ``FedClient.train`` implementation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from protocol import descriptor_from_labels


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


class SmallCNN(nn.Module):
    """Small GroupNorm CNN shared by every expert and every comparator."""

    def __init__(self, input_shape: Sequence[int], num_classes: int, width: int = 32):
        super().__init__()
        channels = int(input_shape[0])
        self.input_shape = tuple(int(v) for v in input_shape)
        self.num_classes = int(num_classes)
        self.backbone = nn.Sequential(
            nn.Conv2d(channels, width, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, width), num_channels=width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, width * 2), num_channels=width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.feature_dim = width * 2 * 4
        self.head = nn.Linear(self.feature_dim, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)
        return z.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class _BasicBlockGN(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(num_groups=min(8, planes), num_channels=planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups=min(8, planes), num_channels=planes)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups=min(8, planes), num_channels=planes),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet18GN(nn.Module):
    """ResNet-18 with GroupNorm, matching the CIFAR reference backbone style."""

    def __init__(self, input_shape: Sequence[int], num_classes: int, width: int = 64):
        super().__init__()
        channels = int(input_shape[0])
        self.input_shape = tuple(int(v) for v in input_shape)
        self.num_classes = int(num_classes)
        self.width = int(width)
        self.inplanes = self.width
        conv1 = nn.Conv2d(channels, self.width, kernel_size=3, stride=1, padding=1, bias=False)
        norm1 = nn.GroupNorm(num_groups=min(8, self.width), num_channels=self.width)
        relu = nn.ReLU(inplace=True)
        layer1 = self._layer(self.width, blocks=2, stride=1)
        layer2 = self._layer(self.width * 2, blocks=2, stride=2)
        layer3 = self._layer(self.width * 4, blocks=2, stride=2)
        layer4 = self._layer(self.width * 8, blocks=2, stride=2)
        pool = nn.AdaptiveAvgPool2d((1, 1))
        self.backbone = nn.Sequential(
            conv1, norm1, relu, layer1, layer2, layer3, layer4, pool
        )
        self.feature_dim = self.width * 8
        self.head = nn.Linear(self.feature_dim, self.num_classes)

    def _layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [_BasicBlockGN(self.inplanes, planes, stride=stride)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(_BasicBlockGN(self.inplanes, planes, stride=1))
        return nn.Sequential(*layers)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(
    input_shape: Sequence[int],
    num_classes: int,
    seed: int,
    arch: str = "smallcnn",
    width: int | None = None,
) -> nn.Module:
    """Deterministically initialise a model without leaking RNG state."""
    arch = str(arch).lower()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        if arch in {"smallcnn", "cnn", "small_cnn"}:
            model = SmallCNN(input_shape, num_classes, width=32 if width is None else int(width))
        elif arch in {"resnet18", "resnet18_gn"}:
            model = ResNet18GN(input_shape, num_classes, width=64 if width is None else int(width))
        else:
            raise ValueError(f"unknown model arch {arch!r}")
    return model


def select_keys(state: Mapping[str, torch.Tensor], scopes: Sequence[str]) -> Dict[str, torch.Tensor]:
    if not scopes:
        return {}
    selected: Dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if any(name == scope or name.startswith(scope + ".") for scope in scopes):
            selected[name] = value.detach().cpu().clone()
    return selected


def merge_state(
    base: Mapping[str, torch.Tensor],
    updates: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    merged = {k: v.detach().cpu().clone() for k, v in base.items()}
    for key, value in updates.items():
        merged[key] = value.detach().cpu().clone()
    return merged


def blend_states(
    states: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
) -> Dict[str, torch.Tensor]:
    if not states:
        raise ValueError("blend_states needs at least one state")
    if len(states) != len(weights):
        raise ValueError("states and weights must have equal length")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("blend weights must sum to a positive value")
    normalised = [float(w) / total for w in weights]
    common = set(states[0].keys())
    for state in states[1:]:
        common &= set(state.keys())
    blended: Dict[str, torch.Tensor] = {}
    for key in sorted(common):
        acc = torch.zeros_like(states[0][key], dtype=torch.float32)
        for state, weight in zip(states, normalised):
            acc.add_(state[key].to(torch.float32), alpha=weight)
        blended[key] = acc
    return blended


def tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, Mapping):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(v) for v in value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, (int, float, bool, np.generic)):
        return int(np.asarray(value).nbytes)
    return 0


def _state_digest(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode("utf-8"))
        tensor = state[key].detach().cpu().contiguous()
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def state_hash(state: Mapping[str, torch.Tensor]) -> str:
    return _state_digest(state)


# ---------------------------------------------------------------------------
# descriptors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClientDescriptor:
    client_id: int
    collected_round: int
    kind: str
    vector: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "vector", np.asarray(self.vector, dtype=np.float64))


def make_descriptor(
    client_id: int,
    round_idx: int,
    x: np.ndarray,
    y: np.ndarray,
    kind: str,
    num_classes: int,
    model_state: Mapping[str, torch.Tensor] | None = None,
    input_shape: Sequence[int] | None = None,
    arch: str = "smallcnn",
    width: int | None = None,
    device: str | torch.device = "cpu",
) -> ClientDescriptor:
    if kind == "label_hist":
        vector = descriptor_from_labels(y, num_classes)
    elif kind == "feature":
        if model_state is None or input_shape is None:
            raise ValueError("feature descriptors need a model state and input shape")
        model = build_model(input_shape, num_classes, seed=0, arch=arch, width=width)
        model.load_state_dict(model_state, strict=True)
        model.to(device).eval()
        with torch.no_grad():
            batch = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
            feats = model.features(batch).detach().cpu().numpy().astype(np.float64)
        vector = feats.mean(axis=0)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
    else:
        raise ValueError(f"unknown descriptor kind {kind!r}")
    return ClientDescriptor(
        client_id=int(client_id),
        collected_round=int(round_idx),
        kind=str(kind),
        vector=np.asarray(vector, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# local optimisation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalTrainConfig:
    epochs: int = 1
    batch_size: int = 32
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 0.0
    proximal_mu: float = 0.0
    seed: int = 0


@dataclass
class ClientResult:
    client_id: int
    uploaded_state: Dict[str, torch.Tensor]
    n_samples: int
    num_batches: int
    loss: float
    descriptor: ClientDescriptor | None
    upload_bytes: int = 0


class FedClient:
    """One simulated client with persistent private state."""

    def __init__(
        self,
        client_id: int,
        input_shape: Sequence[int],
        num_classes: int,
        arch: str = "smallcnn",
        width: int | None = None,
    ):
        self.client_id = int(client_id)
        self.input_shape = tuple(int(v) for v in input_shape)
        self.num_classes = int(num_classes)
        self.arch = str(arch)
        self.width = width
        self.model_state: Dict[str, torch.Tensor] | None = None
        self.local_optimizer_state: Dict[str, torch.Tensor] = {}
        self.last_start_states: int = 0

    def set_start_model(
        self,
        states: Sequence[Mapping[str, torch.Tensor]],
        weights: Sequence[float] | None = None,
    ) -> None:
        if not states:
            raise ValueError("client start model needs at least one state")
        if len(states) == 1:
            incoming = {k: v.detach().cpu().clone() for k, v in states[0].items()}
        else:
            incoming = blend_states(states, weights or [1.0] * len(states))
        if self.model_state is None:
            self.model_state = incoming
        else:
            self.model_state = merge_state(self.model_state, incoming)
        self.last_start_states = len(states)

    def _optimise(
        self,
        model: nn.Module,
        x: np.ndarray,
        y: np.ndarray,
        cfg: LocalTrainConfig,
        round_idx: int,
        device: torch.device,
    ) -> Tuple[float, int]:
        x_t = torch.from_numpy(np.asarray(x, dtype=np.float32))
        y_t = torch.from_numpy(np.asarray(y, dtype=np.int64))
        n = int(y_t.shape[0])
        if n == 0:
            raise ValueError(f"client {self.client_id} received an empty batch")
        model.train()
        ref_params = None
        if cfg.proximal_mu > 0:
            ref_params = {name: p.detach().clone() for name, p in model.named_parameters()}
        total_loss = 0.0
        total_batches = 0
        rng = np.random.default_rng(
            cfg.seed + 1000003 * (self.client_id + 1) + 7919 * round_idx
        )
        for _ in range(cfg.epochs):
            order = rng.permutation(n)
            for start in range(0, n, cfg.batch_size):
                idx = order[start : start + cfg.batch_size]
                bx = x_t[idx].to(device)
                by = y_t[idx].to(device)
                model.zero_grad(set_to_none=True)
                logits = model(bx)
                loss = F.cross_entropy(logits, by)
                if ref_params is not None:
                    prox = torch.zeros((), device=device)
                    for name, param in model.named_parameters():
                        prox = prox + torch.sum((param - ref_params[name]) ** 2)
                    loss = loss + 0.5 * cfg.proximal_mu * prox
                loss.backward()
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if param.grad is None:
                            continue
                        grad = param.grad.detach()
                        velocity = self.local_optimizer_state.get(name)
                        if velocity is None:
                            velocity = torch.zeros_like(grad, device="cpu")
                        velocity = velocity.to(device) * cfg.momentum + grad
                        self.local_optimizer_state[name] = velocity.detach().cpu()
                        update = velocity
                        if cfg.weight_decay:
                            update = update + cfg.weight_decay * param.detach()
                        param.add_(update, alpha=-cfg.lr)
                total_loss += float(loss.detach().cpu())
                total_batches += 1
        return total_loss / max(1, total_batches), total_batches

    def train(
        self,
        round_idx: int,
        x: np.ndarray,
        y: np.ndarray,
        train_cfg: LocalTrainConfig,
        upload_scopes: Sequence[str],
        descriptor_cfg: Mapping[str, Any] | None = None,
        device: str | torch.device = "cpu",
    ) -> ClientResult:
        if self.model_state is None:
            raise RuntimeError(f"client {self.client_id} has no start model")
        dev = torch.device(device)
        model = build_model(
            self.input_shape, self.num_classes, seed=0, arch=self.arch, width=self.width
        )
        model.load_state_dict(self.model_state, strict=True)
        model.to(dev)
        loss, num_batches = self._optimise(model, x, y, train_cfg, round_idx, dev)
        full_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.model_state = full_state
        uploaded = select_keys(full_state, upload_scopes)

        descriptor = None
        if descriptor_cfg and bool(descriptor_cfg.get("enabled", True)):
            kind = str(descriptor_cfg.get("type", "label_hist"))
            descriptor = make_descriptor(
                client_id=self.client_id,
                round_idx=round_idx,
                x=x,
                y=y,
                kind=kind,
                num_classes=self.num_classes,
                model_state=full_state,
                input_shape=self.input_shape,
                arch=self.arch,
                width=self.width,
                device=dev,
            )
        return ClientResult(
            client_id=self.client_id,
            uploaded_state=uploaded,
            n_samples=int(len(y)),
            num_batches=int(num_batches),
            loss=float(loss),
            descriptor=descriptor,
            upload_bytes=tensor_bytes(uploaded),
        )

    def local_only_state_bytes(self) -> int:
        return tensor_bytes(self.local_optimizer_state)


# ---------------------------------------------------------------------------
# FedCCFA baseline client (adapted to the shared manifest protocol)
# ---------------------------------------------------------------------------


@dataclass
class FedCCFAClientResult:
    client_id: int
    backbone_state: Dict[str, torch.Tensor]
    balanced_head: Dict[str, torch.Tensor]
    trained_head: Dict[str, torch.Tensor]
    local_protos: Dict[int, torch.Tensor]
    label_distribution: np.ndarray
    proto_weight: float
    n_samples: int
    loss: float
    num_batches: int
    upload_bytes: int


class FedCCFAClient:
    """FedCCFA client: decoupled classifier/representation training + prototypes."""

    def __init__(
        self,
        client_id: int,
        input_shape: Sequence[int],
        num_classes: int,
        init_head_state: Mapping[str, torch.Tensor],
        fedccfa_cfg: Mapping[str, Any],
        arch: str = "smallcnn",
        width: int | None = None,
        seed: int = 0,
    ):
        self.client_id = int(client_id)
        self.input_shape = tuple(int(v) for v in input_shape)
        self.num_classes = int(num_classes)
        self.arch = str(arch)
        self.width = width
        self.cfg = dict(fedccfa_cfg)
        self.seed = int(seed)
        self.init_head_state = {k: v.detach().cpu().clone() for k, v in init_head_state.items()}
        self.personalized_head = {k: v.detach().cpu().clone() for k, v in init_head_state.items()}
        self.global_protos: List[torch.Tensor | None] = [None] * self.num_classes
        self.local_protos: Dict[int, torch.Tensor] = {}
        self.label_distribution = np.zeros(self.num_classes, dtype=np.int64)
        self.proto_weight = 0.0

    def _build(self, backbone_state: Mapping[str, torch.Tensor], head_state: Mapping[str, torch.Tensor], device: torch.device) -> nn.Module:
        model = build_model(
            self.input_shape, self.num_classes, seed=0, arch=self.arch, width=self.width
        )
        state = {k: v.detach().cpu().clone() for k, v in backbone_state.items()}
        state.update({k: v.detach().cpu().clone() for k, v in head_state.items()})
        model.load_state_dict(state, strict=True)
        return model.to(device)

    @staticmethod
    def _backbone_of(model: nn.Module) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("backbone.")}

    @staticmethod
    def _head_of(model: nn.Module) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("head.")}

    @staticmethod
    def _iter_batches(
        x: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
    ) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
        order = rng.permutation(len(y))
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            yield x[idx], y[idx]

    @staticmethod
    def _balanced_indices(y: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
        labels = np.asarray(y, dtype=np.int64)
        classes = np.unique(labels)
        if len(classes) == 0:
            return np.arange(len(labels), dtype=np.int64)
        counts = [int((labels == c).sum()) for c in classes]
        size = min(min(counts), int(cap))
        if size <= 0:
            return np.arange(len(labels), dtype=np.int64)
        chosen: List[int] = []
        for cls in classes:
            idx = np.flatnonzero(labels == cls)
            chosen.extend(int(v) for v in rng.choice(idx, size=size, replace=False))
        out = np.asarray(chosen, dtype=np.int64)
        rng.shuffle(out)
        return out

    def _train_classifier(
        self,
        model: nn.Module,
        x: np.ndarray,
        y: np.ndarray,
        epochs: int,
        lr: float,
        batch_size: int,
        momentum: float,
        weight_decay: float,
        device: torch.device,
        rng: np.random.Generator,
    ) -> Tuple[float, int]:
        if epochs <= 0 or len(y) == 0:
            return 0.0, 0
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("head.")
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        x_t = torch.from_numpy(np.asarray(x, dtype=np.float32))
        y_t = torch.from_numpy(np.asarray(y, dtype=np.int64))
        model.train()
        loss_sum = 0.0
        batches = 0
        for _ in range(epochs):
            for bx, by in self._iter_batches(x_t, y_t, batch_size, rng):
                bx = bx.to(device)
                by = by.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model.head(model.features(bx))
                loss = F.cross_entropy(logits, by)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach().cpu())
                batches += 1
        return loss_sum / max(1, batches), batches

    def _train_representation(
        self,
        model: nn.Module,
        x: np.ndarray,
        y: np.ndarray,
        score_round: int,
        batch_size: int,
        momentum: float,
        weight_decay: float,
        device: torch.device,
        rng: np.random.Generator,
    ) -> Tuple[float, int]:
        epochs = int(self.cfg.get("rep_epochs", 5))
        lr = float(self.cfg.get("rep_lr", 0.01))
        if epochs <= 0 or len(y) == 0:
            return 0.0, 0
        for name, param in model.named_parameters():
            param.requires_grad = not name.startswith("head.")
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        x_t = torch.from_numpy(np.asarray(x, dtype=np.float32))
        y_t = torch.from_numpy(np.asarray(y, dtype=np.int64))
        penalize = str(self.cfg.get("penalize", "CL"))
        temperature = float(self.cfg.get("temperature", 0.1))
        proto_labels = [label for label, proto in enumerate(self.global_protos) if proto is not None]
        proto_tensor = (
            torch.stack([self.global_protos[label] for label in proto_labels]).to(device)
            if proto_labels
            else None
        )
        label_to_pos = {label: pos for pos, label in enumerate(proto_labels)}
        use_proto = (
            score_round >= 20
            and self.proto_weight != 0.0
            and proto_tensor is not None
        )
        model.train()
        loss_sum = 0.0
        batches = 0
        for _ in range(epochs):
            for bx, by in self._iter_batches(x_t, y_t, batch_size, rng):
                bx = bx.to(device)
                by = by.to(device)
                optimizer.zero_grad(set_to_none=True)
                features = model.features(bx)
                logits = model.head(features)
                loss = F.cross_entropy(logits, by)
                if use_proto:
                    labels_cpu = by.detach().cpu().tolist()
                    if all(int(label) in label_to_pos for label in labels_cpu):
                        if penalize == "L2":
                            targets = torch.stack(
                                [proto_tensor[label_to_pos[int(label)]] for label in labels_cpu]
                            ).to(device)
                            loss_proto = F.mse_loss(features, targets)
                        else:
                            cos = F.cosine_similarity(
                                features.unsqueeze(1), proto_tensor.unsqueeze(0), dim=2
                            )
                            target_pos = torch.tensor(
                                [label_to_pos[int(label)] for label in labels_cpu],
                                dtype=torch.long,
                                device=device,
                            )
                            loss_proto = F.cross_entropy(cos / max(1e-9, temperature), target_pos)
                        loss = loss + self.proto_weight * loss_proto
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach().cpu())
                batches += 1
        return loss_sum / max(1, batches), batches

    def _compute_local_protos(
        self, model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device
    ) -> Dict[int, torch.Tensor]:
        model.eval()
        x_t = torch.from_numpy(np.asarray(x, dtype=np.float32))
        y_arr = np.asarray(y, dtype=np.int64)
        sums: Dict[int, torch.Tensor] = {}
        counts: Dict[int, int] = {}
        with torch.no_grad():
            for start in range(0, len(y_arr), 2048):
                bx = x_t[start : start + 2048].to(device)
                feats = model.features(bx).detach().cpu()
                labels = y_arr[start : start + 2048]
                for label in np.unique(labels):
                    mask = torch.from_numpy(labels == label)
                    contrib = feats[mask].to(torch.float32)
                    value = contrib.sum(dim=0)
                    label_int = int(label)
                    if label_int in sums:
                        sums[label_int] += value
                        counts[label_int] += int(contrib.shape[0])
                    else:
                        sums[label_int] = value
                        counts[label_int] = int(contrib.shape[0])
        return {
            label: (sums[label] / max(1, counts[label])).to(torch.float32)
            for label in sorted(sums)
        }

    def update_label_distribution(self, y: np.ndarray) -> None:
        counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=self.num_classes).astype(np.int64)
        self.label_distribution = counts
        positive = counts[counts > 0].astype(np.float64)
        if positive.size:
            prob = positive / positive.sum()
            entropy = float(-np.sum(prob * np.log(prob)))
        else:
            entropy = 0.0
        gamma = float(self.cfg.get("gamma", 20.0))
        self.proto_weight = entropy / gamma if gamma != 0 else float(self.cfg.get("lambda", 0.0))

    def train_round(
        self,
        round_idx: int,
        global_backbone_state: Mapping[str, torch.Tensor],
        x: np.ndarray,
        y: np.ndarray,
        device: str | torch.device = "cpu",
    ) -> FedCCFAClientResult:
        dev = torch.device(device)
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        self.update_label_distribution(y)
        batch_size = int(self.cfg.get("batch_size", 64))
        momentum = float(self.cfg.get("momentum", 0.9))
        weight_decay = float(self.cfg.get("weight_decay", 1e-5))

        balanced_head = {k: v.clone() for k, v in self.init_head_state.items()}
        balanced_epochs = int(self.cfg.get("balanced_epochs", 5))
        if balanced_epochs > 0:
            rng_bal = np.random.default_rng(
                self.seed + 1000003 * (self.client_id + 1) + 7919 * round_idx + 11
            )
            idx = self._balanced_indices(y, cap=5, rng=rng_bal)
            model_bal = self._build(global_backbone_state, self.init_head_state, dev)
            self._train_classifier(
                model_bal,
                x[idx],
                y[idx],
                epochs=balanced_epochs,
                lr=float(self.cfg.get("balanced_clf_lr", 0.1)),
                batch_size=batch_size,
                momentum=momentum,
                weight_decay=weight_decay,
                device=dev,
                rng=rng_bal,
            )
            balanced_head = self._head_of(model_bal)

        model = self._build(global_backbone_state, self.personalized_head, dev)
        rng_train = np.random.default_rng(
            self.seed + 1000003 * (self.client_id + 1) + 7919 * round_idx + 17
        )
        loss_clf, n_clf = self._train_classifier(
            model,
            x,
            y,
            epochs=int(self.cfg.get("clf_epochs", 1)),
            lr=float(self.cfg.get("clf_lr", 0.1)),
            batch_size=batch_size,
            momentum=momentum,
            weight_decay=weight_decay,
            device=dev,
            rng=rng_train,
        )
        loss_rep, n_rep = self._train_representation(
            model,
            x,
            y,
            score_round=round_idx,
            batch_size=batch_size,
            momentum=momentum,
            weight_decay=weight_decay,
            device=dev,
            rng=rng_train,
        )
        trained_head = self._head_of(model)
        backbone_state = self._backbone_of(model)
        local_protos = self._compute_local_protos(model, x, y, dev)
        for label, proto in local_protos.items():
            self.global_protos[label] = proto.detach().cpu().clone()
        self.local_protos = local_protos

        upload_bytes = (
            tensor_bytes(backbone_state)
            + tensor_bytes(balanced_head)
            + tensor_bytes(trained_head)
            + sum(tensor_bytes(proto) for proto in local_protos.values())
        )
        total_batches = n_clf + n_rep
        total_loss = (
            (loss_clf * n_clf + loss_rep * n_rep) / total_batches if total_batches else 0.0
        )
        return FedCCFAClientResult(
            client_id=self.client_id,
            backbone_state=backbone_state,
            balanced_head=balanced_head,
            trained_head=trained_head,
            local_protos=local_protos,
            label_distribution=self.label_distribution.copy(),
            proto_weight=float(self.proto_weight),
            n_samples=int(len(y)),
            loss=float(total_loss),
            num_batches=int(total_batches),
            upload_bytes=int(upload_bytes),
        )
