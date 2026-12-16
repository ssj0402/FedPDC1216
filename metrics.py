"""Fixed-client evaluation, byte accounting, timing and logs.

All byte counts are derived from the actual objects placed on the wire.  JSON
headers, retransmissions and wall-clock latency are intentionally excluded.
Training and evaluation communication are kept in separate counters.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from client import ClientDescriptor, build_model, state_hash, tensor_bytes
from protocol import Manifest


def message_bytes(obj: Any) -> int:
    return int(tensor_bytes(obj))


def descriptor_bytes(descriptor: ClientDescriptor) -> int:
    return int(descriptor.vector.nbytes)


@dataclass
class CommLedger:
    train_upload_bytes: int = 0
    train_download_bytes: int = 0
    eval_download_bytes: int = 0
    eval_upload_bytes: int = 0
    train_download_objects: int = 0
    eval_download_objects: int = 0

    def add_train(self, upload: int, download: int, download_objects: int) -> None:
        self.train_upload_bytes += int(upload)
        self.train_download_bytes += int(download)
        self.train_download_objects += int(download_objects)

    def add_eval(self, download: int, upload: int, download_objects: int) -> None:
        self.eval_download_bytes += int(download)
        self.eval_upload_bytes += int(upload)
        self.eval_download_objects += int(download_objects)

    def as_dict(self) -> Dict[str, int]:
        return {
            "train_upload_bytes": self.train_upload_bytes,
            "train_download_bytes": self.train_download_bytes,
            "train_download_objects": self.train_download_objects,
            "eval_download_bytes": self.eval_download_bytes,
            "eval_upload_bytes": self.eval_upload_bytes,
            "eval_download_objects": self.eval_download_objects,
            "train_total_bytes": self.train_upload_bytes + self.train_download_bytes,
            "eval_total_bytes": self.eval_download_bytes + self.eval_upload_bytes,
            "total_bytes": (
                self.train_upload_bytes
                + self.train_download_bytes
                + self.eval_download_bytes
                + self.eval_upload_bytes
            ),
        }


class PhaseTimer:
    def __init__(self) -> None:
        self.current: Dict[str, float] = {}
        self._start: Dict[str, float] = {}

    def start(self, phase: str) -> None:
        self._start[phase] = time.perf_counter()

    def stop(self, phase: str) -> float:
        elapsed = time.perf_counter() - self._start.pop(phase, time.perf_counter())
        self.current[phase] = self.current.get(phase, 0.0) + elapsed
        return elapsed

    def snapshot(self) -> Dict[str, float]:
        return {k: float(v) for k, v in sorted(self.current.items())}

    def reset(self) -> None:
        self.current.clear()
        self._start.clear()


@dataclass
class EvalResult:
    per_client: List[Dict[str, Any]]
    mean_accuracy: float
    macro_accuracy: float
    mean_loss: float
    total_samples: int
    download_bytes: int
    objects_sent: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "per_client": self.per_client,
            "mean_accuracy": self.mean_accuracy,
            "macro_accuracy": self.macro_accuracy,
            "mean_loss": self.mean_loss,
            "total_samples": self.total_samples,
            "download_bytes": self.download_bytes,
            "objects_sent": self.objects_sent,
        }


class FixedClientEvaluator:
    """Evaluate the frozen roster with each client's assigned inference model."""

    def __init__(
        self,
        manifest: Manifest,
        device: str | torch.device = "cpu",
        batch_size: int = 256,
        arch: str = "smallcnn",
        width: int | None = None,
    ) -> None:
        self.manifest = manifest
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.arch = str(arch)
        self.width = width
        self._data: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def _eval_data(self, client: int, round_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        key = (int(client), int(round_idx))
        if key not in self._data:
            self._data[key] = self.manifest.get_eval_data(client, round_idx)
        return self._data[key]

    def evaluate(self, server: Any, round_idx: int) -> EvalResult:
        per_client: List[Dict[str, Any]] = []
        total_correct = 0
        total_samples = 0
        total_loss = 0.0
        download_bytes = 0
        objects = 0
        accuracies: List[float] = []
        for client in self.manifest.eval_client_ids:
            state = server.model_state_for(client)
            download_bytes += tensor_bytes(state)
            objects += 1
            model = build_model(
                self.manifest.input_shape,
                self.manifest.num_classes,
                seed=0,
                arch=self.arch,
                width=self.width,
            )
            model.load_state_dict(state, strict=True)
            model.to(self.device).eval()
            x, y = self._eval_data(client, round_idx)
            correct = 0
            loss_sum = 0.0
            with torch.no_grad():
                for start in range(0, len(y), self.batch_size):
                    bx = torch.from_numpy(x[start : start + self.batch_size].astype(np.float32)).to(self.device)
                    by = torch.from_numpy(y[start : start + self.batch_size].astype(np.int64)).to(self.device)
                    logits = model(bx)
                    loss_sum += float(F.cross_entropy(logits, by, reduction="sum").cpu())
                    correct += int((logits.argmax(dim=1) == by).sum().cpu())
            n = int(len(y))
            acc = correct / max(1, n)
            per_client.append(
                {
                    "client": int(client),
                    "expert": int(server.assignment.get(int(client), 0)),
                    "accuracy": float(acc),
                    "loss": float(loss_sum / max(1, n)),
                    "n_samples": n,
                    "correct": int(correct),
                    "state_hash": state_hash(state),
                }
            )
            total_correct += correct
            total_samples += n
            total_loss += loss_sum
            accuracies.append(acc)
        return EvalResult(
            per_client=per_client,
            mean_accuracy=float(total_correct / max(1, total_samples)),
            macro_accuracy=float(np.mean(accuracies)) if accuracies else 0.0,
            mean_loss=float(total_loss / max(1, total_samples)),
            total_samples=int(total_samples),
            download_bytes=int(download_bytes),
            objects_sent=int(objects),
        )


class RunWriter:
    """Append-only per-round/per-event logs plus a final summary."""

    def __init__(self, run_dir: str | Path, run_config: Mapping[str, Any], manifest_hash: str) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_config = dict(run_config)
        self.manifest_hash = str(manifest_hash)
        self.ledger = CommLedger()
        self.timer = PhaseTimer()
        self.rounds: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self._rounds_handle = open(self.run_dir / "rounds.jsonl", "a", encoding="utf-8")
        self._events_handle = open(self.run_dir / "events.jsonl", "a", encoding="utf-8")

    def write_run_config(self) -> None:
        payload = {
            "run_config": self.run_config,
            "manifest_hash": self.manifest_hash,
        }
        with open(self.run_dir / "run_config.json", "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2)
            handle.write("\n")

    def log_event(self, event: Mapping[str, Any]) -> None:
        body = dict(event)
        self.events.append(body)
        self._events_handle.write(json.dumps(body, sort_keys=True) + "\n")
        self._events_handle.flush()

    def log_round(self, record: Mapping[str, Any]) -> None:
        body = dict(record)
        body["comm_cumulative"] = self.ledger.as_dict()
        self.rounds.append(body)
        self._rounds_handle.write(json.dumps(body, sort_keys=True) + "\n")
        self._rounds_handle.flush()

    def close(self) -> None:
        self._rounds_handle.close()
        self._events_handle.close()

    def summary(self, extra: Mapping[str, Any] | None = None) -> Dict[str, Any]:
        accs = [r["eval"]["mean_accuracy"] for r in self.rounds if r.get("eval")]
        summary = {
            "num_rounds_logged": len(self.rounds),
            "final_accuracy": accs[-1] if accs else None,
            "best_accuracy": max(accs) if accs else None,
            "average_accuracy": float(np.mean(accs)) if accs else None,
            "comm": self.ledger.as_dict(),
            "topology": {
                "detector_triggers": sum(
                    int(r.get("topology", {}).get("detector_triggers", 0)) for r in self.rounds
                ),
                "recluster_runs": sum(
                    int(r.get("topology", {}).get("recluster_runs", 0)) for r in self.rounds
                ),
                "accepted_candidates": sum(
                    int(r.get("topology", {}).get("accepted_candidates", 0)) for r in self.rounds
                ),
                "client_expert_changes": sum(
                    int(r.get("topology", {}).get("client_expert_changes", 0)) for r in self.rounds
                ),
            },
        }
        if extra:
            summary.update(dict(extra))
        return summary

    def write_summary(self, extra: Mapping[str, Any] | None = None) -> Dict[str, Any]:
        summary = self.summary(extra)
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as handle:
            json.dump(summary, handle, sort_keys=True, indent=2)
            handle.write("\n")
        return summary


# ---------------------------------------------------------------------------
# post-hoc summaries
# ---------------------------------------------------------------------------


def fixed_window_accuracy(
    rounds: Sequence[Mapping[str, Any]],
    drift_rounds: Sequence[int],
    window: int,
) -> List[Dict[str, Any]]:
    """Mean accuracy in fixed windows after each drift round (analysis only)."""
    by_round = {
        int(r["round"]): float(r["eval"]["mean_accuracy"])
        for r in rounds
        if r.get("eval")
    }
    result: List[Dict[str, Any]] = []
    for drift in drift_rounds:
        values = [
            by_round[t]
            for t in range(int(drift), int(drift) + int(window) + 1)
            if t in by_round
        ]
        result.append(
            {
                "drift_round": int(drift),
                "window": int(window),
                "mean_accuracy": float(np.mean(values)) if values else None,
                "n_rounds": len(values),
            }
        )
    return result


# ---------------------------------------------------------------------------
# post-hoc run / topology diagnostics (analysis may read the true drift schedule)
# ---------------------------------------------------------------------------


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _nonempty_clusters(sizes: Mapping[str, Any]) -> int:
    return sum(1 for value in sizes.values() if int(value) > 0)


def bytes_to_target(
    rounds: Sequence[Mapping[str, Any]],
    targets: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9),
) -> Dict[str, Any]:
    """First evaluation round reaching each target and the cumulative bytes paid."""
    result: Dict[str, Any] = {}
    for target in targets:
        reached = None
        for record in rounds:
            evaluation = record.get("eval")
            if not evaluation:
                continue
            accuracy = float(evaluation["mean_accuracy"])
            if accuracy >= float(target):
                cumulative = record.get("comm_cumulative", {})
                reached = {
                    "round": int(record["round"]),
                    "accuracy": accuracy,
                    "train_total_bytes": int(cumulative.get("train_total_bytes", 0)),
                    "eval_total_bytes": int(cumulative.get("eval_total_bytes", 0)),
                    "total_bytes": int(cumulative.get("total_bytes", 0)),
                }
                break
        result[f"{float(target):.2f}"] = reached
    return result


def build_topology_report(
    run_dir: str | Path,
    manifest: Manifest,
    focus_rounds: Sequence[int] = (30, 60),
    window: int = 5,
) -> Dict[str, Any]:
    """Export trigger/accept rounds, cluster snapshots and changed clients."""
    from protocol import open_drift_schedule_for_analysis

    run_dir = Path(run_dir)
    rounds = load_jsonl(run_dir / "rounds.jsonl")
    by_round = {int(r["round"]): r for r in rounds}
    drift = open_drift_schedule_for_analysis(manifest)

    def snapshot(record: Mapping[str, Any] | None) -> Dict[str, Any]:
        if record is None:
            return {"round": None, "nonempty_clusters": 0, "sizes": {}}
        sizes = record.get("server", {}).get("assignment_sizes", {})
        return {
            "round": int(record["round"]),
            "nonempty_clusters": _nonempty_clusters(sizes),
            "sizes": {str(k): int(v) for k, v in sizes.items()},
        }

    focus = []
    for round_idx in focus_rounds:
        record = by_round.get(int(round_idx))
        if record is None:
            continue
        topo = record.get("topology", {})
        focus.append(
            {
                "round": int(round_idx),
                "before": snapshot(by_round.get(int(round_idx) - 1)),
                "after": snapshot(record),
                "triggered": bool(topo.get("triggered", False)),
                "accepted": bool(topo.get("accepted", False)),
                "migration_clients": list(topo.get("migration_clients", [])),
                "eval_accuracy": None
                if not record.get("eval")
                else float(record["eval"]["mean_accuracy"]),
            }
        )

    triggers = []
    changed_by_round: Dict[int, List[int]] = {}
    for round_idx in sorted(by_round):
        record = by_round[round_idx]
        topo = record.get("topology", {})
        changed = [int(c) for c in topo.get("migration_clients", [])]
        if changed:
            changed_by_round[round_idx] = changed
        if topo.get("triggered", False) or changed:
            triggers.append(
                {
                    "round": round_idx,
                    "triggered": bool(topo.get("triggered", False)),
                    "reclustered": bool(topo.get("reclustered", False)),
                    "accepted": bool(topo.get("accepted", False)),
                    "client_expert_changes": int(topo.get("client_expert_changes", 0)),
                    "migration_clients": changed,
                    "nonempty_clusters": _nonempty_clusters(
                        record.get("server", {}).get("assignment_sizes", {})
                    ),
                }
            )

    drift_windows = []
    for event in drift:
        drift_round = int(event["round"])
        expected = [int(item["client"]) for item in event.get("clients", [])]
        window_end = drift_round + int(window)
        detection_round = None
        for round_idx in range(drift_round, window_end + 1):
            topo = by_round.get(round_idx, {}).get("topology", {})
            if topo.get("triggered", False) and topo.get("accepted", False):
                detection_round = round_idx
                break
        changed: List[int] = []
        for round_idx in range(drift_round, window_end + 1):
            changed.extend(changed_by_round.get(round_idx, []))
        changed = sorted(set(changed))
        detected_expected = sorted(set(changed).intersection(expected))
        drift_windows.append(
            {
                "drift_round": drift_round,
                "drift_clients": expected,
                "window": int(window),
                "detection_round": detection_round,
                "detection_delay": None
                if detection_round is None
                else int(detection_round - drift_round),
                "changed_clients": changed,
                "changed_drift_clients": detected_expected,
                "drift_client_recall": float(len(detected_expected) / max(1, len(expected))),
                "before": snapshot(by_round.get(drift_round - 1)),
                "after_detection": snapshot(
                    by_round.get(detection_round if detection_round is not None else drift_round)
                ),
            }
        )

    report = {
        "kind": "topology_diagnostics",
        "run_dir": str(run_dir),
        "manifest_hash": manifest.content_hash,
        "focus_rounds": [int(r) for r in focus_rounds],
        "focus": focus,
        "triggers": triggers,
        "changed_clients_by_round": {str(k): v for k, v in changed_by_round.items()},
        "drift_windows": drift_windows,
        "counters": {
            "detector_triggers": sum(
                int(r.get("topology", {}).get("detector_triggers", 0)) for r in rounds
            ),
            "recluster_runs": sum(
                int(r.get("topology", {}).get("recluster_runs", 0)) for r in rounds
            ),
            "accepted_candidates": sum(
                int(r.get("topology", {}).get("accepted_candidates", 0)) for r in rounds
            ),
            "client_expert_changes": sum(
                int(r.get("topology", {}).get("client_expert_changes", 0)) for r in rounds
            ),
        },
    }
    output = run_dir / "analysis" / "topology_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, sort_keys=True, indent=2)
        handle.write("\n")
    report["output"] = str(output)
    return report


def build_run_comparison(
    named_run_dirs: Mapping[str, str | Path],
    manifest: Manifest,
    window: int = 5,
) -> Dict[str, Any]:
    """Compare A/B/C/P by accuracy, drift windows and communication."""
    from protocol import open_drift_schedule_for_analysis

    drift_rounds = [int(e["round"]) for e in open_drift_schedule_for_analysis(manifest)]
    runs: Dict[str, Any] = {}
    for name, path in named_run_dirs.items():
        run_dir = Path(path)
        rounds = load_jsonl(run_dir / "rounds.jsonl")
        with open(run_dir / "summary.json", "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        acc = {
            int(r["round"]): float(r["eval"]["mean_accuracy"])
            for r in rounds
            if r.get("eval")
        }
        runs[str(name)] = {
            "run_dir": str(run_dir),
            "final_accuracy": summary.get("final_accuracy"),
            "best_accuracy": summary.get("best_accuracy"),
            "average_accuracy": summary.get("average_accuracy"),
            "comm": summary.get("comm", {}),
            "topology": summary.get("topology", {}),
            "accuracy_by_round": {str(k): v for k, v in sorted(acc.items())},
            "drift_windows": fixed_window_accuracy(rounds, drift_rounds, window),
            "bytes_to_target": bytes_to_target(rounds),
        }

    def scalar(run_name: str, key: str) -> Any:
        return runs.get(run_name, {}).get(key)

    deltas: Dict[str, Any] = {}
    for left, right, label in (
        ("B", "A", "B_minus_A"),
        ("C", "B", "C_minus_B"),
        ("B", "P", "B_minus_P"),
        ("O1", "B", "O1_minus_B"),
        ("O1", "P", "O1_minus_P"),
        ("Cclient", "C", "Cclient_minus_C"),
        ("FedCCFA", "A", "FedCCFA_minus_A"),
        ("O1", "FedCCFA", "O1_minus_FedCCFA"),
    ):
        if left in runs and right in runs:
            deltas[label] = {
                "final_accuracy": (
                    None
                    if scalar(left, "final_accuracy") is None or scalar(right, "final_accuracy") is None
                    else float(scalar(left, "final_accuracy") - scalar(right, "final_accuracy"))
                ),
                "average_accuracy": (
                    None
                    if scalar(left, "average_accuracy") is None or scalar(right, "average_accuracy") is None
                    else float(scalar(left, "average_accuracy") - scalar(right, "average_accuracy"))
                ),
                "train_total_bytes": (
                    int(runs[left]["comm"].get("train_total_bytes", 0))
                    - int(runs[right]["comm"].get("train_total_bytes", 0))
                ),
                "eval_total_bytes": (
                    int(runs[left]["comm"].get("eval_total_bytes", 0))
                    - int(runs[right]["comm"].get("eval_total_bytes", 0))
                ),
            }

    return {
        "kind": "method_comparison",
        "manifest_hash": manifest.content_hash,
        "window": int(window),
        "drift_rounds": drift_rounds,
        "runs": runs,
        "deltas": deltas,
    }


def build_multiseed_report(
    seed_run_dirs: Mapping[int, Mapping[str, str | Path]],
    manifests_by_seed: Mapping[int, Manifest],
    window: int = 5,
) -> Dict[str, Any]:
    """Paired-seed statistics over A/B/C/P runs."""
    from protocol import open_drift_schedule_for_analysis

    seeds = sorted(int(s) for s in seed_run_dirs)
    methods = sorted({m for per_seed in seed_run_dirs.values() for m in per_seed})
    per_seed: Dict[int, Dict[str, Any]] = {}
    for seed in seeds:
        manifest = manifests_by_seed[seed]
        drift_rounds = [
            int(e["round"]) for e in open_drift_schedule_for_analysis(manifest)
        ]
        per_seed[seed] = {}
        for method in methods:
            run_dir = Path(seed_run_dirs[seed][method])
            rounds = load_jsonl(run_dir / "rounds.jsonl")
            with open(run_dir / "summary.json", "r", encoding="utf-8") as handle:
                summary = json.load(handle)
            windows = fixed_window_accuracy(rounds, drift_rounds, window)
            per_seed[seed][method] = {
                "final_accuracy": summary.get("final_accuracy"),
                "average_accuracy": summary.get("average_accuracy"),
                "drift_window_accuracy": float(
                    np.mean([w["mean_accuracy"] for w in windows if w["mean_accuracy"] is not None])
                )
                if windows
                else None,
                "train_total_bytes": summary.get("comm", {}).get("train_total_bytes", 0),
                "eval_total_bytes": summary.get("comm", {}).get("eval_total_bytes", 0),
                "topology": summary.get("topology", {}),
                "accuracy_by_round": {
                    str(r["round"]): float(r["eval"]["mean_accuracy"])
                    for r in rounds
                    if r.get("eval")
                },
                "bytes_to_target": bytes_to_target(rounds),
            }

    metric_names = [
        "final_accuracy",
        "average_accuracy",
        "drift_window_accuracy",
        "train_total_bytes",
        "eval_total_bytes",
    ]

    def summarize(values: Sequence[float]) -> Dict[str, Any]:
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(arr.mean()) if arr.size else None,
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "n": int(arr.size),
        }

    method_stats: Dict[str, Dict[str, Any]] = {}
    for method in methods:
        method_stats[method] = {
            metric: summarize(
                [per_seed[seed][method][metric] for seed in seeds]
            )
            for metric in metric_names
        }

    deltas: Dict[str, Any] = {}
    for left, right, label in (
        ("B", "A", "B_minus_A"),
        ("C", "B", "C_minus_B"),
        ("B", "P", "B_minus_P"),
        ("O1", "B", "O1_minus_B"),
        ("O1", "P", "O1_minus_P"),
        ("Cclient", "C", "Cclient_minus_C"),
        ("FedCCFA", "A", "FedCCFA_minus_A"),
        ("O1", "FedCCFA", "O1_minus_FedCCFA"),
    ):
        if left not in methods or right not in methods:
            continue
        deltas[label] = {}
        for metric in metric_names:
            values = [
                float(per_seed[seed][left][metric]) - float(per_seed[seed][right][metric])
                for seed in seeds
            ]
            summary = summarize(values)
            if len(values) > 1:
                from scipy import stats as scipy_stats

                arr = np.asarray(values, dtype=np.float64)
                se = float(arr.std(ddof=1) / np.sqrt(arr.size))
                tcrit = float(scipy_stats.t.ppf(0.975, arr.size - 1))
                summary["ci95"] = [
                    float(arr.mean() - tcrit * se),
                    float(arr.mean() + tcrit * se),
                ]
                summary["p_value_ttest"] = float(
                    scipy_stats.ttest_1samp(arr, 0.0).pvalue
                )
                if arr.size >= 5:
                    summary["p_value_wilcoxon"] = float(
                        scipy_stats.wilcoxon(arr).pvalue
                    )
            deltas[label][metric] = {
                **summary,
                "wins": int(sum(1 for value in values if value > 0)),
                "ties": int(sum(1 for value in values if value == 0)),
                "losses": int(sum(1 for value in values if value < 0)),
            }

    return {
        "kind": "multiseed_paired_summary",
        "seeds": seeds,
        "methods": methods,
        "window": int(window),
        "per_seed": {str(seed): per_seed[seed] for seed in seeds},
        "method_stats": method_stats,
        "deltas": deltas,
    }
