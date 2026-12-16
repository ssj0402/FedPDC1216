"""Single FedPDC training loop.

A/B/C/P are configuration switches over one code path.  This file also
implements the first deliverable: a deterministic first-round alignment report
(``--alignment-report``), including optional repeat and reference comparison.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from client import (
    ClientDescriptor,
    FedCCFAClient,
    FedClient,
    LocalTrainConfig,
    make_descriptor,
    state_hash,
    tensor_bytes,
)
from metrics import (
    FixedClientEvaluator,
    RunWriter,
    build_multiseed_report,
    build_run_comparison,
    build_topology_report,
    descriptor_bytes,
)
from protocol import Manifest, ensure_manifest, sha256_json
from server import FedCCFAServer, Server
from topology import (
    DescriptorCache,
    initial_grouping,
    load_replay_events,
    maybe_refresh,
    replay_refresh,
)

PROJECT_ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)  # type: ignore[arg-type]
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | os.PathLike[str]) -> Dict[str, Any]:
    config_path = Path(path)
    with open(config_path, "r", encoding="utf-8") as handle:
        own = json.load(handle)
    parent = own.pop("extends", None)
    if parent:
        parent_path = (config_path.parent / parent).resolve()
        base = load_config(parent_path)
        return deep_merge(base, own)
    return own


def resolve_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def prepare_run_dir(path: Path, overwrite: bool) -> Path:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise SystemExit(f"run directory is not empty (use --overwrite): {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def descriptor_hash(descriptor: ClientDescriptor) -> str:
    return hashlib.sha256(np.ascontiguousarray(descriptor.vector).tobytes()).hexdigest()


def _checkpoint(
    run_dir: Path,
    round_idx: int,
    server: Server,
    manifest: Manifest,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    experts = {
        str(expert_id): {
            "state": expert.state,
            "members": list(expert.members),
            "active": bool(expert.active),
            "parent_id": expert.parent_id,
            "created_round": expert.created_round,
            "inherited_from": expert.inherited_from,
        }
        for expert_id, expert in server.experts.items()
    }
    payload = {
        "round": int(round_idx),
        "manifest_hash": manifest.content_hash,
        "s0_hash": server.s0_hash,
        "config_hash": sha256_json(config),
        "assignment": dict(server.assignment),
        "experts": experts,
        "next_expert_id": server.next_expert_id,
        "transitions": {
            str(k): {
                "old_expert": v.old_expert,
                "new_expert": v.new_expert,
                "rounds_left": v.rounds_left,
                "weight": v.weight,
                "side": v.side,
                "logic": v.logic,
            }
            for k, v in server.transitions.items()
        },
    }
    path = checkpoint_dir / f"round_{round_idx:04d}.pt"
    torch.save(payload, path)
    return {"round": int(round_idx), "path": str(path), "bytes": int(path.stat().st_size)}


# ---------------------------------------------------------------------------
# core execution
# ---------------------------------------------------------------------------


def execute(
    config: Mapping[str, Any],
    manifest: Manifest,
    device: str | torch.device,
    run_dir: Path,
    max_rounds: int | None = None,
    force_topology: Mapping[str, Any] | None = None,
    write_logs: bool = True,
) -> Dict[str, Any]:
    cfg = deep_merge(config, force_topology or {})
    seed = int(cfg.get("run", {}).get("seed", manifest.seed))
    if seed != manifest.seed:
        raise SystemExit(
            f"run.seed={seed} differs from manifest.seed={manifest.seed}; "
            "all comparators must share the manifest seed"
        )
    torch.manual_seed(seed)
    np.random.seed(seed)
    thread_env = os.environ.get("FEDPDC_TORCH_THREADS")
    if thread_env:
        torch.set_num_threads(max(1, int(thread_env)))
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = torch.device(device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    if str(cfg.get("algorithm", "fedpdc")).lower() == "fedccfa":
        return execute_fedccfa(
            cfg,
            manifest,
            device=device,
            run_dir=run_dir,
            max_rounds=max_rounds,
            write_logs=write_logs,
        )

    topology_cfg = dict(cfg["topology"])
    comm_cfg = dict(cfg.get("comm", {}))
    model_cfg = dict(cfg.get("model", {}))
    arch = str(model_cfg.get("arch", "smallcnn"))
    model_width = model_cfg.get("width")
    train_cfg = LocalTrainConfig(**{k: v for k, v in cfg["train"].items() if k in LocalTrainConfig.__dataclass_fields__})
    descriptor_cfg = dict(cfg.get("descriptor", {}))
    descriptor_kind = str(descriptor_cfg.get("type", "label_hist"))
    descriptor_init_kind = str(descriptor_cfg.get("init_type", descriptor_kind))
    descriptor_timing = str(descriptor_cfg.get("timing", "pre_update"))
    upload_descriptors = bool(comm_cfg.get("upload_descriptors", True)) and bool(
        descriptor_cfg.get("enabled", True)
    )
    replay_cfg = dict(topology_cfg.get("replay", {}))
    replay_events = None
    if replay_cfg.get("enabled", False):
        replay_path = resolve_path(replay_cfg["path"])
        replay_events = load_replay_events(replay_path)
    eval_rounds = {int(r) for r in cfg.get("eval", {}).get("rounds", [])}
    checkpoint_rounds = {int(r) for r in cfg.get("checkpoints", {}).get("rounds", [])}

    writer = RunWriter(run_dir, cfg, manifest.content_hash)
    if write_logs:
        writer.write_run_config()

    server = Server(
        input_shape=manifest.input_shape,
        num_classes=manifest.num_classes,
        seed=seed,
        config=cfg,
    )
    clients = {
        client: FedClient(
            client,
            manifest.input_shape,
            manifest.num_classes,
            arch=arch,
            width=model_width,
        )
        for client in range(manifest.num_clients)
    }
    evaluator = FixedClientEvaluator(
        manifest,
        device=device,
        batch_size=int(cfg.get("eval", {}).get("batch_size", 256)),
        arch=arch,
        width=model_width,
    )
    cache = DescriptorCache()

    # ------------------------------------------------------------------
    # initialisation: descriptors are collected once, before the loop.
    # ------------------------------------------------------------------
    writer.timer.start("init")
    init_hashes: Dict[str, str] = {}
    for client in range(manifest.num_clients):
        x, y = manifest.get_client_data(1, client)
        descriptor = make_descriptor(
            client_id=client,
            round_idx=0,
            x=x,
            y=y,
            kind=descriptor_init_kind,
            num_classes=manifest.num_classes,
            model_state=server.s0_state,
            input_shape=manifest.input_shape,
            arch=arch,
            width=model_width,
            device=device,
        )
        cache.update(descriptor)
        init_hashes[str(client)] = descriptor_hash(descriptor)
    init_upload_bytes = (
        sum(descriptor_bytes(desc) for desc in cache.entries.values())
        if upload_descriptors
        else 0
    )
    writer.ledger.train_upload_bytes += init_upload_bytes
    writer.timer.stop("init")

    initial = initial_grouping(
        cache.fresh_entries(1, None),
        topology_cfg,
        round_idx=1,
        all_clients=list(range(manifest.num_clients)),
    )
    initial_sync = server.sync_topology(initial, round_idx=0)
    initial_assignments = dict(server.assignment)
    initial_experts = {
        str(k): list(v) for k, v in server.assignments_by_expert().items()
    }
    init_detail = {
        "s0_hash": server.s0_hash,
        "descriptor_hashes": init_hashes,
        "descriptor_upload_bytes": int(init_upload_bytes),
        "download_bytes": 0,
        "note": "no initial model broadcast; the first downlink is charged in round 1",
        "assignment": {str(k): int(v) for k, v in initial_assignments.items()},
        "expert_members": initial_experts,
        "topology": initial.log,
        "server_sync": initial_sync,
    }
    writer.log_event(
        {
            "event": "init",
            "s0_hash": server.s0_hash,
            "descriptor_upload_bytes": int(init_upload_bytes),
            "download_bytes": 0,
            "assignment": init_detail["assignment"],
            "expert_members": initial_experts,
        }
    )
    s0_checkpoint = None
    s0_state_checkpoint = None
    if write_logs:
        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        s0_path = checkpoint_dir / "s0.pt"
        torch.save(
            {
                "s0_state": server.s0_state,
                "s0_hash": server.s0_hash,
                "manifest_hash": manifest.content_hash,
                "seed": seed,
            },
            s0_path,
        )
        s0_state_checkpoint = {"path": str(s0_path), "bytes": int(s0_path.stat().st_size)}
        s0_checkpoint = _checkpoint(run_dir, 0, server, manifest, cfg)

    if descriptor_init_kind != descriptor_kind:
        # Initial grouping may use a different descriptor (e.g. label histograms)
        # than online refresh (e.g. model features).  Do not let old-kind
        # descriptors leak into the refresh cache.
        cache = DescriptorCache()

    last_refresh_round = 0
    stale_after = topology_cfg.get("stale_after", None)
    stale_after = None if stale_after is None else int(stale_after)
    last_snapshot = cache.snapshot(0, None)
    round_records: List[Dict[str, Any]] = []
    final_expert_hashes: Dict[str, str] = {}

    total_rounds = manifest.rounds if max_rounds is None else min(manifest.rounds, int(max_rounds))

    for round_idx in range(1, total_rounds + 1):
        writer.timer.reset()
        round_comm = {
            "train_upload_bytes": 0,
            "train_download_bytes": 0,
            "train_download_objects": 0,
            "eval_download_bytes": 0,
            "eval_upload_bytes": 0,
            "descriptor_upload_bytes": 0,
        }
        participants = list(manifest.participants_for(round_idx))
        descriptor_hashes_round: Dict[str, str] = {}

        # 1. pre-training descriptors (the default paper ordering).
        if upload_descriptors and descriptor_timing == "pre_update":
            writer.timer.start("descriptors")
            for client in participants:
                x, y = manifest.get_client_data(round_idx, client)
                model_state = (
                    clients[client].model_state
                    if clients[client].model_state is not None
                    else server.model_state_for(client)
                )
                descriptor = make_descriptor(
                    client_id=client,
                    round_idx=round_idx,
                    x=x,
                    y=y,
                    kind=descriptor_kind,
                    num_classes=manifest.num_classes,
                    model_state=model_state,
                    input_shape=manifest.input_shape,
                    arch=arch,
                    width=model_width,
                    device=device,
                )
                cache.update(descriptor)
                previous_snapshot = last_snapshot.get(client)
                if previous_snapshot is None or np.shape(previous_snapshot) != np.shape(descriptor.vector):
                    last_snapshot[client] = descriptor.vector.copy()
                size = descriptor_bytes(descriptor)
                round_comm["descriptor_upload_bytes"] += size
                descriptor_hashes_round[str(client)] = descriptor_hash(descriptor)
            writer.timer.stop("descriptors")

        # 2. topology refresh / migration registration.
        writer.timer.start("topology")
        if replay_events is not None:
            refresh = replay_refresh(
                round_idx=round_idx,
                events=replay_events,
                old_assignments=server.assignment,
                next_expert_id=server.next_expert_id,
                migration_cfg=topology_cfg.get("migration", {}),
            )
        else:
            refresh = maybe_refresh(
                round_idx=round_idx,
                topology_cfg=topology_cfg,
                cache=cache,
                old_assignments=server.assignment,
                next_expert_id=server.next_expert_id,
                last_refresh_round=last_refresh_round,
                last_snapshot=last_snapshot,
            )
        topology_sync = server.sync_topology(refresh, round_idx)
        if refresh.reclustered and refresh.accepted:
            last_refresh_round = round_idx
            last_snapshot = cache.snapshot(round_idx, stale_after)
        writer.timer.stop("topology")
        if write_logs:
            writer.log_event(refresh.log)
            writer.log_event(topology_sync)
            for event in refresh.migration_events:
                writer.log_event(event.as_dict())

        # 3. downlink.
        writer.timer.start("downlink")
        payloads = {}
        for client in participants:
            payload = server.build_payload(client, round_idx)
            payloads[client] = payload
            round_comm["train_download_bytes"] += payload.bytes
            round_comm["train_download_objects"] += payload.objects_sent
        writer.timer.stop("downlink")

        # 4. local training.
        writer.timer.start("train")
        results = []
        client_records: List[Dict[str, Any]] = []
        post_descriptor_cfg = (
            descriptor_cfg
            if upload_descriptors and descriptor_timing == "post_update"
            else None
        )
        for client in participants:
            payload = payloads[client]
            clients[client].set_start_model(payload.states, payload.weights)
            server.consume_participation(client)
            x, y = manifest.get_client_data(round_idx, client)
            result = clients[client].train(
                round_idx=round_idx,
                x=x,
                y=y,
                train_cfg=train_cfg,
                upload_scopes=comm_cfg.get("upload_keys", ["backbone", "head"]),
                descriptor_cfg=post_descriptor_cfg,
                device=device,
            )
            upload_bytes = int(result.upload_bytes)
            desc_bytes = 0
            desc_hash = None
            if result.descriptor is not None:
                cache.update(result.descriptor)
                previous_snapshot = last_snapshot.get(client)
                if previous_snapshot is None or np.shape(previous_snapshot) != np.shape(result.descriptor.vector):
                    last_snapshot[client] = result.descriptor.vector.copy()
                desc_bytes = descriptor_bytes(result.descriptor)
                desc_hash = descriptor_hash(result.descriptor)
                descriptor_hashes_round[str(client)] = desc_hash
                round_comm["descriptor_upload_bytes"] += desc_bytes
            round_comm["train_upload_bytes"] += upload_bytes
            results.append(result)
            client_records.append(
                {
                    "client": int(client),
                    "expert": int(server.assignment.get(client, 0)),
                    "transition": bool(payload.transition),
                    "payload_expert_ids": list(payload.expert_ids),
                    "payload_state_hashes": [state_hash(s) for s in payload.states],
                    "payload_objects": int(payload.objects_sent),
                    "download_bytes": int(payload.bytes),
                    "upload_bytes": upload_bytes,
                    "descriptor_bytes": int(desc_bytes),
                    "descriptor_hash": desc_hash,
                    "update_hash": state_hash(result.uploaded_state),
                    "n_samples": int(result.n_samples),
                    "num_batches": int(result.num_batches),
                    "loss": float(result.loss),
                    "local_only_state_bytes": int(clients[client].local_only_state_bytes()),
                }
            )
        writer.timer.stop("train")

        # 5. within-expert aggregation.
        writer.timer.start("aggregate")
        aggregate_info = server.aggregate(
            round_idx,
            results,
            share_backbone=bool(comm_cfg.get("share_backbone", False)),
        )
        writer.timer.stop("aggregate")

        # 6. fixed-client evaluation.
        eval_record = None
        if round_idx in eval_rounds:
            writer.timer.start("eval")
            evaluation = evaluator.evaluate(server, round_idx)
            writer.ledger.add_eval(
                evaluation.download_bytes,
                upload=0,
                download_objects=evaluation.objects_sent,
            )
            round_comm["eval_download_bytes"] += evaluation.download_bytes
            round_comm["eval_upload_bytes"] += 0
            eval_record = evaluation.as_dict()
            writer.timer.stop("eval")

        # 7. checkpoint.
        checkpoint_record = None
        if round_idx in checkpoint_rounds and write_logs:
            checkpoint_record = _checkpoint(run_dir, round_idx, server, manifest, cfg)

        writer.ledger.add_train(
            upload=round_comm["train_upload_bytes"] + round_comm["descriptor_upload_bytes"],
            download=round_comm["train_download_bytes"],
            download_objects=round_comm["train_download_objects"],
        )

        round_record = {
            "round": int(round_idx),
            "participants": [int(c) for c in participants],
            "descriptor_timing": descriptor_timing,
            "replay": bool(replay_events is not None),
            "descriptor_hashes": descriptor_hashes_round,
            "topology": {
                "triggered": bool(refresh.triggered),
                "reclustered": bool(refresh.reclustered),
                "accepted": bool(refresh.accepted),
                "detector_triggers": int(refresh.detector_triggers),
                "recluster_runs": int(refresh.recluster_runs),
                "accepted_candidates": int(refresh.accepted_candidates),
                "client_expert_changes": int(refresh.client_expert_changes),
                "created_experts": list(refresh.created_experts),
                "removed_experts": list(refresh.removed_experts),
                "migration_clients": [event.client for event in refresh.migration_events],
                "event": refresh.log,
            },
            "clients": client_records,
            "aggregate": aggregate_info,
            "eval": eval_record,
            "comm_round": {k: int(v) for k, v in round_comm.items()},
            "timings": writer.timer.snapshot(),
            "server": {
                "active_experts": server.active_expert_ids(),
                "assignment_sizes": {
                    str(k): len(v) for k, v in server.assignments_by_expert().items()
                },
                "pending_transitions": len(server.transitions),
            },
            "checkpoint": checkpoint_record,
        }
        round_records.append(round_record)
        if write_logs:
            writer.log_round(round_record)

    final_expert_hashes = {
        str(expert_id): state_hash(expert.state)
        for expert_id, expert in sorted(server.experts.items())
        if expert.active
    }
    extra = {
        "manifest_hash": manifest.content_hash,
        "s0_hash": server.s0_hash,
        "final_expert_hashes": final_expert_hashes,
        "final_assignment": {str(k): int(v) for k, v in sorted(server.assignment.items())},
        "active_experts": server.active_expert_ids(),
        "topology_history": server.topology_history,
        "s0_checkpoint": s0_checkpoint,
        "s0_state_checkpoint": s0_state_checkpoint,
    }
    summary = writer.write_summary(extra) if write_logs else writer.summary(extra)
    if write_logs:
        writer.close()

    return {
        "config": cfg,
        "init": init_detail,
        "rounds": round_records,
        "summary": summary,
        "final_expert_hashes": final_expert_hashes,
    }


# ---------------------------------------------------------------------------
# first-round alignment report
# ---------------------------------------------------------------------------


def build_alignment_report(result: Mapping[str, Any], manifest: Manifest, device: str) -> Dict[str, Any]:
    if not result["rounds"]:
        raise RuntimeError("alignment report needs at least one round")
    round_record = result["rounds"][0]
    payloads = [
        {
            "client": item["client"],
            "expert_ids": item["payload_expert_ids"],
            "state_hashes": item["payload_state_hashes"],
            "objects_sent": item["payload_objects"],
            "bytes": item["download_bytes"],
        }
        for item in round_record["clients"]
    ]
    updates = [
        {
            "client": item["client"],
            "expert": item["expert"],
            "update_hash": item["update_hash"],
            "n_samples": item["n_samples"],
            "loss": item["loss"],
            "upload_bytes": item["upload_bytes"],
            "descriptor_hash": item["descriptor_hash"],
            "local_only_state_bytes": item["local_only_state_bytes"],
        }
        for item in round_record["clients"]
    ]
    return {
        "kind": "first_round_alignment",
        "manifest_hash": manifest.content_hash,
        "manifest_path": manifest.path,
        "device": str(device),
        "config_hash": sha256_json(result["config"]),
        "s0_hash": result["init"]["s0_hash"],
        "init": result["init"],
        "round1": {
            "participants": round_record["participants"],
            "descriptor_timing": round_record["descriptor_timing"],
            "topology": round_record["topology"],
            "payloads": payloads,
            "updates": updates,
            "aggregate": round_record["aggregate"],
            "eval": round_record["eval"],
            "comm_round": round_record["comm_round"],
        },
        "final_expert_hashes": result["final_expert_hashes"],
    }


def _diff(a: Any, b: Any, path: str = "", limit: int = 20) -> List[str]:
    diffs: List[str] = []

    def walk(left: Any, right: Any, prefix: str) -> None:
        if len(diffs) >= limit:
            return
        if type(left) is not type(right):
            diffs.append(f"{prefix}: type {type(left).__name__} != {type(right).__name__}")
            return
        if isinstance(left, Mapping):
            for key in sorted(set(left) | set(right)):
                child = f"{prefix}.{key}" if prefix else str(key)
                if key not in left:
                    diffs.append(f"{child}: missing on left")
                elif key not in right:
                    diffs.append(f"{child}: missing on right")
                else:
                    walk(left[key], right[key], child)
            return
        if isinstance(left, list):
            if len(left) != len(right):
                diffs.append(f"{prefix}: length {len(left)} != {len(right)}")
                return
            for index, (lval, rval) in enumerate(zip(left, right)):
                walk(lval, rval, f"{prefix}[{index}]")
            return
        if isinstance(left, float) and isinstance(right, float):
            if abs(left - right) > 1e-12:
                diffs.append(f"{prefix}: {left!r} != {right!r}")
            return
        if left != right:
            diffs.append(f"{prefix}: {left!r} != {right!r}")

    walk(a, b, path)
    return diffs


def run_alignment(
    config: Mapping[str, Any],
    manifest: Manifest,
    device: str,
    run_dir: Path,
    reference: str | None,
    repeat: int,
) -> Dict[str, Any]:
    forced = {
        "topology": {"policy": "fixed", "migration": {"mode": "hard"}},
        "eval": {"rounds": [1]},
        "checkpoints": {"rounds": [1]},
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in ("alignment_report.json", "rounds.jsonl", "events.jsonl", "run_config.json"):
        stale = run_dir / stale_name
        if stale.exists():
            stale.unlink()
    reports: List[Dict[str, Any]] = []
    work_dirs: List[Path] = []
    for index in range(max(1, repeat)):
        work = run_dir / f"_repeat_{index}"
        prepare_run_dir(work, overwrite=True)
        result = execute(
            config,
            manifest,
            device=device,
            run_dir=work,
            max_rounds=1,
            force_topology=forced,
            write_logs=True,
        )
        reports.append(build_alignment_report(result, manifest, device))
        work_dirs.append(work)

    report = reports[0]
    report["repeat"] = int(max(1, repeat))
    comparison: Dict[str, Any] = {"status": "not_requested"}

    def comparable(value: Mapping[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in value.items() if k not in {"repeat", "comparison"}}

    if repeat > 1:
        diffs = _diff(comparable(reports[0]), comparable(reports[1]))
        comparison = {
            "status": "identical" if not diffs else "mismatch",
            "diffs": diffs,
            "reference": "in_process_repeat",
        }
    if reference:
        with open(reference, "r", encoding="utf-8") as handle:
            ref = json.load(handle)
        diffs = _diff(comparable(ref), comparable(report))
        comparison = {
            "status": "identical" if not diffs else "mismatch",
            "diffs": diffs,
            "reference": str(reference),
        }
    report["comparison"] = comparison
    with open(run_dir / "alignment_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, sort_keys=True, indent=2)
        handle.write("\n")

    # Keep the detailed per-round artifacts from the first run, discard repeats.
    first_rounds = work_dirs[0] / "rounds.jsonl"
    first_events = work_dirs[0] / "events.jsonl"
    first_config = work_dirs[0] / "run_config.json"
    if first_rounds.exists():
        shutil.copy2(first_rounds, run_dir / "rounds.jsonl")
    if first_events.exists():
        shutil.copy2(first_events, run_dir / "events.jsonl")
    if first_config.exists():
        shutil.copy2(first_config, run_dir / "run_config.json")
    first_checkpoints = work_dirs[0] / "checkpoints"
    if first_checkpoints.exists():
        target_checkpoints = run_dir / "checkpoints"
        if target_checkpoints.exists():
            shutil.rmtree(target_checkpoints)
        shutil.copytree(first_checkpoints, target_checkpoints)
    for work in work_dirs:
        shutil.rmtree(work, ignore_errors=True)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FedPDC unified runner")
    parser.add_argument("--config", default=None, help="method config (A/B/C/P)")
    parser.add_argument("--manifest", default=None, help="override manifest path")
    parser.add_argument("--seed", type=int, default=None, help="paired seed; derives a per-seed manifest path")
    parser.add_argument("--device", default=None, help="cpu or cuda:N")
    parser.add_argument("--run-dir", default=None, help="output directory under runs/")
    parser.add_argument("--rounds", type=int, default=None, help="cap the number of rounds")
    parser.add_argument("--overwrite", action="store_true", help="replace a non-empty run directory")
    parser.add_argument("--alignment-report", action="store_true", help="run the first-round alignment check")
    parser.add_argument("--reference", default=None, help="reference alignment_report.json to compare")
    parser.add_argument("--repeat", type=int, default=1, help="run alignment N times in-process and compare")
    parser.add_argument("--replay-events", default=None, help="replay topology events from a source run's events.jsonl")
    parser.add_argument("--topology-report", default=None, metavar="RUN_DIR", help="export topology diagnostics for a finished run")
    parser.add_argument("--compare-runs", default=None, help="comma-separated RUN_DIR or NAME=RUN_DIR entries")
    parser.add_argument("--multiseed-report", default=None, metavar="ROOT", help="paired-seed report over ROOT/s<seed>/<method>")
    parser.add_argument("--seeds", default="9301,9302,9303,9304,9305")
    parser.add_argument("--methods", default="A,B,C,P")
    parser.add_argument("--manifest-pattern", default=None, help="per-seed manifest pattern, e.g. manifests/synthetic_s{seed}.json")
    parser.add_argument("--focus-rounds", default="30,60", help="comma-separated rounds for topology diagnostics")
    args = parser.parse_args(argv)

    if args.topology_report or args.compare_runs or args.multiseed_report:
        if args.config:
            cfg = load_config(args.config)
        else:
            cfg = {"protocol": {}, "manifest": args.manifest}
        if args.manifest:
            cfg["manifest"] = args.manifest
        if not cfg.get("manifest"):
            parser.error("--manifest (or --config with manifest) is required for analysis")
        manifest = Manifest.load(resolve_path(cfg["manifest"]))
        focus = [int(x) for x in args.focus_rounds.split(",") if x.strip()]
        if args.topology_report:
            for run_path in [p for p in args.topology_report.split(",") if p.strip()]:
                report = build_topology_report(resolve_path(run_path), manifest, focus_rounds=focus)
                print(json.dumps({
                    "topology_report": report["output"],
                    "counters": report["counters"],
                    "triggers": len(report["triggers"]),
                }, indent=2))
        if args.compare_runs:
            named: Dict[str, str] = {}
            for item in [p for p in args.compare_runs.split(",") if p.strip()]:
                if "=" in item:
                    name, path = item.split("=", 1)
                else:
                    name, path = Path(item).name, item
                named[name] = str(resolve_path(path))
            comparison = build_run_comparison(named, manifest)
            if args.run_dir:
                out = resolve_path(args.run_dir)
                out.mkdir(parents=True, exist_ok=True)
                output = out / "method_comparison.json"
            else:
                first = Path(next(iter(named.values())))
                output = first / "analysis" / "method_comparison.json"
                output.parent.mkdir(parents=True, exist_ok=True)
            with open(output, "w", encoding="utf-8") as handle:
                json.dump(comparison, handle, sort_keys=True, indent=2)
                handle.write("\n")
            print(json.dumps({
                "comparison": str(output),
                "deltas": comparison["deltas"],
                "runs": list(named),
            }, indent=2))
        if args.multiseed_report:
            seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
            methods = [x for x in args.methods.split(",") if x.strip()]
            root = resolve_path(args.multiseed_report)
            if args.manifest_pattern:
                manifest_paths = {
                    seed: resolve_path(args.manifest_pattern.format(seed=seed))
                    for seed in seeds
                }
            else:
                base_manifest = str(cfg.get("manifest", ""))
                if not re.search(r"_s\d+", base_manifest):
                    parser.error("--manifest-pattern is required when the manifest path has no _s<seed> suffix")
                manifest_paths = {
                    seed: resolve_path(re.sub(r"_s\d+", f"_s{seed}", base_manifest))
                    for seed in seeds
                }
            manifests = {seed: Manifest.load(path) for seed, path in manifest_paths.items()}
            seed_dirs = {
                seed: {method: root / f"s{seed}" / method for method in methods}
                for seed in seeds
            }
            report = build_multiseed_report(seed_dirs, manifests)
            if args.run_dir:
                output_dir = resolve_path(args.run_dir)
            else:
                output_dir = root / "analysis"
            output_dir.mkdir(parents=True, exist_ok=True)
            output = output_dir / "multiseed_summary.json"
            with open(output, "w", encoding="utf-8") as handle:
                json.dump(report, handle, sort_keys=True, indent=2)
                handle.write("\n")
            print(json.dumps({
                "multiseed_summary": str(output),
                "seeds": seeds,
                "method_means": {
                    method: {
                        key: report["method_stats"][method][key]["mean"]
                        for key in ("final_accuracy", "average_accuracy", "drift_window_accuracy")
                    }
                    for method in methods
                },
                "delta_means": {
                    label: {
                        key: values[key]["mean"]
                        for key in ("final_accuracy", "average_accuracy", "drift_window_accuracy")
                    }
                    for label, values in report["deltas"].items()
                },
            }, indent=2))
        return 0

    if not args.config:
        parser.error("--config is required for training")
    cfg = load_config(args.config)
    if args.seed is not None:
        seed = int(args.seed)
        cfg.setdefault("run", {})["seed"] = seed
        cfg.setdefault("protocol", {})["seed"] = seed
        dataset_cfg = cfg["protocol"].setdefault("dataset", {})
        dataset_cfg["seed"] = seed
        cfg.setdefault("train", {})["seed"] = seed
        if args.manifest is None:
            manifest_path = Path(str(cfg["manifest"]))
            stem = re.sub(r"_s\d+$", "", manifest_path.stem)
            cfg["manifest"] = str(manifest_path.with_name(f"{stem}_s{seed}{manifest_path.suffix}"))
    if args.manifest:
        cfg["manifest"] = args.manifest
    if args.replay_events:
        cfg.setdefault("topology", {}).setdefault("replay", {})
        cfg["topology"]["replay"]["enabled"] = True
        cfg["topology"]["replay"]["path"] = args.replay_events
    device = args.device or str(cfg.get("run", {}).get("device", "cpu"))

    manifest_path = resolve_path(cfg["manifest"])
    manifest = ensure_manifest(cfg["protocol"], manifest_path)

    if args.alignment_report:
        default_name = f"alignment_{Path(args.config).stem}"
        run_dir = resolve_path(args.run_dir) if args.run_dir else (PROJECT_ROOT / "runs" / default_name)
        report = run_alignment(
            cfg,
            manifest,
            device=device,
            run_dir=run_dir,
            reference=args.reference,
            repeat=args.repeat,
        )
        print(json.dumps({
            "alignment_report": str(run_dir / "alignment_report.json"),
            "s0_hash": report["s0_hash"],
            "comparison": report["comparison"],
        }, indent=2))
        return 0 if report["comparison"].get("status") in {"identical", "not_requested"} else 2

    run_name = str(cfg.get("run", {}).get("name", Path(args.config).stem))
    if args.run_dir:
        run_dir = resolve_path(args.run_dir)
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = resolve_path(cfg.get("run", {}).get("output_root", "runs")) / f"{run_name}_{manifest.content_hash[:8]}_{stamp}"
    prepare_run_dir(run_dir, overwrite=args.overwrite)
    result = execute(
        cfg,
        manifest,
        device=device,
        run_dir=run_dir,
        max_rounds=args.rounds,
    )
    print(json.dumps({
        "run_dir": str(run_dir),
        "manifest_hash": manifest.content_hash,
        "s0_hash": result["summary"]["s0_hash"],
        "final_accuracy": result["summary"]["final_accuracy"],
        "average_accuracy": result["summary"]["average_accuracy"],
        "comm": result["summary"]["comm"],
        "topology": result["summary"]["topology"],
        "active_experts": result["summary"]["active_experts"],
    }, indent=2))
    return 0




# ---------------------------------------------------------------------------
# FedCCFA baseline runner (same manifest, S0 and evaluation protocol)
# ---------------------------------------------------------------------------


def execute_fedccfa(
    config: Mapping[str, Any],
    manifest: Manifest,
    device: str | torch.device,
    run_dir: Path,
    max_rounds: int | None = None,
    write_logs: bool = True,
) -> Dict[str, Any]:
    cfg = config
    seed = int(cfg.get("run", {}).get("seed", manifest.seed))
    if seed != manifest.seed:
        raise SystemExit(
            f"run.seed={seed} differs from manifest.seed={manifest.seed}"
        )
    torch.manual_seed(seed)
    np.random.seed(seed)
    thread_env = os.environ.get("FEDPDC_TORCH_THREADS")
    if thread_env:
        torch.set_num_threads(max(1, int(thread_env)))
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = torch.device(device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = dict(cfg.get("model", {}))
    arch = str(model_cfg.get("arch", "smallcnn"))
    model_width = model_cfg.get("width")
    fedccfa_cfg = dict(cfg.get("fedccfa", {}))
    if int(fedccfa_cfg.get("num_classes", manifest.num_classes)) != manifest.num_classes:
        raise SystemExit("fedccfa.num_classes must match manifest.num_classes")
    eval_rounds = {int(r) for r in cfg.get("eval", {}).get("rounds", [])}

    writer = RunWriter(run_dir, cfg, manifest.content_hash)
    if write_logs:
        writer.write_run_config()

    server = FedCCFAServer(
        input_shape=manifest.input_shape,
        num_classes=manifest.num_classes,
        seed=seed,
        config=cfg,
        num_clients=manifest.num_clients,
    )
    clients = {
        client_id: FedCCFAClient(
            client_id=client_id,
            input_shape=manifest.input_shape,
            num_classes=manifest.num_classes,
            init_head_state=server.init_head_state,
            fedccfa_cfg=fedccfa_cfg,
            arch=arch,
            width=model_width,
            seed=seed,
        )
        for client_id in range(manifest.num_clients)
    }
    evaluator = FixedClientEvaluator(
        manifest,
        device=device,
        batch_size=int(cfg.get("eval", {}).get("batch_size", 256)),
        arch=arch,
        width=model_width,
    )
    writer.log_event(
        {
            "event": "init",
            "algorithm": "fedccfa",
            "s0_hash": server.s0_hash,
            "descriptor_upload_bytes": 0,
        }
    )

    total_rounds = manifest.rounds if max_rounds is None else min(manifest.rounds, int(max_rounds))
    round_records: List[Dict[str, Any]] = []
    for round_idx in range(1, total_rounds + 1):
        writer.timer.reset()
        round_comm = {
            "train_upload_bytes": 0,
            "train_download_bytes": 0,
            "train_download_objects": 0,
            "eval_download_bytes": 0,
            "eval_upload_bytes": 0,
            "descriptor_upload_bytes": 0,
        }
        participants = list(manifest.participants_for(round_idx))
        full_server_state = server.global_state()
        full_bytes = tensor_bytes(full_server_state)
        round_comm["train_download_bytes"] += full_bytes * len(participants)
        round_comm["train_download_objects"] += len(participants)
        full_state_hash = state_hash(full_server_state)

        writer.timer.start("train")
        results = []
        client_records: List[Dict[str, Any]] = []
        for client_id in participants:
            x, y = manifest.get_client_data(round_idx, client_id)
            result = clients[client_id].train_round(
                round_idx, server.global_backbone_state, x, y, device=device
            )
            results.append(result)
            round_comm["train_upload_bytes"] += int(result.upload_bytes)
            client_records.append(
                {
                    "client": int(client_id),
                    "expert": 0,
                    "transition": False,
                    "payload_expert_ids": [0],
                    "payload_state_hashes": [full_state_hash],
                    "payload_objects": 1,
                    "download_bytes": int(full_bytes),
                    "upload_bytes": int(result.upload_bytes),
                    "descriptor_bytes": 0,
                    "descriptor_hash": None,
                    "update_hash": state_hash(result.trained_head),
                    "n_samples": int(result.n_samples),
                    "num_batches": int(result.num_batches),
                    "loss": float(result.loss),
                    "local_only_state_bytes": 0,
                }
            )
        writer.timer.stop("train")

        writer.timer.start("aggregate")
        agg_rep = server.aggregate_representation(results)
        backbone_bytes = tensor_bytes(server.global_backbone_state)
        round_comm["train_download_bytes"] += backbone_bytes * len(participants)
        round_comm["train_download_objects"] += len(participants)

        clustered = bool(fedccfa_cfg.get("clustered_protos", True))
        merge_info: Dict[str, Any]
        if clustered:
            merge = server.merge_classifiers(results)
            new_heads = merge["new_heads"]
            proto_updates = merge["proto_updates"]
            merge_info = merge["stats"]
            for client_id in participants:
                clients[client_id].personalized_head = {
                    k: v.detach().cpu().clone() for k, v in new_heads[client_id].items()
                }
                for label, proto in proto_updates[client_id].items():
                    clients[client_id].global_protos[label] = proto.detach().cpu().clone()
                server.client_heads[client_id] = {
                    k: v.detach().cpu().clone() for k, v in new_heads[client_id].items()
                }
            round_comm["train_download_bytes"] += int(merge_info.get("download_bytes", 0))
            round_comm["train_download_objects"] += int(merge_info.get("download_objects", 0))
        else:
            merge_info = server.aggregate_prototypes(results)
            for client_id in participants:
                clients[client_id].global_protos = [
                    None if proto is None else proto.detach().cpu().clone()
                    for proto in server.global_protos
                ]
                server.client_heads[client_id] = {
                    k: v.detach().cpu().clone()
                    for k, v in clients[client_id].personalized_head.items()
                }
        writer.timer.stop("aggregate")

        eval_record = None
        if round_idx in eval_rounds:
            writer.timer.start("eval")
            evaluation = evaluator.evaluate(server, round_idx)
            writer.ledger.add_eval(evaluation.download_bytes, 0, evaluation.objects_sent)
            round_comm["eval_download_bytes"] += int(evaluation.download_bytes)
            eval_record = evaluation.as_dict()
            writer.timer.stop("eval")

        writer.ledger.add_train(
            upload=round_comm["train_upload_bytes"],
            download=round_comm["train_download_bytes"],
            download_objects=round_comm["train_download_objects"],
        )
        round_record = {
            "round": int(round_idx),
            "participants": [int(c) for c in participants],
            "descriptor_timing": "none",
            "replay": False,
            "descriptor_hashes": {},
            "topology": {
                "triggered": False,
                "reclustered": True,
                "accepted": True,
                "detector_triggers": 0,
                "recluster_runs": 0,
                "accepted_candidates": 0,
                "client_expert_changes": 0,
                "created_experts": [],
                "removed_experts": [],
                "migration_clients": [],
                "event": {"event": "fedccfa", "algorithm": "fedccfa"},
            },
            "clients": client_records,
            "aggregate": {**agg_rep, "classifier_merge": merge_info},
            "fedccfa": merge_info,
            "eval": eval_record,
            "comm_round": {k: int(v) for k, v in round_comm.items()},
            "timings": writer.timer.snapshot(),
            "server": {
                "active_experts": [0],
                "assignment_sizes": {"0": manifest.num_clients},
                "pending_transitions": 0,
            },
            "checkpoint": None,
        }
        round_records.append(round_record)
        if write_logs:
            writer.log_round(round_record)

    final_global_hash = state_hash(server.global_state())
    extra = {
        "manifest_hash": manifest.content_hash,
        "s0_hash": server.s0_hash,
        "algorithm": "fedccfa",
        "final_expert_hashes": {"0": final_global_hash},
        "final_assignment": {str(c): 0 for c in range(manifest.num_clients)},
        "active_experts": [0],
        "topology_history": [],
    }
    summary = writer.write_summary(extra) if write_logs else writer.summary(extra)
    if write_logs:
        writer.close()
    return {
        "config": cfg,
        "init": {"s0_hash": server.s0_hash, "algorithm": "fedccfa"},
        "rounds": round_records,
        "summary": summary,
        "final_expert_hashes": {"0": final_global_hash},
    }


if __name__ == "__main__":
    raise SystemExit(main())
