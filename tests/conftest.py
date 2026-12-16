import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from protocol import Manifest, build_manifest, save_manifest  # noqa: E402


@pytest.fixture
def tiny_protocol():
    return {
        "seed": 123,
        "rounds": 4,
        "num_clients": 8,
        "participants_per_round": 4,
        "shard_size": 30,
        "num_groups": 2,
        "drift_rounds": [2],
        "drift_clients_per_round": 2,
        "eval_clients": 4,
        "eval_samples_per_client": 10,
        "dataset": {
            "name": "synthetic",
            "seed": 123,
            "num_classes": 4,
            "num_train": 800,
            "num_test": 400,
            "channels": 3,
            "height": 8,
            "width": 8,
            "noise": 1.0,
            "separation": 2.5,
        },
    }


@pytest.fixture
def tiny_manifest(tmp_path, tiny_protocol):
    path = tmp_path / "manifest.json"
    save_manifest(build_manifest(tiny_protocol), path)
    return Manifest.load(path)


@pytest.fixture
def tiny_config(tiny_manifest):
    return {
        "run": {"seed": 123, "device": "cpu", "name": "tiny"},
        "manifest": tiny_manifest.path,
        "protocol": {},
        "train": {
            "epochs": 1,
            "batch_size": 16,
            "lr": 0.05,
            "momentum": 0.9,
            "weight_decay": 0.0,
            "seed": 123,
        },
        "descriptor": {"enabled": True, "type": "label_hist", "timing": "pre_update"},
        "comm": {
            "download_keys": ["backbone", "head"],
            "upload_keys": ["backbone", "head"],
            "upload_descriptors": True,
            "share_backbone": False,
        },
        "topology": {
            "policy": "fixed",
            "period": 1,
            "online": {
                "min_interval": 1,
                "move_threshold": 0.25,
                "trigger_fraction": 0.1,
                "mean_threshold": 0.03,
            },
            "dbscan": {"eps": 0.3, "min_samples": 2, "metric": "euclidean"},
            "stale_after": 3,
            "noise": "assign_nearest",
            "accept": {"min_clusters": 1, "max_clusters": 8, "min_cluster_size": 1},
            "alignment": {"min_overlap": 1},
            "migration": {
                "mode": "hard",
                "blend_weight": 0.5,
                "blend_rounds": 1,
                "blend_side": "server",
            },
            "initial": {"fallback_single_cluster": True},
        },
        "eval": {"rounds": [1], "batch_size": 64},
        "checkpoints": {"rounds": []},
        "logging": {"per_client": True},
    }
