import numpy as np
import torch

from client import ClientDescriptor, FedClient, LocalTrainConfig, select_keys, tensor_bytes
from server import Server, Transition
from topology import initial_grouping


def _server():
    server = Server(
        input_shape=(3, 8, 8),
        num_classes=4,
        seed=7,
        config={
            "comm": {
                "download_keys": ["backbone", "head"],
                "upload_keys": ["backbone", "head"],
            }
        },
    )
    cache = {}
    for client in (0, 1, 2):
        cache[client] = ClientDescriptor(client, 1, "label_hist", np.array([1.0, 0.0]))
    for client in (3, 4, 5):
        cache[client] = ClientDescriptor(client, 1, "label_hist", np.array([0.0, 1.0]))
    result = initial_grouping(
        cache,
        {
            "dbscan": {"eps": 0.2, "min_samples": 2, "metric": "euclidean"},
            "noise": "assign_nearest",
            "initial": {"fallback_single_cluster": True},
        },
        round_idx=1,
    )
    server.sync_topology(result, round_idx=1)
    return server


def test_server_side_blend_sends_one_object():
    server = _server()
    old_expert = server.assignment[0]
    new_expert = server.assignment[3]
    server.transitions[0] = Transition(0, old_expert, new_expert, 1, 0.5, "server", "blend")
    payload = server.build_payload(0, round_idx=2)
    assert payload.objects_sent == 1
    assert len(payload.states) == 1
    assert payload.bytes == tensor_bytes(payload.states[0])
    assert payload.transition


def test_client_side_blend_sends_two_objects_and_charges_both():
    server = _server()
    old_expert = server.assignment[0]
    new_expert = server.assignment[3]
    server.transitions[0] = Transition(0, old_expert, new_expert, 1, 0.5, "client", "blend")
    payload = server.build_payload(0, round_idx=2)
    assert payload.objects_sent == 2
    assert len(payload.states) == 2
    assert payload.bytes == sum(tensor_bytes(state) for state in payload.states)
    assert payload.bytes > tensor_bytes(payload.states[0])


def test_client_only_uploads_configured_scopes_and_keeps_local_state():
    client = FedClient(0, (3, 8, 8), 4)
    model = __import__("client").build_model((3, 8, 8), 4, seed=3)
    client.set_start_model([model.state_dict()])
    x = np.random.default_rng(0).normal(size=(16, 3, 8, 8)).astype(np.float32)
    y = np.arange(16, dtype=np.int64) % 4
    result = client.train(
        round_idx=1,
        x=x,
        y=y,
        train_cfg=LocalTrainConfig(epochs=1, batch_size=8, lr=0.01, seed=123),
        upload_scopes=["head"],
        descriptor_cfg={"enabled": True, "type": "label_hist"},
        device="cpu",
    )
    assert result.uploaded_state
    assert all(key.startswith("head.") for key in result.uploaded_state)
    assert any(key.startswith("backbone.") for key in client.model_state)
    assert result.upload_bytes == tensor_bytes(result.uploaded_state)
    assert client.local_only_state_bytes() > 0
    assert set(select_keys(client.model_state, ["head"])) == set(result.uploaded_state)
