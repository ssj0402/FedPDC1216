import os

import pytest

from protocol import (
    Manifest,
    ProtocolError,
    build_manifest,
    open_drift_schedule_for_analysis,
    save_manifest,
)


def test_manifest_is_deterministic(tiny_protocol):
    first = build_manifest(tiny_protocol)
    second = build_manifest(tiny_protocol)
    assert first == second
    assert first["content_hash"] == second["content_hash"]
    assert first["participants"] == second["participants"]


def test_manifest_is_read_only_and_hash_checked(tiny_protocol, tmp_path):
    path = tmp_path / "m.json"
    digest = save_manifest(build_manifest(tiny_protocol), path)
    manifest = Manifest.load(path)
    assert manifest.content_hash == digest
    assert (os.stat(path).st_mode & 0o777) == 0o444
    with pytest.raises(ProtocolError):
        save_manifest(build_manifest(tiny_protocol), path)


def test_manifest_does_not_expose_drift_schedule(tiny_manifest):
    assert "drift_events" not in tiny_manifest.payload
    assert "client_phases" not in tiny_manifest.payload
    assert not hasattr(tiny_manifest, "drift_events")
    analysis = open_drift_schedule_for_analysis(tiny_manifest)
    assert isinstance(analysis, list)
    assert analysis and {"round", "clients"} <= set(analysis[0])


def test_participants_and_visible_data_are_manifest_owned(tiny_manifest):
    roster = tiny_manifest.participants_for(1)
    assert len(roster) == 4
    x, y = tiny_manifest.get_client_data(1, roster[0])
    assert len(x) == len(y) == 30
    assert tuple(sorted(tiny_manifest.participants_for(1))) == tuple(sorted(roster))


def test_fixed_eval_roster_follows_shifted_test_distribution(tiny_manifest):
    from protocol import open_drift_schedule_for_analysis

    drift = open_drift_schedule_for_analysis(tiny_manifest)
    drift_round = int(drift[0]["round"])
    drifted = {int(item["client"]) for item in drift[0]["clients"]}
    shared = drifted.intersection(tiny_manifest.eval_client_ids)
    assert shared, "tiny fixture should place a drifting client on the eval roster"
    client = sorted(shared)[0]
    before = set(tiny_manifest.get_eval_data(client, drift_round - 1)[1].tolist())
    after = set(tiny_manifest.get_eval_data(client, drift_round)[1].tolist())
    assert before != after
