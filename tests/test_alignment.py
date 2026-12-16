import json

from run import run_alignment


def test_first_round_alignment_is_repeatable(tiny_config, tiny_manifest, tmp_path):
    run_dir = tmp_path / "alignment"
    report = run_alignment(
        tiny_config,
        tiny_manifest,
        device="cpu",
        run_dir=run_dir,
        reference=None,
        repeat=2,
    )
    assert report["comparison"]["status"] == "identical"
    assert report["round1"]["payloads"]
    assert report["round1"]["updates"]
    assert report["round1"]["aggregate"]["updated_experts"]
    assert report["round1"]["eval"]["total_samples"] > 0
    stored = json.loads((run_dir / "alignment_report.json").read_text())
    assert stored["s0_hash"] == report["s0_hash"]
    assert stored["kind"] == "first_round_alignment"


def test_descriptor_upload_bytes_are_counted_in_comm_ledger(tiny_config, tiny_manifest, tmp_path):
    import copy
    from run import execute

    with_desc = copy.deepcopy(tiny_config)
    with_desc["comm"]["upload_descriptors"] = True
    without_desc = copy.deepcopy(tiny_config)
    without_desc["comm"]["upload_descriptors"] = False

    a = execute(with_desc, tiny_manifest, "cpu", tmp_path / "with", max_rounds=1)
    b = execute(without_desc, tiny_manifest, "cpu", tmp_path / "without", max_rounds=1)
    round_descriptor_bytes = sum(
        int(record["comm_round"]["descriptor_upload_bytes"]) for record in a["rounds"]
    )
    init_descriptor_bytes = int(a["init"]["descriptor_upload_bytes"])
    delta = (
        a["summary"]["comm"]["train_upload_bytes"]
        - b["summary"]["comm"]["train_upload_bytes"]
    )
    assert delta == init_descriptor_bytes + round_descriptor_bytes
    assert round_descriptor_bytes > 0
