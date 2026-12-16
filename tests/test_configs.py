from pathlib import Path

from run import PROJECT_ROOT, load_config

CONFIG_NAMES = ["A_fixed.json", "B_online_hard.json", "C_online_blend.json", "P_periodic_hard.json"]


def test_comparators_share_manifest_seed_and_exchange_scope():
    configs = {name: load_config(PROJECT_ROOT / "configs" / name) for name in CONFIG_NAMES}
    manifests = {cfg["manifest"] for cfg in configs.values()}
    seeds = {cfg["run"]["seed"] for cfg in configs.values()}
    comm = {str(cfg["comm"]) for cfg in configs.values()}
    descriptors = {str(cfg["descriptor"]) for cfg in configs.values()}
    assert manifests == {"manifests/synthetic_s9301.json"}
    assert seeds == {9301}
    assert len(comm) == 1
    assert len(descriptors) == 1


def test_only_refresh_policy_and_migration_differ():
    configs = {name: load_config(PROJECT_ROOT / "configs" / name) for name in CONFIG_NAMES}
    assert configs["A_fixed.json"]["topology"]["policy"] == "fixed"
    assert configs["B_online_hard.json"]["topology"]["policy"] == "online"
    assert configs["C_online_blend.json"]["topology"]["policy"] == "online"
    assert configs["P_periodic_hard.json"]["topology"]["policy"] == "periodic"
    assert configs["B_online_hard.json"]["topology"]["migration"]["mode"] == "hard"
    assert configs["C_online_blend.json"]["topology"]["migration"]["mode"] == "blend"
    assert configs["A_fixed.json"]["topology"]["migration"]["mode"] == "hard"
    assert configs["P_periodic_hard.json"]["topology"]["migration"]["mode"] == "hard"
