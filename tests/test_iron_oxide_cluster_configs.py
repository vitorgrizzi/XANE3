import json
from pathlib import Path
import shutil
import sys

from omegaconf import OmegaConf
import pytest

from cluster.polaris.fix_remaining_configs import EXPERIMENTS, repair
from cluster.polaris.verify_bundle import verify
from scripts.build_iron_oxide_polaris_bundle import build
from src.config import load_training_config


REPO = Path(__file__).resolve().parents[1]
CONFIG_ENTRIES = dict(zip(EXPERIMENTS, ("readout", "scratch", "scratch_64_20_10",
                                      "scratch_32_16_8", "full")))


def legacy_config_bytes(entry="scratch"):
    cfg = load_training_config(REPO / "configs" / f"iron_oxide_{entry}.yaml")
    cfg.data.preprocessing.db_path = "raw/iron_oxide.db"
    return ("# Preserve this cluster config comment.\n" + OmegaConf.to_yaml(cfg)).encode()


@pytest.mark.parametrize("name", ["scratch", "scratch_64_20_10", "scratch_32_16_8", "readout", "full"])
def test_prepared_configs_satisfy_actual_training_cache_resolver(name, tmp_path):
    # Exercise the trainer's real entry check, without initializing an Accelerator/model.
    from src.train import resolve_processed_dataset_path

    cfg = load_training_config(REPO / "configs" / f"iron_oxide_{name}.yaml")
    cache = tmp_path / cfg.data.dataset_path
    cache.parent.mkdir(parents=True)
    cache.touch()
    result = resolve_processed_dataset_path(cfg.data.dataset_path,
                                            cfg.data.preprocessing.db_path, str(tmp_path))
    assert result["dataset_backend"] == "on_disk"
    assert result["root"] == str(tmp_path)
    with pytest.raises(ValueError, match="must be null"):
        resolve_processed_dataset_path(cfg.data.dataset_path, "raw/iron_oxide.db", str(tmp_path))


def test_repair_changes_only_the_conflicting_field_and_preserves_other_runs(tmp_path):
    originals = {}
    for name in EXPERIMENTS:
        directory = tmp_path / name
        directory.mkdir()
        original = legacy_config_bytes(CONFIG_ENTRIES[name])
        # Simulate cluster-specific edits that the patch must preserve.
        original = original.replace(b"  seed: 42", b"  seed: 123")
        (directory / "config.yaml").write_bytes(original)
        originals[name] = original
    unrelated = tmp_path / "unrelated_experiment"
    unrelated.mkdir()
    (unrelated / "config.yaml").write_text("leave unrelated runs alone\n")
    checkpoint = tmp_path / "best_model.pt"
    checkpoint.write_bytes(b"untouched checkpoint")
    repair(tmp_path)
    repaired = {}
    for name, original in originals.items():
        path = tmp_path / name / "config.yaml"
        assert path.with_name("config.yaml.before_cache_fix").read_bytes() == original
        before = OmegaConf.to_container(OmegaConf.create(original.decode()), resolve=False)
        before["data"]["preprocessing"]["db_path"] = None
        assert OmegaConf.to_container(OmegaConf.load(path), resolve=False) == before
        repaired[name] = path.read_bytes()
    repair(tmp_path)
    assert repaired == {name: (tmp_path / name / "config.yaml").read_bytes() for name in EXPERIMENTS}
    assert (unrelated / "config.yaml").read_text() == "leave unrelated runs alone\n"
    assert checkpoint.read_bytes() == b"untouched checkpoint"


def test_repair_adds_full_finetune_after_four_configs_were_already_fixed(tmp_path):
    originals = {}
    for name in EXPERIMENTS:
        directory = tmp_path / name
        directory.mkdir()
        original = legacy_config_bytes(CONFIG_ENTRIES[name])
        originals[name] = original
        if name == "full_finetune":
            (directory / "config.yaml").write_bytes(original)
        else:
            (directory / "config.yaml.before_cache_fix").write_bytes(original)
            (directory / "config.yaml").write_bytes(original.replace(
                b"db_path: raw/iron_oxide.db", b"db_path: null"))
    repair(tmp_path)
    assert set(EXPERIMENTS) == {"readout_only", "scratch_128_40_20", "scratch_64_20_10",
                                "scratch_32_16_8", "full_finetune"}
    for name in EXPERIMENTS:
        path = tmp_path / name / "config.yaml"
        cfg = OmegaConf.load(path)
        assert cfg.data.preprocessing.db_path is None
        assert path.with_name("config.yaml.before_cache_fix").read_bytes() == originals[name]
    full = OmegaConf.load(tmp_path / "full_finetune/config.yaml")
    assert full.training.load_mode == "finetune"
    assert full.training.load_path is not None
    assert list(full.training.trainable_modules) == ["all"]
    assert full.training.lr == 0.00003


def test_repair_checks_every_config_before_changing_any(tmp_path):
    for name in EXPERIMENTS:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.yaml").write_bytes(legacy_config_bytes())
    last = tmp_path / EXPERIMENTS[-1] / "config.yaml"
    last.write_text("data:\n  dataset_path: null\n")
    before = {path: path.read_bytes() for path in tmp_path.glob("*/config.yaml")}
    with pytest.raises(ValueError, match="no files changed"):
        repair(tmp_path)
    assert before == {path: path.read_bytes() for path in before}
    assert not list(tmp_path.rglob("*.before_cache_fix"))


def test_builder_and_preflight_enforce_processed_cache_contract(tmp_path):
    # Tiny packaging fixture: run the actual builder without copying the large cache.
    source = tmp_path / "source"
    shutil.copytree(REPO / "configs", source / "configs")
    shutil.copytree(REPO / "cluster/polaris", source / "cluster/polaris",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (source / "src").mkdir()
    (source / "src/train.py").write_text("# Packaging fixture; never executes training.\n")
    for name in ("requirements.txt", "requirements-cueq.txt", "pyproject.toml"):
        shutil.copy2(REPO / name, source / name)
    prepared = source / "data/fine-tune/iron_oxide"
    (prepared / "processed").mkdir(parents=True)
    cache_name = load_training_config(REPO / "configs/iron_oxide_scratch.yaml").data.dataset_path
    (prepared / cache_name).write_bytes(b"fixture graph cache")
    (prepared / "splits").mkdir()
    for name in ("train_100", "val_tune", "val_final"):
        (prepared / "splits" / f"{name}.txt").write_text("0\n")
    summary = dict(processed_cache=cache_name, graphs_built=True, source_db="original.db",
                   source_sha256="fixture", foundation_sha256="fixture")
    (prepared / "summary.json").write_text(json.dumps(summary))
    staging = tmp_path / "bundle"
    build(source, staging, tmp_path / "bundle.zip", "/grand/fixture")
    for path in staging.glob("*/config.yaml"):
        assert OmegaConf.load(path).data.preprocessing.db_path is None
    config_path = staging / "scratch_128_40_20/config.yaml"
    assert verify(config_path, local_root=staging)["preflight_passed"]
    cfg = OmegaConf.load(config_path)
    cfg.data.preprocessing.db_path = "raw/iron_oxide.db"
    OmegaConf.save(cfg, config_path)
    with pytest.raises(ValueError, match="db_path must be null"):
        verify(config_path, local_root=staging, check_shared=False)


def test_ensemble_preflight_rejects_old_config_before_launch(tmp_path, monkeypatch):
    (tmp_path / "shared/code/src").mkdir(parents=True)
    (tmp_path / "shared/code/src/train.py").touch()
    checkpoint = tmp_path / "best_model.pt"
    checkpoint.touch()
    for name, entry in CONFIG_ENTRIES.items():
        cfg = load_training_config(REPO / "configs" / f"iron_oxide_{entry}.yaml")
        cfg.data.root = str(tmp_path / "shared/iron_oxide")
        for key in ("dataset_path", "train_indices_path", "val_indices_path", "final_val_indices_path"):
            target = Path(cfg.data.root) / cfg.data[key]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
        if name in ("readout_only", "full_finetune"):
            cfg.training.load_path = str(checkpoint)
        cfg.training.run_dir = str(tmp_path / name / "results/run")
        (tmp_path / name).mkdir()
        OmegaConf.save(cfg, tmp_path / name / "config.yaml")
    launcher = (REPO / "cluster/polaris/train_remaining_4x4.pbs").read_text()
    preflight = launcher.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    monkeypatch.setattr(sys, "argv", ["preflight", str(tmp_path)])
    exec(compile(preflight, "ensemble_preflight", "exec"), {})
    config = tmp_path / "readout_only/config.yaml"
    cfg = OmegaConf.load(config)
    cfg.data.preprocessing.db_path = "raw/iron_oxide.db"
    OmegaConf.save(cfg, config)
    with pytest.raises(ValueError, match="db_path must be null"):
        exec(compile(preflight, "ensemble_preflight", "exec"), {})
    cfg.data.preprocessing.db_path = None
    OmegaConf.save(cfg, config)
    config = tmp_path / "full_finetune/config.yaml"
    cfg = OmegaConf.load(config)
    cfg.training.trainable_modules = ["readout_moe"]
    OmegaConf.save(cfg, config)
    with pytest.raises(ValueError, match="full_finetune: expected training.trainable_modules"):
        exec(compile(preflight, "ensemble_preflight", "exec"), {})
