from pathlib import Path

from ase import Atoms
from ase.db import connect
from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from src.data.prepare_iron_oxide import (
    file_sha256, geometry_id, geometry_splits, is_iron_oxide, prepare, window_spectrum,
)
from src.config import load_training_config


def test_geometry_group_ignores_absorber_site_and_atom_order_but_not_structure():
    atoms = Atoms("Fe2O", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                  cell=[5, 5, 5], pbc=True, tags=[1, 0, 0])
    another_site = atoms.copy()
    another_site.set_tags([0, 1, 0])
    assert geometry_id(atoms) == geometry_id(another_site[[2, 0, 1]])
    moved = atoms.copy()
    moved.positions[1, 0] += 0.01
    assert geometry_id(atoms) != geometry_id(moved)
    moved = atoms.copy()
    moved.set_cell([6, 5, 5])
    assert geometry_id(atoms) != geometry_id(moved)


def test_geometry_splits_are_disjoint_reproducible_and_nested_with_unequal_site_counts():
    records = []
    for geometry in range(40):
        for _ in range(1 + geometry % 4):
            records.append(dict(graph_index=len(records), geometry_id=str(geometry),
                                composition="Fe1O1" if geometry < 20 else "Fe2O3"))
    splits, membership = geometry_splits(records)
    assert (splits, membership) == geometry_splits(records)
    assert membership != geometry_splits(records, seed=43)[1]
    sets = [set(splits[key]) for key in ("train_100", "val_tune", "val_final")]
    assert set.union(*sets) == set(range(len(records)))
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    for key, split in (("train_100", "train"), ("val_tune", "validation"), ("val_final", "test")):
        for record in records:
            assert (record["graph_index"] in splits[key]) == (membership[record["geometry_id"]] == split)
    assert set(splits["train_10"]) <= set(splits["train_25"]) <= set(splits["train_50"]) <= sets[0]


def test_window_selects_near_edge_instead_of_the_raw_pre_edge_minimum():
    energy = np.linspace(-55, 150, 411)
    spectrum = np.column_stack((energy, 1 + 0.002 * energy))
    result = window_spectrum(spectrum)
    assert result.shape == (100, 2)
    np.testing.assert_allclose(result[[0, -1], 0], [0, 55])
    np.testing.assert_allclose(result[[0, -1], 1], [0.99, 1.1])
    with pytest.raises(ValueError, match="cover"):
        window_spectrum(spectrum[energy > 0])


def test_filter_retains_other_iron_oxide_stoichiometries_and_multi_absorbers():
    assert is_iron_oxide(Atoms("Fe2O3", tags=[1, 1, 0, 0, 0]), 26)
    assert not is_iron_oxide(Atoms("FeP", tags=[1, 0]), 26)
    assert not is_iron_oxide(Atoms("FeO", tags=[0, 1]), 8)


def test_prepare_end_to_end_preserves_inputs_and_graph_index_mapping(tmp_path):
    source = tmp_path / "source.db"
    energy = np.linspace(-55, 150, 411)
    with connect(str(source)) as db:
        for group in range(12):
            for site in range(2):
                atoms = Atoms("Fe2O2", positions=[[0, 0, 0], [1 + group / 20, 0, 0],
                                                 [0, 1, 0], [0, 0, 1]],
                              cell=[5, 5, 5], pbc=True,
                              tags=[int(site == 0), int(site == 1), 0, 0])
                db.write(atoms, absorber_z=26, E0=7112.0, source=f"family/run_{group}_{site}",
                         data={"xanes": np.column_stack((energy, 1 + 0.002 * energy + site / 10))})
        db.write(Atoms("Cr", tags=[1]), absorber_z=24, E0=5989.0,
                 data={"xanes": np.column_stack((energy, np.ones_like(energy)))})
    checkpoint = tmp_path / "foundation.pt"
    torch.save(dict(model_config=dict(spectrum_readout="direct", num_energy_points=100,
                                     pred_E0_target="energy_origin", emin=0., emax=55.),
                    data_config=dict(spectrum_normalization="per_spectrum"),
                    epoch=1, checkpoint_model="ema"), checkpoint)
    original_hash = file_sha256(source)
    output = tmp_path / "prepared"
    summary = prepare(source, output, checkpoint)
    assert file_sha256(source) == original_hash
    assert summary["retained_rows"] == 24
    assert summary["excluded_rows"] == 1
    assert summary["geometry_groups"] == 12
    assert summary["graphs_built"]
    assert (output / summary["processed_cache"]).is_file()
    with connect(str(output / "raw/iron_oxide.db")) as db:
        row = db.get(id=1)
        assert row.energy_origin_abs == 7107.0
        assert row.core_level == "K"
        np.testing.assert_allclose(row.data["xanes"][[0, -1], 0], [0, 55])
    with pytest.raises(FileExistsError):
        prepare(source, output, checkpoint)


def test_experiment_configs_share_architecture_data_and_evaluation():
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        configs = [compose(config_name=f"iron_oxide_{method}")
                   for method in ("scratch", "readout", "full")]
        for field in ("model", "data", "inference"):
            values = [OmegaConf.to_container(config[field], resolve=True) for config in configs]
            assert values[0] == values[1] == values[2]
        assert configs[0].training.load_path is None
        assert configs[1].training.load_path == configs[2].training.load_path
        assert configs[1].training.trainable_modules == ["readout_moe"]
        assert configs[2].training.trainable_modules == ["all"]
        for config in configs:
            assert config.training.seed == 42
            assert config.training.lambda_e0 == 0
            assert not config.training.use_loss_annealing
            assert config.training.ema.start_step == 0
            assert config.training.load_mode == "finetune"
            assert "runs/" in config.training.run_dir
        assert len({config.training.run_dir for config in configs}) == 3


def test_actual_config_loader_composes_inheritance_and_paired_run_overrides():
    root = Path(__file__).resolve().parents[1]
    config = load_training_config(root / "configs/iron_oxide_readout.yaml", [
        "experiment.train_fraction=25", "training.seed=43", "training.lr=0.0001"])
    assert config.model.mul_0 == 128
    assert config.data.train_indices_path == "splits/train_25.txt"
    assert config.training.seed == 43
    assert "/readout/fraction_25/seed_43/lr_0.0001" in config.training.run_dir


def test_actual_config_loader_keeps_standalone_saved_config_support(tmp_path):
    path = tmp_path / "saved.yaml"
    path.write_text("defaults:\n  - _self_\ntraining:\n  lr: 0.001\n", encoding="utf-8")
    config = load_training_config(path, ["training.lr=0.0003"])
    assert config.training.lr == 0.0003
