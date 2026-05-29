import os
import shutil
from types import SimpleNamespace

import numpy as np
import torch

from src.inference import mask_unsupported_intensities, prediction_support_count
from src.model import XANES_E3GNN
from src.train import compute_energy_support_count_by_z_core
from src.train import copy_energy_support_to_model
from src.train import load_model_weights as load_training_model_weights
from src.data.dataset import XANESOnDiskDataset
from test_data import _make_native_grid_test_db, _make_test_db


def test_fixed_energy_support_uses_sqlite_columns_without_graph_deserialization():
    tmp = os.path.abspath(os.path.join(".tmp_tests", "energy_support_sqlite_fast"))
    if os.path.exists(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    db_path = os.path.join(tmp, "test.db")
    root = os.path.join(tmp, "dataset_root")

    dataset = None
    try:
        _make_test_db(db_path)
        dataset = XANESOnDiskDataset(
            root=root,
            db_path=db_path,
            r_max=5.0,
            emin=-30.0,
            emax=100.0,
            num_energy_points=150,
            spectrum_normalization="per_element",
            core_level_to_id={"K": 0, "L3": 3},
            preprocess=True,
            pred_E0_target="E0",
        )

        original_get = dataset.get

        def _fail_get(idx):
            raise AssertionError("energy support should not deserialize graph rows")

        dataset.get = _fail_get
        try:
            counts = compute_energy_support_count_by_z_core(
                torch.utils.data.Subset(dataset, [1]),
                torch.tensor([-5.0, 0.0, 5.0]),
                energy_grid_mode="fixed",
                max_z=30,
                num_core_levels=4,
            )
        finally:
            dataset.get = original_get

        assert counts[26, 0].tolist() == [0, 0, 0]
        assert counts[26, 3].tolist() == [1, 1, 1]

    finally:
        if dataset is not None:
            dataset.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_native_energy_support_uses_sqlite_columns_without_graph_deserialization():
    tmp = os.path.abspath(os.path.join(".tmp_tests", "energy_support_sqlite_native_fast"))
    if os.path.exists(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    db_path = os.path.join(tmp, "test.db")
    root = os.path.join(tmp, "dataset_root")

    dataset = None
    try:
        _make_native_grid_test_db(db_path)
        dataset = XANESOnDiskDataset(
            root=root,
            db_path=db_path,
            r_max=5.0,
            emin=-20.0,
            emax=50.0,
            num_energy_points=100,
            energy_grid_mode="native",
            spectrum_normalization="per_spectrum",
            core_level_to_id={"K": 0, "L3": 3},
            preprocess=True,
            normalize_e0=False,
            pred_E0_target="E0",
        )

        original_get = dataset.get

        def _fail_get(idx):
            raise AssertionError("native energy support should not deserialize graph rows")

        dataset.get = _fail_get
        try:
            counts = compute_energy_support_count_by_z_core(
                torch.utils.data.Subset(dataset, [0, 1, 3]),
                torch.tensor([0.0, 10.0, 40.0, 50.0]),
                energy_grid_mode="native",
                max_z=30,
                num_core_levels=4,
            )
        finally:
            dataset.get = original_get

        assert counts[26, 0].tolist() == [3, 3, 2, 0]

    finally:
        if dataset is not None:
            dataset.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_copy_energy_support_uses_cache_file():
    tmp = os.path.abspath(os.path.join(".tmp_tests", "energy_support_cache_file"))
    if os.path.exists(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    db_path = os.path.join(tmp, "test.db")
    root = os.path.join(tmp, "dataset_root")

    dataset = None
    try:
        _make_test_db(db_path)
        dataset = XANESOnDiskDataset(
            root=root,
            db_path=db_path,
            r_max=5.0,
            emin=-30.0,
            emax=100.0,
            num_energy_points=150,
            spectrum_normalization="per_element",
            core_level_to_id={"K": 0, "L3": 3},
            preprocess=True,
            normalize_e0=False,
            pred_E0_target="E0",
        )

        model = SimpleNamespace(
            max_z=30,
            num_core_levels=4,
            energy_support_count_by_z_core=torch.zeros((31, 4, 3), dtype=torch.long),
        )
        energy_grid = torch.tensor([-5.0, 0.0, 5.0])
        train_dataset = torch.utils.data.Subset(dataset, list(range(len(dataset))))

        copy_energy_support_to_model(
            model,
            dataset,
            train_dataset,
            energy_grid,
            energy_grid_mode="fixed",
        )
        assert model.energy_support_count_by_z_core[26, 0].tolist() == [1, 1, 1]
        assert model.energy_support_count_by_z_core[26, 3].tolist() == [1, 1, 1]

        cache_files = os.listdir(os.path.dirname(dataset.processed_cache_path))
        cache_files = [
            name for name in cache_files
            if name.startswith(os.path.basename(dataset.processed_cache_path) + ".energy_support_")
        ]
        assert len(cache_files) == 1

        model.energy_support_count_by_z_core.zero_()
        copy_energy_support_to_model(
            model,
            dataset,
            train_dataset,
            energy_grid,
            energy_grid_mode="fixed",
        )
        assert model.energy_support_count_by_z_core[26, 0].tolist() == [1, 1, 1]
        assert model.energy_support_count_by_z_core[26, 3].tolist() == [1, 1, 1]

    finally:
        if dataset is not None:
            dataset.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_prediction_support_masks_unsupported_bins():
    model = SimpleNamespace(
        emin=0.0,
        emax=4.0,
        num_energy_points=5,
        num_core_levels=4,
        energy_support_count_by_z_core=torch.zeros((31, 4, 5), dtype=torch.long),
    )
    model.energy_support_count_by_z_core[26, 2] = torch.tensor([1, 2, 0, 3, 0])
    data = SimpleNamespace(absorber_z=torch.tensor([26]), core_level=torch.tensor([2]))

    support_count = prediction_support_count(model, data, np.linspace(0.0, 4.0, 5))
    masked = mask_unsupported_intensities(
        np.array([10.0, 20.0, 30.0, 40.0, 50.0]),
        support_count,
    )

    assert support_count.tolist() == [1, 2, 0, 3, 0]
    assert np.allclose(masked[[0, 1, 3]], np.array([10.0, 20.0, 40.0]))
    assert np.isnan(masked[2])
    assert np.isnan(masked[4])


def test_prediction_support_count_resamples_explicit_grid_by_nearest_bin():
    model = SimpleNamespace(
        emin=0.0,
        emax=4.0,
        num_energy_points=5,
        num_core_levels=4,
        energy_support_count_by_z_core=torch.zeros((31, 4, 5), dtype=torch.long),
    )
    model.energy_support_count_by_z_core[26, 2] = torch.tensor([1, 0, 2, 0, 3])
    data = SimpleNamespace(absorber_z=torch.tensor([26]), core_level=torch.tensor([2]))

    support_count = prediction_support_count(
        model,
        data,
        np.array([0.2, 2.6, 4.0]),
    )

    assert support_count.tolist() == [1, 0, 3]


def test_checkpoint_missing_energy_support_count_is_rejected():
    model = XANES_E3GNN(
        max_z=30,
        num_core_levels=4,
        num_energy_points=5,
        pred_E0_target="energy_origin",
    )
    state = dict(model.state_dict())
    del state["energy_support_count_by_z_core"]

    try:
        load_training_model_weights(model, state)
    except RuntimeError as exc:
        assert "energy_support_count_by_z_core" in str(exc), str(exc)
    else:
        raise AssertionError("Expected missing energy support buffer to be rejected")


if __name__ == "__main__":
    test_fixed_energy_support_uses_sqlite_columns_without_graph_deserialization()
    test_native_energy_support_uses_sqlite_columns_without_graph_deserialization()
    test_copy_energy_support_uses_cache_file()
    test_prediction_support_masks_unsupported_bins()
    test_prediction_support_count_resamples_explicit_grid_by_nearest_bin()
    test_checkpoint_missing_energy_support_count_is_rejected()
