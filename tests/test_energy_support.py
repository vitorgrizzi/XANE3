from types import SimpleNamespace

import numpy as np
import torch

from src.inference import mask_unsupported_intensities, prediction_support_count
from src.model import XANES_E3GNN
from src.train import compute_energy_support_count_by_z_core
from src.train import copy_energy_support_to_model
from src.train import load_model_weights as load_training_model_weights


def test_native_energy_support_counts_training_split_bins():
    dataset = [
        SimpleNamespace(
            absorber_z=torch.tensor([26]),
            core_level=torch.tensor([2]),
            energy=torch.tensor([[0.0, 1.0, 2.0]]),
        ),
        SimpleNamespace(
            absorber_z=torch.tensor([26]),
            core_level=torch.tensor([2]),
            energy=torch.tensor([[1.0, 2.0, 3.0]]),
        ),
    ]

    counts = compute_energy_support_count_by_z_core(
        dataset,
        torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0]),
        energy_grid_mode="native",
        max_z=30,
        num_core_levels=4,
    )

    assert counts[26, 2].tolist() == [1, 2, 2, 1, 0]


def test_fixed_energy_support_counts_all_bins():
    dataset = [
        SimpleNamespace(absorber_z=torch.tensor([26]), core_level=torch.tensor([0])),
        SimpleNamespace(absorber_z=torch.tensor([26]), core_level=torch.tensor([0])),
    ]

    counts = compute_energy_support_count_by_z_core(
        dataset,
        torch.tensor([-5.0, 0.0, 5.0]),
        energy_grid_mode="fixed",
        max_z=30,
        num_core_levels=4,
    )

    assert counts[26, 0].tolist() == [2, 2, 2]


def test_copy_energy_support_uses_cache_file(tmp_path):
    class ListDataset(list):
        pass

    dataset = ListDataset([
        SimpleNamespace(absorber_z=torch.tensor([26]), core_level=torch.tensor([0])),
        SimpleNamespace(absorber_z=torch.tensor([26]), core_level=torch.tensor([0])),
    ])
    processed_cache = tmp_path / "processed" / "toy.db"
    processed_cache.parent.mkdir(parents=True)
    processed_cache.write_bytes(b"toy")
    dataset.processed_cache_path = str(processed_cache)

    model = SimpleNamespace(
        max_z=30,
        num_core_levels=4,
        energy_support_count_by_z_core=torch.zeros((31, 4, 3), dtype=torch.long),
    )
    energy_grid = torch.tensor([-5.0, 0.0, 5.0])

    copy_energy_support_to_model(
        model,
        dataset,
        dataset,
        energy_grid,
        energy_grid_mode="fixed",
    )
    assert model.energy_support_count_by_z_core[26, 0].tolist() == [2, 2, 2]
    cache_files = list(processed_cache.parent.glob("toy.db.energy_support_*.pt"))
    assert len(cache_files) == 1

    model.energy_support_count_by_z_core.zero_()
    copy_energy_support_to_model(
        model,
        dataset,
        dataset,
        energy_grid,
        energy_grid_mode="fixed",
    )
    assert model.energy_support_count_by_z_core[26, 0].tolist() == [2, 2, 2]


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
    test_native_energy_support_counts_training_split_bins()
    test_fixed_energy_support_counts_all_bins()
    test_prediction_support_masks_unsupported_bins()
    test_prediction_support_count_resamples_explicit_grid_by_nearest_bin()
    test_checkpoint_missing_energy_support_count_is_rejected()
