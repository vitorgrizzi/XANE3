from types import SimpleNamespace

import torch

from src.train import resolve_batch_energy_grid, spectrum_targets_for_loss


class DirectModel:
    spectrum_readout = "direct"


class GaussianModel:
    spectrum_readout = "gaussian"


def _assert_raises_contains(fn, expected_text):
    try:
        fn()
    except ValueError as exc:
        assert expected_text in str(exc), str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_direct_fixed_without_energy_stays_unmasked():
    data = SimpleNamespace(y=torch.tensor([[1.0, 2.0, 3.0]]))

    target_y, target_mask = spectrum_targets_for_loss(
        DirectModel(),
        data,
        torch.tensor([0.0, 1.0, 2.0]),
        energy_grid_mode="fixed",
    )

    assert target_y is data.y
    assert target_mask is None


def test_direct_native_without_energy_raises():
    data = SimpleNamespace(y=torch.tensor([[1.0, 2.0, 3.0]]))

    _assert_raises_contains(
        lambda: spectrum_targets_for_loss(
            DirectModel(),
            data,
            torch.tensor([0.0, 1.0, 2.0]),
            energy_grid_mode="native",
        ),
        "Direct native-grid training requires data.energy",
    )


def test_gaussian_native_without_energy_raises():
    data = SimpleNamespace()

    _assert_raises_contains(
        lambda: resolve_batch_energy_grid(
            data,
            torch.tensor([0.0, 1.0, 2.0]),
            GaussianModel(),
            energy_grid_mode="native",
        ),
        "Native-grid training requires batches to carry data.energy",
    )


if __name__ == "__main__":
    test_direct_fixed_without_energy_stays_unmasked()
    test_direct_native_without_energy_raises()
    test_gaussian_native_without_energy_raises()
