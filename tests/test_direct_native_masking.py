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


def test_native_without_energy_raises_for_masked_targets():
    data = SimpleNamespace(y=torch.tensor([[1.0, 2.0, 3.0]]))

    _assert_raises_contains(
        lambda: spectrum_targets_for_loss(
            DirectModel(),
            data,
            torch.tensor([0.0, 1.0, 2.0]),
            energy_grid_mode="native",
        ),
        "Native-grid training requires data.energy",
    )


def test_gaussian_native_uses_global_grid_and_masked_target():
    data = SimpleNamespace(
        energy=torch.tensor([[0.0, 1.0, 2.0]]),
        y=torch.tensor([[0.0, 10.0, 20.0]]),
    )
    global_grid = torch.tensor([-1.0, 0.5, 2.0, 3.0])

    batch_grid = resolve_batch_energy_grid(
        data,
        global_grid,
        GaussianModel(),
        energy_grid_mode="native",
    )
    target_y, target_mask = spectrum_targets_for_loss(
        GaussianModel(),
        data,
        batch_grid,
        energy_grid_mode="native",
    )

    assert batch_grid is global_grid
    assert torch.allclose(target_y, torch.tensor([[0.0, 5.0, 20.0, 20.0]]))
    assert torch.equal(target_mask, torch.tensor([[False, True, True, False]]))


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
    test_native_without_energy_raises_for_masked_targets()
    test_gaussian_native_uses_global_grid_and_masked_target()
    test_gaussian_native_without_energy_raises()
