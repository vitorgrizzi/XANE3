import torch

from src.data import align_spectrum_to_grid
from src.loss import SpectrumLoss


def test_align_spectrum_to_grid_marks_outside_support():
    source_energy = torch.tensor([[0.0, 1.0, 2.0]])
    source_y = torch.tensor([[0.0, 10.0, 20.0]])
    target_energy = torch.tensor([-1.0, 0.5, 2.0, 3.0])

    aligned, mask = align_spectrum_to_grid(source_energy, source_y, target_energy)

    assert torch.allclose(aligned, torch.tensor([[0.0, 5.0, 20.0, 20.0]]))
    assert torch.equal(mask, torch.tensor([[False, True, True, False]]))


def test_spectrum_loss_ignores_masked_intensity_bins():
    criterion = SpectrumLoss(lambda_grad=0.0, lambda_lap=0.0, lambda_e0=0.0)
    pred = torch.tensor([[100.0, 2.0, 3.0]])
    true = torch.tensor([[0.0, 2.0, 1.0]])
    mask = torch.tensor([[False, True, True]])

    loss, mse, grad_loss, lap_loss, e0_loss = criterion(pred, true, target_mask=mask)

    assert torch.allclose(loss, torch.tensor(2.0))
    assert torch.allclose(mse, torch.tensor(2.0))
    assert torch.allclose(grad_loss, torch.tensor(0.0))
    assert torch.allclose(lap_loss, torch.tensor(0.0))
    assert torch.allclose(e0_loss, torch.tensor(0.0))


def test_spectrum_loss_weights_masked_rows_equally():
    criterion = SpectrumLoss(lambda_grad=0.0, lambda_lap=0.0, lambda_e0=0.0)
    pred = torch.tensor([[0.0, 10.0, 20.0, 30.0], [0.0, 1.0, 2.0, 3.0]])
    true = torch.zeros_like(pred)
    mask = torch.tensor([[True, True, True, True], [False, True, False, False]])

    loss, mse, grad_loss, lap_loss, e0_loss = criterion(pred, true, target_mask=mask)

    assert torch.allclose(loss, torch.tensor(175.5))
    assert torch.allclose(mse, torch.tensor(175.5))
    assert torch.allclose(grad_loss, torch.tensor(0.0))
    assert torch.allclose(lap_loss, torch.tensor(0.0))
    assert torch.allclose(e0_loss, torch.tensor(0.0))


def test_spectrum_loss_derivatives_ignore_invalid_spans():
    criterion = SpectrumLoss(lambda_grad=1.0, lambda_lap=1.0, lambda_e0=0.0)
    pred = torch.tensor([[2.0, 100.0, 200.0]])
    true = torch.tensor([[1.0, 0.0, 0.0]])
    mask = torch.tensor([[True, False, False]])
    energy_grid = torch.tensor([0.0, 1.0, 2.0])

    loss, mse, grad_loss, lap_loss, e0_loss = criterion(
        pred,
        true,
        energy_grid=energy_grid,
        target_mask=mask,
    )

    assert torch.allclose(loss, torch.tensor(1.0))
    assert torch.allclose(mse, torch.tensor(1.0))
    assert torch.allclose(grad_loss, torch.tensor(0.0))
    assert torch.allclose(lap_loss, torch.tensor(0.0))
    assert torch.allclose(e0_loss, torch.tensor(0.0))


def test_derivative_metrics_do_not_depend_on_loss_weights():
    criterion = SpectrumLoss(lambda_grad=0.0, lambda_lap=0.0, lambda_e0=0.0)
    pred = torch.tensor([[0.0, 1.0, 4.0]])
    true = torch.zeros_like(pred)
    energy_grid = torch.tensor([0.0, 1.0, 2.0])

    loss, mse, grad_loss, lap_loss, e0_loss = criterion(
        pred,
        true,
        energy_grid=energy_grid,
    )
    grad_mse, lap_mse = criterion.derivative_metrics(pred, true, energy_grid)

    assert torch.allclose(loss, mse)
    assert torch.allclose(grad_loss, torch.tensor(0.0))
    assert torch.allclose(lap_loss, torch.tensor(0.0))
    assert torch.allclose(e0_loss, torch.tensor(0.0))
    assert torch.allclose(grad_mse, torch.tensor(5.0))
    assert torch.allclose(lap_mse, torch.tensor(4.0))


if __name__ == "__main__":
    test_align_spectrum_to_grid_marks_outside_support()
    test_spectrum_loss_ignores_masked_intensity_bins()
    test_spectrum_loss_weights_masked_rows_equally()
    test_spectrum_loss_derivatives_ignore_invalid_spans()
    test_derivative_metrics_do_not_depend_on_loss_weights()
