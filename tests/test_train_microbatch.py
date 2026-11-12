from contextlib import contextmanager
from copy import deepcopy

import pytest
import torch
from accelerate import Accelerator
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool

from src.loss import SpectrumLoss
from src.train import ModelEMA, train_epoch


class TinySpectrumModel(torch.nn.Module):
    pred_E0_target = "energy_origin"

    def __init__(self):
        super().__init__()
        self.readout = torch.nn.Linear(1, 4, dtype=torch.float64)
        self.batch_sizes = []

    def forward(self, batch, energy_grid, return_spectra):
        self.batch_sizes.append(batch.num_graphs)
        src, dst = batch.edge_index
        messages = torch.zeros_like(batch.x).index_add(0, dst, batch.x[src])
        return self.readout(global_add_pool(messages, batch.batch)), None


@pytest.mark.parametrize("microbatch_size, batch_sizes, unsynced", [
    (1, [1, 1, 1, 1, 1], [True, True, False, True, False]),
    (2, [2, 1, 2], [True, False, False]),
])
def test_microbatches_match_logical_batch_updates(microbatch_size, batch_sizes, unsynced, monkeypatch):
    accelerator = Accelerator(cpu=True)
    original_backward = accelerator.backward
    sync_disabled = False
    backward_calls = []

    @contextmanager
    def no_sync(model):
        nonlocal sync_disabled
        sync_disabled = True
        try:
            yield
        finally:
            sync_disabled = False

    def backward(loss):
        backward_calls.append(sync_disabled)
        original_backward(loss)

    monkeypatch.setattr(accelerator, "no_sync", no_sync)
    monkeypatch.setattr(accelerator, "backward", backward)
    energy_grid = torch.linspace(0, 3, 4, dtype=torch.float64)
    graphs = [
        Data(
            x=torch.arange(1, size + 1, dtype=torch.float64).view(-1, 1) / 10,
            edge_index=torch.stack((torch.arange(size - 1), torch.arange(1, size))),
            y=(energy_grid * (index + 1) / 10).unsqueeze(0),
            energy_origin_abs=torch.tensor([7107.0]),
        )
        for index, size in enumerate([2, 4, 3, 5, 2])
    ]
    initial_model = TinySpectrumModel()

    def run(size):
        model = deepcopy(initial_model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        model, optimizer, loader = accelerator.prepare(
            model, optimizer, DataLoader(graphs, batch_size=3), device_placement=[None, None, False],
        )
        ema = ModelEMA(decay=0.99, start_step=0)
        metrics = train_epoch(
            model, loader, optimizer, SpectrumLoss(),
            accelerator.device, energy_grid, accelerator,
            {"microbatch_size": size, "lambda_grad": 2.0, "lambda_lap": 1.0, "grad_clip": 5.0},
            epoch=0, global_step=0, steps_per_epoch=2,
            data_config={"energy_grid_mode": "fixed"}, ema=ema,
        )
        return model, optimizer.state_dict(), ema, metrics

    expected, expected_optimizer, expected_ema, expected_metrics = run(None)
    assert backward_calls == [False, False]
    backward_calls.clear()
    actual, actual_optimizer, actual_ema, actual_metrics = run(microbatch_size)

    assert actual.batch_sizes == batch_sizes
    assert backward_calls == unsynced
    assert actual_metrics[-2:] == (2, 2)
    assert actual_metrics[:6] == pytest.approx(expected_metrics[:6])
    assert actual_ema.num_updates == expected_ema.num_updates == 2
    torch.testing.assert_close(actual.state_dict(), expected.state_dict())
    torch.testing.assert_close(actual_optimizer, expected_optimizer)
    torch.testing.assert_close(actual_ema.shadow, expected_ema.shadow)
