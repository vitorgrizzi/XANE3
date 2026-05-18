import torch

from src.train import (
    ModelEMA,
    normalize_ema_config,
    resolve_ema_start_step,
    selected_checkpoint_state_dict,
)


class FakeAccelerator:
    def unwrap_model(self, model):
        return model

    def get_state_dict(self, model):
        return model.state_dict()


def test_model_ema_starts_at_configured_step_and_smooths_parameters():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)

    ema = ModelEMA(decay=0.5, start_step=2)
    assert not ema.update(model, global_step=1)
    assert not ema.is_ready()

    with torch.no_grad():
        model.weight.fill_(3.0)
    assert ema.update(model, global_step=2)
    assert torch.allclose(ema.shadow["weight"], torch.tensor([[3.0]]))

    with torch.no_grad():
        model.weight.fill_(5.0)
    assert ema.update(model, global_step=3)
    assert torch.allclose(ema.shadow["weight"], torch.tensor([[4.0]]))


def test_model_ema_apply_and_restore_round_trip():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2.0)

    ema = ModelEMA(decay=0.9, start_step=0)
    ema.update(model, global_step=1)

    with torch.no_grad():
        model.weight.fill_(8.0)

    backup = ema.apply_to(model)
    assert torch.allclose(model.weight, torch.tensor([[2.0]]))

    ema.restore(model, backup)
    assert torch.allclose(model.weight, torch.tensor([[8.0]]))


def test_model_ema_loads_uninitialized_current_schema_state():
    model = torch.nn.Linear(1, 1, bias=False)
    ema = ModelEMA(decay=0.9, start_step=10)

    ema.load_state_dict(
        {
            "shadow": {},
            "decay": 0.9,
            "start_step": 10,
            "num_updates": 0,
        },
        model,
    )

    assert not ema.is_ready()
    assert ema.num_updates == 0


def test_selected_checkpoint_state_dict_can_emit_ema_without_leaking_weights():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2.0)

    ema = ModelEMA(decay=0.9, start_step=0)
    ema.update(model, global_step=1)

    with torch.no_grad():
        model.weight.fill_(8.0)

    state_dict = selected_checkpoint_state_dict(
        model,
        FakeAccelerator(),
        ema,
        checkpoint_model="ema",
    )

    assert torch.allclose(state_dict["weight"], torch.tensor([[2.0]]))
    assert torch.allclose(model.weight, torch.tensor([[8.0]]))


def test_ema_default_start_follows_step_annealing():
    ema_config = normalize_ema_config(
        {"enabled": True, "decay": 0.999, "start_step": None}
    )
    training_config = {
        "use_loss_annealing": True,
        "warmup_steps": 5,
        "fade_steps": 7,
    }

    start_step = resolve_ema_start_step(
        ema_config,
        training_config,
        steps_per_epoch=3,
        step_based=True,
    )

    assert start_step == 12


def test_ema_decay_must_be_strictly_between_zero_and_one():
    try:
        normalize_ema_config({"enabled": True, "decay": 1.0})
    except ValueError as exc:
        assert "training.ema.decay" in str(exc)
    else:
        raise AssertionError("Expected invalid EMA decay to be rejected")


if __name__ == "__main__":
    test_model_ema_starts_at_configured_step_and_smooths_parameters()
    test_model_ema_apply_and_restore_round_trip()
    test_model_ema_loads_uninitialized_current_schema_state()
    test_selected_checkpoint_state_dict_can_emit_ema_without_leaking_weights()
    test_ema_default_start_follows_step_annealing()
    test_ema_decay_must_be_strictly_between_zero_and_one()
