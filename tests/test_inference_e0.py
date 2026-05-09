import numpy as np

from src.inference import (
    build_explicit_energy_grid,
    prediction_grid_for_sample,
    resolve_energy_axis,
)


def _assert_raises_contains(fn, expected_text):
    try:
        fn()
    except ValueError as exc:
        assert expected_text in str(exc), str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_resolve_energy_axis_predicted_e0():
    grid = np.array([-1.0, 0.0, 1.0])

    energies, e0 = resolve_energy_axis(
        grid,
        {"energy_axis": "absolute", "e0_source": "predicted"},
        predicted_e0=10.0,
    )

    assert e0 == 10.0
    assert np.allclose(energies, np.array([9.0, 10.0, 11.0]))


def test_resolve_energy_axis_stored_e0():
    grid = np.array([-1.0, 0.0, 1.0])

    energies, e0 = resolve_energy_axis(
        grid,
        {"energy_axis": "absolute", "e0_source": "stored"},
        row_e0=20.0,
        predicted_e0=10.0,
    )

    assert e0 == 20.0
    assert np.allclose(energies, np.array([19.0, 20.0, 21.0]))


def test_resolve_energy_axis_stored_requires_row_e0():
    _assert_raises_contains(
        lambda: resolve_energy_axis(
            np.array([-1.0, 0.0, 1.0]),
            {"energy_axis": "absolute", "e0_source": "stored"},
            row_e0=None,
            predicted_e0=10.0,
        ),
        "model.pred_E0=true",
    )


def test_resolve_energy_axis_rejects_unknown_e0_source():
    _assert_raises_contains(
        lambda: resolve_energy_axis(
            np.array([-1.0, 0.0, 1.0]),
            {"energy_axis": "absolute", "e0_source": "bad_source"},
            row_e0=20.0,
        ),
        "Expected one of 'predicted' or 'stored'",
    )


def test_native_prediction_grid_uses_stored_target_grid():
    target = np.array([[2.0, 0.2], [0.0, 0.0], [1.0, 0.1]])

    grid = prediction_grid_for_sample(
        {"energy_grid_mode": "native"},
        target=target,
        explicit_energy_grid=np.array([-5.0, 5.0]),
    )

    assert np.allclose(grid, np.array([0.0, 1.0, 2.0]))


def test_native_direct_prediction_grid_uses_checkpoint_grid():
    target = np.array([[2.0, 0.2], [0.0, 0.0], [1.0, 0.1]])
    checkpoint_grid = np.linspace(-30.0, 60.0, 100)

    grid = prediction_grid_for_sample(
        {"energy_grid_mode": "native"},
        target=target,
        spectrum_readout="direct",
        direct_default_grid=checkpoint_grid,
    )

    assert np.allclose(grid, checkpoint_grid)


def test_native_prediction_grid_requires_explicit_grid_without_target():
    _assert_raises_contains(
        lambda: prediction_grid_for_sample(
            {"energy_grid_mode": "native"},
            target=None,
            explicit_energy_grid=None,
            sample_label="standalone structure",
            allowed_bounds=(-30.0, 62.0),
        ),
        "[-30.000, 62.000] eV",
    )


def test_native_prediction_grid_accepts_explicit_grid_without_target():
    explicit = build_explicit_energy_grid(-5.0, 35.0, 5)

    grid = prediction_grid_for_sample(
        {"energy_grid_mode": "native"},
        explicit_energy_grid=explicit,
    )

    assert np.allclose(grid, np.linspace(-5.0, 35.0, 5))


def test_explicit_grid_can_use_energy_step():
    grid = build_explicit_energy_grid(-5.0, 35.0, energy_step=10.0)

    assert grid.shape == (5,)
    assert np.allclose(grid, np.array([-5.0, 5.0, 15.0, 25.0, 35.0]))


def test_explicit_grid_rejects_energy_step_without_bounds():
    _assert_raises_contains(
        lambda: build_explicit_energy_grid(None, None, energy_step=0.5),
        "--de requires --emin and --emax",
    )


def test_explicit_grid_rejects_num_points_and_energy_step_together():
    _assert_raises_contains(
        lambda: build_explicit_energy_grid(
            -5.0,
            35.0,
            num_energy_points=100,
            energy_step=0.5,
        ),
        "Use either --num_energy_points or --de",
    )


def test_explicit_grid_must_stay_within_checkpoint_bounds():
    _assert_raises_contains(
        lambda: build_explicit_energy_grid(
            -35.0,
            40.0,
            100,
            allowed_bounds=(-30.0, 62.0),
        ),
        "must fall within the checkpoint energy span",
    )


if __name__ == "__main__":
    test_resolve_energy_axis_predicted_e0()
    test_resolve_energy_axis_stored_e0()
    test_resolve_energy_axis_stored_requires_row_e0()
    test_resolve_energy_axis_rejects_unknown_e0_source()
    test_native_prediction_grid_uses_stored_target_grid()
    test_native_direct_prediction_grid_uses_checkpoint_grid()
    test_native_prediction_grid_requires_explicit_grid_without_target()
    test_native_prediction_grid_accepts_explicit_grid_without_target()
    test_explicit_grid_can_use_energy_step()
    test_explicit_grid_rejects_energy_step_without_bounds()
    test_explicit_grid_rejects_num_points_and_energy_step_together()
    test_explicit_grid_must_stay_within_checkpoint_bounds()
