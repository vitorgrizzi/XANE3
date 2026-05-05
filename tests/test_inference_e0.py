import numpy as np

from src.inference import resolve_energy_axis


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


if __name__ == "__main__":
    test_resolve_energy_axis_predicted_e0()
    test_resolve_energy_axis_stored_e0()
    test_resolve_energy_axis_stored_requires_row_e0()
    test_resolve_energy_axis_rejects_unknown_e0_source()
