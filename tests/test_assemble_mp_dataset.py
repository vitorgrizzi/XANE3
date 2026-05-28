import numpy as np
from pymatgen.core import Lattice, Structure

from src.data.assemble_mp_dataset import (
    extract_spectrum,
    get_absorbing_indices,
    get_material_id,
    iter_dataset_items,
    normalize_requested_edge_filter,
    require_requested_edge,
)


def _structure_dict():
    structure = Structure(
        Lattice.cubic(4.0),
        ["Fe", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    return structure.as_dict()


def test_extract_k_edge_figshare_table():
    relative_energy = np.linspace(-5.0, 45.0, 100)
    e0 = 7112.0
    absolute_energy = relative_energy + e0
    energy_origin_abs = float(absolute_energy[0])
    table = np.zeros((100, 6))
    table[:, 0] = absolute_energy
    table[:, 1] = relative_energy
    table[:, 3] = 0.2 + np.exp(-((relative_energy - 12.0) ** 2) / 50.0)

    spectrum, parsed_e0, parsed_energy_origin_abs = extract_spectrum({"edge": "K", "spectrum": table.tolist()})

    assert spectrum.shape == (100, 2)
    assert np.allclose(spectrum[:, 0], absolute_energy - energy_origin_abs)
    assert np.allclose(spectrum[:, 1], table[:, 3])
    assert parsed_e0 == e0
    assert parsed_energy_origin_abs == energy_origin_abs


def test_requested_edge_is_required():
    try:
        require_requested_edge(None)
    except ValueError as exc:
        assert "pass --edge" in str(exc)
    else:
        raise AssertionError("expected missing edge to fail")

    assert require_requested_edge("K") == "K"
    assert require_requested_edge("L2") == "L2"

    try:
        require_requested_edge("L2,3")
    except ValueError as exc:
        assert "edge must be one of" in str(exc)
    else:
        raise AssertionError("expected paired L2,3 request to fail")


def test_extract_l_edge_figshare_record_and_package_item():
    energy = np.linspace(10735.0, 10790.0, 100)
    intensity = 0.1 + np.exp(-((energy - 8.0) ** 2) / 25.0)
    doc = {
        "name": "mp-10000-0-XANES-L2",
        "edge": "L2",
        "mp-id": "mp-10000",
        "structure": _structure_dict(),
        "absorbing atom": 0,
        "input parameters": {"COREHOLE": "NONE"},
        "spectrum": [energy.tolist(), intensity.tolist()],
    }

    assert get_material_id(doc) == "mp-10000"
    assert get_absorbing_indices(doc) == [0]

    spectrum, parsed_e0, energy_origin_abs = extract_spectrum(doc)
    assert spectrum.shape == (100, 2)
    assert np.allclose(spectrum[:, 0], energy - energy[0])
    assert np.allclose(spectrum[:, 1], intensity)
    assert parsed_e0 is None
    assert energy_origin_abs == energy[0]

    items = list(
        iter_dataset_items(
            [doc],
            fallback_structures={},
            edge="L2",
            spectrum_type="XANES",
        )
    )

    assert len(items) == 1
    assert items[0]["core_level"] == "L2"
    assert items[0]["edge"] == "L2"
    assert items[0]["source"] == "MP_mp-10000-0-XANES-L2"
    assert items[0]["Z_abs"] == 26
    assert items[0]["absorbing_atom"] == 0
    assert items[0]["E0"] is None
    assert items[0]["energy_origin_abs"] == energy[0]


def test_mixed_l_edge_figshare_records_can_use_each_record_edge():
    assert normalize_requested_edge_filter("all", allow_all=True) is None

    l2_energy = np.linspace(10735.0, 10790.0, 100)
    l3_energy = np.linspace(16297.0, 16352.0, 100)
    docs = [
        {
            "name": "mp-10000-0-XANES-L2",
            "edge": "L2",
            "mp-id": "mp-10000",
            "structure": _structure_dict(),
            "absorbing atom": 0,
            "spectrum": [l2_energy.tolist(), (0.1 + l2_energy * 0.0).tolist()],
        },
        {
            "name": "mp-10001-0-XANES-L3",
            "edge": "L3",
            "mp-id": "mp-10001",
            "structure": _structure_dict(),
            "absorbing atom": 0,
            "spectrum": [l3_energy.tolist(), (0.2 + l3_energy * 0.0).tolist()],
        },
    ]

    items = list(
        iter_dataset_items(
            docs,
            fallback_structures={},
            edge=None,
            spectrum_type="XANES",
        )
    )

    assert [item["core_level"] for item in items] == ["L2", "L3"]
    assert [item["edge"] for item in items] == ["L2", "L3"]
    assert [item["E0"] for item in items] == [None, None]
    assert [item["energy_origin_abs"] for item in items] == [l2_energy[0], l3_energy[0]]
    assert np.allclose(items[0]["spectrum"][:, 0], l2_energy - l2_energy[0])
    assert np.allclose(items[1]["spectrum"][:, 0], l3_energy - l3_energy[0])


def test_extract_l_edge_absolute_relative_table_uses_relative_grid_and_e0():
    relative_energy = np.linspace(-8.0, 32.0, 100)
    e0 = 708.5
    absolute_energy = relative_energy + e0
    expected_energy_origin_abs = float(absolute_energy[0])
    table = np.column_stack(
        [
            absolute_energy,
            relative_energy,
            0.1 + np.exp(-((relative_energy - 6.0) ** 2) / 20.0),
        ]
    )
    doc = {
        "name": "mp-10000-0-XANES-L3",
        "edge": "L3",
        "mp-id": "mp-10000",
        "spectrum": table.tolist(),
    }

    spectrum, parsed_e0, parsed_energy_origin_abs = extract_spectrum(doc)

    assert spectrum.shape == (100, 2)
    assert np.allclose(spectrum[:, 0], absolute_energy - expected_energy_origin_abs)
    assert np.allclose(spectrum[:, 1], table[:, 2])
    assert parsed_e0 == e0
    assert parsed_energy_origin_abs == expected_energy_origin_abs


def test_paired_l23_payload_selects_requested_edge_by_absolute_energy():
    relative_energy = np.linspace(-8.0, 32.0, 100)
    l3_e0 = 708.5
    l2_e0 = 721.0
    l3 = np.column_stack(
        [
            relative_energy + l3_e0,
            relative_energy,
            0.2 + np.exp(-((relative_energy - 6.0) ** 2) / 20.0),
        ]
    )
    l2 = np.column_stack(
        [
            relative_energy + l2_e0,
            relative_energy,
            0.3 + np.exp(-((relative_energy - 12.0) ** 2) / 20.0),
        ]
    )
    doc = {
        "name": "mp-10000-0-XANES-L23",
        "edge": "L2,3",
        "mp-id": "mp-10000",
        "structure": _structure_dict(),
        "absorbing atom": 0,
        "spectrum": [l2.tolist(), l3.tolist()],
    }

    l2_items = list(
        iter_dataset_items(
            [doc],
            fallback_structures={},
            edge="L2",
            spectrum_type="XANES",
        )
    )
    l3_items = list(
        iter_dataset_items(
            [doc],
            fallback_structures={},
            edge="L3",
            spectrum_type="XANES",
        )
    )

    assert len(l2_items) == 1
    assert len(l3_items) == 1
    assert l2_items[0]["core_level"] == "L2"
    assert l3_items[0]["core_level"] == "L3"
    assert l2_items[0]["edge"] == "L2"
    assert l3_items[0]["edge"] == "L3"
    assert l2_items[0]["E0"] == l2_e0
    assert l3_items[0]["E0"] == l3_e0
    assert l2_items[0]["energy_origin_abs"] == l2[0, 0]
    assert l3_items[0]["energy_origin_abs"] == l3[0, 0]
    assert np.allclose(l2_items[0]["spectrum"][:, 0], l2[:, 0] - l2[0, 0])
    assert np.allclose(l3_items[0]["spectrum"][:, 0], l3[:, 0] - l3[0, 0])
    assert np.allclose(l2_items[0]["spectrum"][:, 1], l2[:, 2])
    assert np.allclose(l3_items[0]["spectrum"][:, 1], l3[:, 2])
