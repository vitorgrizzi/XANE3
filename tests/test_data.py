"""
Self-contained test for the rewritten XANESDataset.

Creates a temporary ASE DB with synthetic periodic structures,
instantiates XANESDataset, and validates the resulting Data objects.
"""
import os
import shutil

import numpy as np
import torch
from ase import Atoms
from ase.db import connect
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from src.data.dataset import (
    E0Normalization,
    XANESDataset,
    XANESOnDiskDataset,
    absorber_z_tensor,
    core_level_tensor,
    normalize_per_spectrum_percentile,
    unscale_spectra,
)


def _make_test_db(db_path: str):
    """Create a tiny ASE DB with two structures."""
    with connect(db_path, append=False) as db:
        # --- Structure 1: simple cubic Fe with 1 absorber ---
        atoms1 = Atoms(
            "Fe4",
            scaled_positions=[
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ],
            cell=[4.0, 4.0, 4.0],
            pbc=True,
        )
        tags1 = np.array([1, 0, 0, 0])
        atoms1.set_tags(tags1)

        e1 = np.linspace(-30, 100, 200)
        y1 = np.exp(-((e1 - 10) ** 2) / 50)
        spectrum1 = np.column_stack([e1, y1])

        db.write(atoms1, data={"xanes": spectrum1}, absorber_z=26, edge="K")

        # --- Structure 2: Fe2O3-like with 3 absorbers ---
        atoms2 = Atoms(
            "Fe3O5",
            scaled_positions=[
                [0.0, 0.0, 0.0],
                [0.25, 0.25, 0.25],
                [0.5, 0.5, 0.5],
                [0.1, 0.2, 0.3],
                [0.4, 0.1, 0.6],
                [0.7, 0.8, 0.2],
                [0.3, 0.6, 0.9],
                [0.9, 0.4, 0.1],
            ],
            cell=[5.0, 5.2, 5.4],
            pbc=True,
        )
        tags2 = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        atoms2.set_tags(tags2)

        e2 = np.linspace(-30, 100, 300)
        y2 = np.exp(-((e2 - 20) ** 2) / 80)
        spectrum2 = np.column_stack([e2, y2])

        db.write(atoms2, data={"xanes": spectrum2}, absorber_z=26, edge="L3")


def _make_native_grid_test_db(db_path: str):
    """Create a tiny ASE DB whose spectra may differ in length and bounds."""
    with connect(db_path, append=False) as db:
        atoms = Atoms(
            "Fe4",
            scaled_positions=[
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ],
            cell=[4.0, 4.0, 4.0],
            pbc=True,
        )
        atoms.set_tags(np.array([1, 0, 0, 0]))

        e1 = np.linspace(-5.0, 35.0, 100)
        y1 = 0.2 + np.exp(-((e1 - 8.0) ** 2) / 40.0)
        db.write(atoms, data={"xanes": np.column_stack([e1, y1])}, absorber_z=26, edge="K")

        e2 = np.linspace(-15.0, 45.0, 100)
        y2 = 0.2 + np.exp(-((e2 - 18.0) ** 2) / 60.0)
        db.write(atoms, data={"xanes": np.column_stack([e2, y2])}, absorber_z=26, edge="K")

        e3 = np.linspace(-12.0, 38.0, 90)
        y3 = 0.2 + np.exp(-((e3 - 12.0) ** 2) / 50.0)
        db.write(atoms, data={"xanes": np.column_stack([e3, y3])}, absorber_z=26, edge="K")

        e4 = np.linspace(-8.0, 42.0, 110)
        y4 = 0.2 + np.exp(-((e4 - 22.0) ** 2) / 70.0)
        db.write(atoms, data={"xanes": np.column_stack([e4, y4])}, absorber_z=26, edge="K")

        e5 = np.linspace(5.0, 42.0, 100)
        y5 = 0.2 + np.exp(-((e5 - 22.0) ** 2) / 70.0)
        db.write(atoms, data={"xanes": np.column_stack([e5, y5])}, absorber_z=26, edge="K")


def _make_per_spectrum_guard_test_db(db_path: str):
    with connect(db_path, append=False) as db:
        atoms = Atoms(
            "Fe4",
            scaled_positions=[
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ],
            cell=[4.0, 4.0, 4.0],
            pbc=True,
        )
        atoms.set_tags(np.array([1, 0, 0, 0]))

        energy = np.linspace(-5.0, 35.0, 100)
        valid = 0.2 + np.exp(-((energy - 10.0) ** 2) / 50.0)
        spiky = np.ones_like(energy)
        spiky[-1] = 100.0

        db.write(atoms, data={"xanes": np.column_stack([energy, valid])}, absorber_z=26)
        db.write(atoms, data={"xanes": np.column_stack([energy, spiky])}, absorber_z=26)


def _make_bad_first_scale_test_db(db_path: str):
    """Create an invalid first element followed by a valid spectrum."""
    with connect(db_path, append=False) as db:
        helium = Atoms(
            "He2",
            scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            cell=[4.0, 4.0, 4.0],
            pbc=True,
        )
        helium.set_tags(np.array([1, 0]))
        e_bad = np.linspace(-5.0, 35.0, 100)
        y_bad = np.zeros_like(e_bad)
        db.write(helium, data={"xanes": np.column_stack([e_bad, y_bad])}, absorber_z=2)

        iron = Atoms(
            "Fe4",
            scaled_positions=[
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ],
            cell=[4.0, 4.0, 4.0],
            pbc=True,
        )
        iron.set_tags(np.array([1, 0, 0, 0]))
        e_good = np.linspace(-5.0, 35.0, 100)
        y_good = 0.2 + np.exp(-((e_good - 8.0) ** 2) / 40.0)
        db.write(iron, data={"xanes": np.column_stack([e_good, y_good])}, absorber_z=26)


def test_per_absorber_e0_normalization():
    mean_by_z = torch.zeros(27)
    std_by_z = torch.ones(27)
    count_by_z = torch.zeros(27, dtype=torch.long)
    mean_by_z[8] = 530.0
    std_by_z[8] = 2.0
    count_by_z[8] = 3
    mean_by_z[26] = 7112.0
    std_by_z[26] = 4.0
    count_by_z[26] = 5

    transform = E0Normalization(mean_by_z, std_by_z, count_by_z)
    oxygen = Data(
        z=torch.tensor([8, 8, 14]),
        pos=torch.zeros(3, 3),
        absorber_mask=torch.tensor([True, True, False]),
        absorber_z=torch.tensor([8]),
        E0=torch.tensor([532.0]),
    )
    iron = Data(
        z=torch.tensor([26, 8, 8]),
        pos=torch.zeros(3, 3),
        absorber_mask=torch.tensor([True, False, False]),
        absorber_z=torch.tensor([26]),
        E0=torch.tensor([7108.0]),
    )

    oxygen = transform(oxygen)
    iron = transform(iron)
    assert torch.allclose(oxygen.E0, torch.tensor([1.0]))
    assert torch.allclose(iron.E0, torch.tensor([-1.0]))

    batch = Batch.from_data_list([oxygen, iron])
    assert absorber_z_tensor(batch).tolist() == [8, 26]


def test_xanes_dataset():
    tmp = os.path.abspath(os.path.join(".tmp_tests", "xanes_dataset"))
    if os.path.exists(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    db_path = os.path.join(tmp, "test.db")
    root = os.path.join(tmp, "dataset_root")

    try:
        _make_test_db(db_path)

        r_max = 5.0
        num_e = 150

        dataset = XANESDataset(
            root=root,
            db_path=db_path,
            r_max=r_max,
            emin=-30.0,
            emax=100.0,
            num_energy_points=num_e,
            spectrum_normalization="per_element",
            core_level_to_id={"K": 0, "L3": 3},
        )

        # --- Count: one graph per DB row, with one or more absorber atoms per mask ---
        assert len(dataset) == 2, f"Expected 2, got {len(dataset)}"
        expected_absorbers = [1, 3]
        expected_absorber_z = [26, 26]
        expected_core_level = [0, 3]

        for i, data in enumerate(dataset):
            # Required fields
            assert hasattr(data, "z"), f"Graph {i}: missing z"
            assert hasattr(data, "pos"), f"Graph {i}: missing pos"
            assert hasattr(data, "cell"), f"Graph {i}: missing cell"
            assert hasattr(data, "edge_index"), f"Graph {i}: missing edge_index"
            assert hasattr(data, "edge_shift"), f"Graph {i}: missing edge_shift"
            assert hasattr(data, "absorber_mask"), f"Graph {i}: missing absorber_mask"
            assert hasattr(data, "absorber_z"), f"Graph {i}: missing absorber_z"
            assert hasattr(data, "core_level"), f"Graph {i}: missing core_level"
            assert hasattr(data, "y"), f"Graph {i}: missing y"
            assert hasattr(data, "spectrum_scale"), f"Graph {i}: missing spectrum_scale"

            # Shapes
            n = data.z.size(0)
            e = data.edge_index.size(1)
            assert data.pos.shape == (n, 3), f"Graph {i}: bad pos shape"
            assert data.cell.shape == (3, 3), f"Graph {i}: bad cell shape"
            assert data.edge_shift.shape == (e, 3), f"Graph {i}: bad edge_shift shape"
            assert data.absorber_mask.shape == (n,), f"Graph {i}: bad mask shape"
            assert data.absorber_z.shape == (1,), f"Graph {i}: bad absorber_z shape"
            assert data.absorber_z.item() == expected_absorber_z[i]
            assert absorber_z_tensor(data).item() == expected_absorber_z[i]
            assert data.core_level.shape == (1,), f"Graph {i}: bad core_level shape"
            assert data.core_level.item() == expected_core_level[i]
            assert core_level_tensor(data).item() == expected_core_level[i]
            assert data.y.shape == (1, num_e), f"Graph {i}: bad y shape {data.y.shape}"
            assert data.y.min().item() >= 0.0

            # Absorber mask preserves the row-level tags.
            assert data.absorber_mask.sum().item() == expected_absorbers[i], (
                f"Graph {i}: expected {expected_absorbers[i]} absorber(s), "
                f"got {data.absorber_mask.sum()}"
            )

            # Edge vectors within cutoff
            src, dst = data.edge_index
            vec = data.pos[dst] - data.pos[src] + data.edge_shift
            norms = vec.norm(dim=1)
            assert norms.max().item() <= r_max + 1e-4, (
                f"Graph {i}: max edge length {norms.max():.4f} > r_max={r_max}"
            )

        assert hasattr(dataset, "spectrum_scale_by_z")
        assert dataset.spectrum_scale_count_by_z[26].item() == 2
        sample = dataset[0]
        assert torch.allclose(
            unscale_spectra(sample, sample.y),
            sample.y * sample.spectrum_scale.view(1, 1),
        )

        print("All assertions passed.")
        print(f"   Graphs: {len(dataset)}")
        for i, d in enumerate(dataset):
            abs_z = d.z[d.absorber_mask].tolist()
            print(
                f"   [{i}] atoms={d.z.size(0)}, edges={d.edge_index.size(1)}, "
                f"absorber_Z={abs_z}, y_shape={tuple(d.y.shape)}, "
                f"cell_diag={d.cell.diag().tolist()}"
            )

    finally:
        if "dataset" in locals() and hasattr(dataset, "close"):
            dataset.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_per_element_scale_skips_invalid_first_element():
    tmp = os.path.abspath(os.path.join(".tmp_tests", "xanes_bad_first_scale"))
    if os.path.exists(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    db_path = os.path.join(tmp, "test.db")
    root = os.path.join(tmp, "dataset_root")

    try:
        _make_bad_first_scale_test_db(db_path)

        dataset = XANESDataset(
            root=root,
            db_path=db_path,
            r_max=5.0,
            emin=-5.0,
            emax=35.0,
            num_energy_points=100,
            spectrum_normalization="per_element",
        )

        assert len(dataset) == 1
        assert dataset[0].z[dataset[0].absorber_mask].unique().tolist() == [26]
        assert dataset[0].absorber_z.item() == 26
        assert dataset.spectrum_scale_count_by_z[26].item() == 1
        if dataset.spectrum_scale_count_by_z.numel() > 2:
            assert dataset.spectrum_scale_count_by_z[2].item() == 0

    finally:
        if "dataset" in locals() and hasattr(dataset, "close"):
            dataset.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_per_spectrum_percentile_guard_skips_spikes():
    normalized, scale = normalize_per_spectrum_percentile(
        np.array([1.0, 1.0, 1.0, 1.1]),
        percentile=99.0,
        max_after_normalization=2.0,
    )
    assert scale > 0.0
    assert normalized.max() <= 2.0

    tmp = os.path.abspath(os.path.join(".tmp_tests", "xanes_per_spectrum_guard"))
    if os.path.exists(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    db_path = os.path.join(tmp, "test.db")
    root = os.path.join(tmp, "dataset_root")

    try:
        _make_per_spectrum_guard_test_db(db_path)

        dataset = XANESDataset(
            root=root,
            db_path=db_path,
            r_max=5.0,
            emin=-5.0,
            emax=35.0,
            num_energy_points=100,
            spectrum_normalization="per_spectrum",
            spectrum_percentile=99.0,
            spectrum_max_after_normalization=2.0,
        )

        assert len(dataset) == 1
        sample = dataset[0]
        assert hasattr(sample, "spectrum_scale")
        assert sample.y.max().item() <= 2.0
        assert torch.allclose(
            unscale_spectra(sample, sample.y),
            sample.y * sample.spectrum_scale.view(1, 1),
        )

    finally:
        if "dataset" in locals() and hasattr(dataset, "close"):
            dataset.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_xanes_on_disk_dataset():
    tmp = os.path.abspath(os.path.join(".tmp_tests", "xanes_on_disk_dataset"))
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
        )

        assert len(dataset) == 2, f"Expected 2, got {len(dataset)}"
        assert dataset.processed_paths[0].endswith(".db")

        data = dataset[1]
        assert data.y.shape == (1, 150)
        assert data.y.min().item() >= 0.0
        assert hasattr(data, "spectrum_scale")
        assert data.absorber_mask.sum().item() == 3
        assert data.absorber_z.shape == (1,)
        assert data.absorber_z.item() == 26
        assert data.core_level.shape == (1,)
        assert data.core_level.item() == 3
        assert hasattr(dataset, "spectrum_scale_by_z")
        assert dataset.spectrum_scale_count_by_z[26].item() == 2
        assert hasattr(dataset, "e0_mean_by_z")
        assert hasattr(dataset, "e0_std_by_z")
        assert hasattr(dataset, "e0_count_by_z")
        assert dataset.e0_count_by_z[26].item() == 2

        dataset.close()
        dataset = XANESOnDiskDataset(
            root=root,
            db_path=None,
            r_max=5.0,
            emin=-30.0,
            emax=100.0,
            num_energy_points=150,
            spectrum_normalization="per_element",
            core_level_to_id={"K": 0, "L3": 3},
        )
        assert len(dataset) == 2
        assert dataset[0].y.shape == (1, 150)
        assert hasattr(dataset[0], "spectrum_scale")
        assert dataset[0].absorber_z.item() == 26
        assert dataset[0].core_level.item() == 0

    finally:
        if dataset is not None:
            dataset.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_xanes_on_disk_dataset_native_energy_grid():
    tmp = os.path.abspath(os.path.join(".tmp_tests", "xanes_on_disk_native_dataset"))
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
            spectrum_normalization="per_element",
            core_level_to_id={"K": 0, "L3": 3},
            normalize_e0=False,
            preprocess=True,
        )

        assert len(dataset) == 4, f"Expected 4, got {len(dataset)}"
        data0 = dataset[0]
        data1 = dataset[1]
        data2 = dataset[2]
        data3 = dataset[3]
        assert hasattr(data0, "energy")
        assert data0.energy.shape == (1, 100)
        assert data0.y.shape == (1, 100)
        assert torch.allclose(data0.energy[0], torch.linspace(-5.0, 35.0, 100))
        assert torch.allclose(data1.energy[0], torch.linspace(-15.0, 45.0, 100))
        assert torch.allclose(data2.energy[0], torch.linspace(-12.0, 38.0, 100))
        assert torch.allclose(data3.energy[0], torch.linspace(-8.0, 42.0, 100))
        assert data2.y.shape == (1, 100)
        assert data3.y.shape == (1, 100)
        assert data0.y.min().item() >= 0.0
        assert hasattr(data0, "spectrum_scale")

        batch = next(iter(DataLoader(dataset, batch_size=4)))
        assert batch.energy.shape == (4, 100)
        assert batch.y.shape == (4, 100)
        assert batch.spectrum_scale.shape == (4,)
        assert batch.absorber_z.shape == (4,)
        assert batch.absorber_z.tolist() == [26, 26, 26, 26]
        assert batch.core_level.shape == (4,)
        assert batch.core_level.tolist() == [0, 0, 0, 0]

    finally:
        if dataset is not None:
            dataset.close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_per_absorber_e0_normalization()
    test_xanes_dataset()
    test_per_element_scale_skips_invalid_first_element()
    test_per_spectrum_percentile_guard_skips_spikes()
    test_xanes_on_disk_dataset()
    test_xanes_on_disk_dataset_native_energy_grid()
