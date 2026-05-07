"""
Dataset classes for XANES spectra prediction.

Reads structures from an ASE SQLite database (produced by assemble_dataset.py
or assemble_mp_dataset.py), builds PBC-aware graphs via ASE neighbor lists, and
produces one PyG Data object per database row.
"""
import os
import torch
import numpy as np
from torch_geometric.data import InMemoryDataset, OnDiskDataset, Data
from torch_geometric.transforms import Compose
from ase.db import connect
from ase.neighborlist import neighbor_list
from tqdm import tqdm


def absorber_z_tensor(data):
    """Return one absorber atomic number per graph in a Data or Batch object."""
    if not hasattr(data, "absorber_mask") or data.absorber_mask is None:
        raise ValueError("data is missing absorber_mask")
    if not hasattr(data, "z") or data.z is None:
        raise ValueError("data is missing atomic numbers in z")

    mask = data.absorber_mask.bool()
    if mask.sum().item() == 0:
        raise ValueError("data has no absorber atoms")

    z_abs = data.z[mask].long()
    batch = getattr(data, "batch", None)
    if batch is None:
        unique_z = torch.unique(z_abs)
        if unique_z.numel() != 1:
            raise ValueError(
                "absorber_mask spans multiple elements for one E0 target: "
                f"{unique_z.detach().cpu().tolist()}"
            )
        return unique_z.reshape(1)

    batch_abs = batch[mask].long()
    num_graphs = getattr(data, "num_graphs", None)
    if num_graphs is None:
        num_graphs = int(batch.max().item()) + 1

    out = torch.empty(int(num_graphs), dtype=torch.long, device=data.z.device)
    for graph_idx in range(int(num_graphs)):
        graph_z = z_abs[batch_abs == graph_idx]
        if graph_z.numel() == 0:
            raise ValueError(f"graph {graph_idx} has no absorber atoms")
        unique_z = torch.unique(graph_z)
        if unique_z.numel() != 1:
            raise ValueError(
                "absorber_mask spans multiple elements for one E0 target in "
                f"graph {graph_idx}: {unique_z.detach().cpu().tolist()}"
            )
        out[graph_idx] = unique_z[0]
    return out


class E0Normalization:
    """Per-absorber-element z-score normalization of E0 targets."""
    def __init__(self, mean_by_z, std_by_z, count_by_z):
        self.mean_by_z = torch.as_tensor(mean_by_z, dtype=torch.float)
        self.std_by_z = torch.as_tensor(std_by_z, dtype=torch.float)
        self.count_by_z = torch.as_tensor(count_by_z, dtype=torch.long)

    def __call__(self, data):
        if hasattr(data, 'E0') and data.E0 is not None:
            z_abs = int(absorber_z_tensor(data).item())
            if z_abs >= self.count_by_z.numel() or self.count_by_z[z_abs].item() == 0:
                raise ValueError(f"missing E0 normalization statistics for absorber Z={z_abs}")
            mean = self.mean_by_z[z_abs].to(device=data.E0.device, dtype=data.E0.dtype)
            std = self.std_by_z[z_abs].to(device=data.E0.device, dtype=data.E0.dtype)
            data.E0 = (data.E0 - mean) / std
        return data

    def __repr__(self) -> str:
        z_values = torch.nonzero(self.count_by_z > 0, as_tuple=False).flatten().tolist()
        return f'{self.__class__.__name__}(z_values={z_values})'


XANES_ON_DISK_BASE_SCHEMA = {
    "edge_index": {"dtype": torch.long, "size": (2, -1)},
    "pos": {"dtype": torch.float, "size": (-1, 3)},
    "z": {"dtype": torch.long, "size": (-1,)},
    "cell": {"dtype": torch.float, "size": (3, 3)},
    "edge_shift": {"dtype": torch.float, "size": (-1, 3)},
    "absorber_mask": {"dtype": torch.bool, "size": (-1,)},
    "y": {"dtype": torch.float, "size": (1, -1)},
    "E0": {"dtype": torch.float, "size": (1,)},
}


def _xanes_on_disk_schema(energy_grid_mode):
    schema = {key: dict(value) for key, value in XANES_ON_DISK_BASE_SCHEMA.items()}
    if energy_grid_mode == "native":
        schema["energy"] = {"dtype": torch.float, "size": (1, -1)}
    return schema


def _validate_energy_grid_mode(energy_grid_mode):
    valid = {"fixed", "native"}
    if energy_grid_mode not in valid:
        raise ValueError(
            f"energy_grid_mode must be one of {sorted(valid)}, "
            f"got {energy_grid_mode!r}"
        )


def _xanes_cache_stem(
    r_max,
    emin,
    emax,
    num_energy_points,
    spectrum_normalization,
    energy_grid_mode="fixed",
    require_e0_in_grid=True,
):
    _validate_energy_grid_mode(energy_grid_mode)
    e0_suffix = "_e0in" if require_e0_in_grid else "_e0any"
    if energy_grid_mode == "native":
        return (
            f"data_rmax{r_max}_native_e{num_energy_points}"
            f"_{spectrum_normalization}{e0_suffix}"
        )
    return (
        f"data_rmax{r_max}_emin{emin}_emax{emax}"
        f"_e{num_energy_points}_{spectrum_normalization}{e0_suffix}"
    )


def xanes_processed_file_name(
    *,
    dataset_backend,
    r_max,
    emin,
    emax,
    num_energy_points,
    spectrum_normalization,
    energy_grid_mode="fixed",
    require_e0_in_grid=True,
):
    stem = _xanes_cache_stem(
        r_max,
        emin,
        emax,
        num_energy_points,
        spectrum_normalization,
        energy_grid_mode,
        require_e0_in_grid,
    )
    if dataset_backend == "on_disk":
        return f"{stem}.db"
    if dataset_backend == "in_memory":
        return f"{stem}.pt"
    raise ValueError(
        "dataset_backend must be either 'on_disk' or 'in_memory', "
        f"got {dataset_backend!r}"
    )


def _clean_raw_spectrum(raw_spectrum):
    arr = np.asarray(raw_spectrum, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"expected an (N, 2) spectrum, got shape {arr.shape}")

    energy = arr[:, 0]
    intensity = arr[:, 1]
    finite = np.isfinite(energy) & np.isfinite(intensity)
    energy = energy[finite]
    intensity = intensity[finite]
    if energy.size < 3:
        raise ValueError("spectrum has fewer than 3 finite points")

    order = np.argsort(energy)
    energy = energy[order]
    intensity = intensity[order]

    unique_energy, inverse, counts = np.unique(
        energy, return_inverse=True, return_counts=True
    )
    if unique_energy.size != energy.size:
        summed = np.zeros_like(unique_energy, dtype=float)
        np.add.at(summed, inverse, intensity)
        intensity = summed / counts
        energy = unique_energy

    if energy.size < 3:
        raise ValueError("spectrum has fewer than 3 unique finite points")
    if np.any(np.diff(energy) <= 0):
        raise ValueError("spectrum energy grid is not strictly increasing")

    return energy, intensity


def _compose_transform(existing_transform, new_transform):
    if existing_transform is None:
        return new_transform
    return Compose([existing_transform, new_transform])


def _attach_e0_normalization(dataset):
    """
    Calculates per-absorber mean and standard deviation of the edge position
    (E0) over the dataset and attaches the statistics as ``.e0_mean_by_z``,
    ``.e0_std_by_z``, and ``.e0_count_by_z`` attributes to the dataset.
    If ``dataset.transform`` already exists, it is extended with an
    ``E0Normalization`` transform.  
    """

    if len(dataset) == 0:
        return

    first = dataset.get(0)
    if not hasattr(first, "E0") or first.E0 is None:
        return

    # Do a first pass over the dataset and store the E0s for each element Z
    e0_by_z = {}
    max_z = 0
    for idx in range(len(dataset)):
        data = dataset.get(idx)
        z_abs = int(absorber_z_tensor(data).item())
        e0 = float(data.E0.reshape(-1)[0])
        e0_by_z.setdefault(z_abs, []).append(e0)
        max_z = max(max_z, z_abs)

    # Attach the per-element stats (mean, std, count) to the dataset
    dataset.e0_mean_by_z = torch.zeros(max_z + 1, dtype=torch.float)
    dataset.e0_std_by_z = torch.ones(max_z + 1, dtype=torch.float)
    dataset.e0_count_by_z = torch.zeros(max_z + 1, dtype=torch.long)
    for z_abs, values in e0_by_z.items():
        values = torch.tensor(values, dtype=torch.float)
        dataset.e0_mean_by_z[z_abs] = values.mean()
        std = values.std(unbiased=False)
        dataset.e0_std_by_z[z_abs] = std if std.item() >= 1e-6 else 1.0
        dataset.e0_count_by_z[z_abs] = values.numel()

    # Per-element Normalization of E0: each `Z` has its own E0 z-score
    dataset.transform = _compose_transform(
        dataset.transform,
        E0Normalization(dataset.e0_mean_by_z, dataset.e0_std_by_z, dataset.e0_count_by_z),
    )


class XANESDataset(InMemoryDataset):
    """
    In-memory dataset for XANES spectra prediction.

    Reads from an ASE SQLite database where each row contains:
      - An ``Atoms`` object with PBC, cell, and fractional coordinates.
      - Absorber atoms tagged with ``tag == 1``.
      - XANES spectrum stored in ``row.data['xanes']`` as an (N, 2) array.

    For structures with multiple absorber atoms, the absorber mask contains all
    tagged atoms so the model predicts the row-level target spectrum.

    Each ``Data`` object carries:
        * ``z``               (N,) atomic numbers
        * ``pos``             (N, 3) Cartesian positions
        * ``cell``            (3, 3) lattice matrix (row-vector convention)
        * ``edge_index``      (2, E) directed edges
        * ``edge_shift``      (E, 3) Cartesian PBC shift for each edge
        * ``absorber_mask``   (N,) bool, True for tagged absorber atoms
        * ``y``               (1, N_E) interpolated XANES spectrum
        * ``E0``              (1,) absolute edge energy (default 0.0)
    """
    
    def __init__(
        self,
        root: str,
        db_path: str | None = None,
        processed_path: str | None = None,
        processed_file_name: str | None = None,
        r_max: float = 5.0,
        emin: float = -30.0,
        emax: float = 100.0,
        num_energy_points: int = 150,
        preprocess: bool = False,
        filter_multiple_absorbers: bool = False,
        e0_filter_range: tuple[float, float] | None = None, # (min_e0, max_e0)
        require_e0_in_grid: bool = True,
        energy_grid_mode: str = "fixed",
        spectrum_normalization: str = "edge_step",
        normalize_e0: bool = True,
        transform=None,
        pre_transform=None,
    ):
        """
        Args:
            root: Root directory where processed PyG files are cached.
            db_path: Path to the ASE SQLite database file.
            processed_path: Optional direct path to a .pt file. Overrides root/db logic if provided.
            r_max: Cutoff radius (Angstrom) for graph connectivity.
            emin / emax: Define the relative-energy range over which the Gaussian centers are initially 
                         distributed. In fixed-grid mode, they also define the shared interpolation grid.
            num_energy_points: Number of points in the processed energy grid. If a sample has more or
                               fewer points than `num_energy_points`, we interpolate to match it.
            energy_grid_mode: `fixed` interpolate every spectrum onto a shared grid [emin, emax] with 
                              `num_energy_points` points. Ideal when all samples have the same energy 
                              grid or if they all cover the desired energy range.
                              `native` uses each sample's native energy grid bounds. Now, E[0] and E[-1] 
                              can be different for each sample. The number of points between [E[0], E[-1]] 
                              are still forced to `num_energy_points` by interpolation (we need rectangular 
                              energy grids for batching). Ideal when the samples have different energy grid 
                              bounds (more general). 
                              In `native`, because the energy grid is specific to each sample, we store it in
                              the `energy` attribute of each graph as a tensor of shape `(1, num_energy_points)`. 
                              In `fixed`, the energy grid is shared by all samples, so it is not stored on each 
                              graph; training/evaluation constructs the shared grid from `emin`, `emax`, and 
                              `num_energy_points`.
            preprocess: If True, forces reprocessing of the dataset even if processed files exist.
            filter_multiple_absorbers: If True, only keep graphs with exactly one absorber atom.
            require_e0_in_grid: If True, skip spectra whose relative-energy grid does not include 0 eV.
            spectrum_normalization: `edge_step` for physical pre/post-edge normalization (requires 
                                    adequate number of points in the pre-edge and post-edge regions),
                                    `robust_local` for short-window XANES,
                                    `none` to use intensities as stored.
            normalize_e0: If True, z-score normalize E0 targets as a transform.

        OBS1: Because the dataset fits in memory, PyG just concatenates all graphs into a single, big, 
              disjoint graph `_data` in which individual graphs are identified by an index tensor `_slices` 
              that tell us where each graph begins and ends. 
        """
        self.db_path = db_path
        self._processed_file_name = processed_file_name
        self.r_max = r_max
        self.emin = emin
        self.emax = emax
        self.num_energy_points = num_energy_points
        self.energy_grid_mode = energy_grid_mode
        _validate_energy_grid_mode(self.energy_grid_mode)
        self.target_energy_grid = (
            torch.linspace(emin, emax, num_energy_points)
            if self.energy_grid_mode == "fixed"
            else None
        )
        self.filter_multiple_absorbers = filter_multiple_absorbers
        self.e0_filter_range = e0_filter_range
        self.require_e0_in_grid = require_e0_in_grid
        self.spectrum_normalization = spectrum_normalization
        self.normalize_e0 = normalize_e0
        self._validate_spectrum_normalization()
        
        # 1. Direct path loading
        if processed_path is not None and os.path.exists(processed_path):
            super().__init__(root, transform, pre_transform)
            self._load_processed(processed_path)
            if self.normalize_e0:
                _attach_e0_normalization(self)
            return

        # 2. Force re-processing if requested
        processed_file = self.processed_file_names[0]
        full_cache_path = os.path.join(root, "processed", processed_file)
        if preprocess and os.path.exists(full_cache_path):
            print(f"Preprocess=True: Deleting cache to force rebuild: {processed_file}")
            os.remove(full_cache_path)

        # 3. Super init triggers process() automatically if files are missing
        super().__init__(root, transform, pre_transform)
        # 'pre_transform' is applied only when the graph is created during process(); changes are saved to disk.
        # 'transform' is applied to each graph after it is loaded from the cache; changes are not saved to disk.

        # 4. Load processed data into memory
        if os.path.exists(self.processed_paths[0]):
            self._load_processed(self.processed_paths[0])
        # Note that processed_path is created by the super().__init__() method

        # 5. Normalize E0 on the fly via PyG transform
        if self.normalize_e0:
            _attach_e0_normalization(self)



    @staticmethod
    def normalize_xanes(E=None, mu=None, E0=None, pre_range=(-55, -20), post_range=(80, 150), post_order=1):
        """
        Normalize a XANES spectrum using pre-edge subtraction and post-edge scaling to ensure unit edge step.
        """
        if E is not None and mu is not None:
            E = np.asarray(E, dtype=float)
            mu = np.asarray(mu, dtype=float)
        else:
            raise ValueError("Provide both E and mu.")

        if E0 is None:
            if np.min(E) <= 0 <= np.max(E):
                E0 = 0.0
            else:
                dmu_dE = np.gradient(mu, E)
                E0 = E[np.argmax(dmu_dE)]

        # Define fitting windows
        pre_mask = (E >= E0 + pre_range[0]) & (E <= E0 + pre_range[1])
        post_mask = (E >= E0 + post_range[0]) & (E <= E0 + post_range[1])

        if pre_mask.sum() < 2 or post_mask.sum() < post_order + 1:
            raise ValueError("Not enough points in pre-edge or post-edge ranges for normalization.")

        # Fits
        p_pre = np.polyfit(E[pre_mask], mu[pre_mask], 1)
        p_post = np.polyfit(E[post_mask], mu[post_mask], post_order)

        pre_line = np.polyval(p_pre, E)
        step = np.polyval(p_post, E0) - np.polyval(p_pre, E0)

        if np.isclose(step, 0.0):
            raise ValueError("Computed edge step is zero or too close to zero.")

        mu_norm = (mu - pre_line) / step
        return np.column_stack([E, mu_norm]), np.column_stack([E, mu])

    def _load_processed(self, path):
        self.load(path)

    @staticmethod
    def normalize_xanes_robust_local(
        E=None,
        mu=None,
        baseline_energy_max=0.0,
        baseline_points=5,
        top_fraction=0.10,
        eps=1e-12,
    ):
        """
        Normalize a short-window XANES spectrum without assuming a post-edge plateau.

        The baseline is the median intensity below ``baseline_energy_max`` when
        enough pre-edge points are present, otherwise the median of the first
        few points. The scale is the mean of the highest ``top_fraction`` of
        baseline-corrected intensities, which is steadier than scaling by one
        maximum point.
        """
        if E is not None and mu is not None:
            E = np.asarray(E, dtype=float)
            mu = np.asarray(mu, dtype=float)
        else:
            raise ValueError("Provide both E and mu.")

        finite = np.isfinite(E) & np.isfinite(mu)
        E = E[finite]
        mu = mu[finite]
        if E.size < 3:
            raise ValueError("Not enough finite spectrum points for normalization.")

        order = np.argsort(E)
        E = E[order]
        mu = mu[order]

        baseline_mask = E < baseline_energy_max
        if baseline_mask.sum() >= 3:
            baseline = float(np.nanmedian(mu[baseline_mask]))
        else:
            n_baseline = min(baseline_points, mu.size)
            baseline = float(np.nanmedian(mu[:n_baseline]))

        mu_corr = mu - baseline
        n_top = max(1, int(np.ceil(mu_corr.size * top_fraction)))
        top_values = np.sort(mu_corr)[-n_top:]
        scale = float(np.nanmean(top_values))
        if not np.isfinite(scale) or scale <= eps:
            scale = float(np.nanmax(mu_corr))

        if not np.isfinite(scale) or scale <= eps:
            raise ValueError("Computed robust-local normalization scale is non-positive.")

        mu_norm = mu_corr / scale
        return np.column_stack([E, mu_norm]), np.column_stack([E, mu])

    def _validate_spectrum_normalization(self):
        valid = {"edge_step", "robust_local", "none"}
        if self.spectrum_normalization not in valid:
            raise ValueError(
                f"spectrum_normalization must be one of {sorted(valid)}, "
                f"got {self.spectrum_normalization!r}"
            )

    def _normalize_spectrum(self, E, mu):
        if self.spectrum_normalization == "edge_step":
            norm_xas, _ = self.normalize_xanes(E=E, mu=mu)
            return norm_xas[:, 1]
        if self.spectrum_normalization == "robust_local":
            norm_xas, _ = self.normalize_xanes_robust_local(E=E, mu=mu)
            return norm_xas[:, 1]
        if self.spectrum_normalization == "none":
            return np.asarray(mu, dtype=float)
        raise RuntimeError("unreachable spectrum normalization mode")

    # ------------------------------------------------------------------
    # PyG boilerplate
    # ------------------------------------------------------------------
    @property
    def processed_file_names(self):
        if self._processed_file_name is not None:
            return [self._processed_file_name]
        return [
            xanes_processed_file_name(
                dataset_backend="in_memory",
                r_max=self.r_max,
                emin=self.emin,
                emax=self.emax,
                num_energy_points=self.num_energy_points,
                spectrum_normalization=self.spectrum_normalization,
                energy_grid_mode=self.energy_grid_mode,
                require_e0_in_grid=self.require_e0_in_grid,
            )
        ]

    def _spectrum_tensors(self, row):
        raw_e, raw_y = _clean_raw_spectrum(row.data.get("xanes"))

        if self.require_e0_in_grid and not (raw_e.min() <= 0.0 <= raw_e.max()):
            raise ValueError(
                "E0 is outside the relative-energy grid; "
                f"range=[{raw_e.min():.3f}, {raw_e.max():.3f}] eV"
            )

        if self.energy_grid_mode == "fixed":
            if raw_e.min() > self.emin or raw_e.max() < self.emax:
                raise ValueError(
                    f"spectrum range [{raw_e.min():.3f}, {raw_e.max():.3f}] "
                    f"does not cover training grid [{self.emin:.3f}, {self.emax:.3f}]"
                )

        norm_y = self._normalize_spectrum(E=raw_e, mu=raw_y)
        if norm_y.shape[0] != raw_e.shape[0]:
            raise ValueError(
                "normalization changed spectrum length; cannot align energy and intensity"
            )

        if self.energy_grid_mode == "native":
            if raw_e.shape[0] == self.num_energy_points:
                native_e = raw_e
                native_y = norm_y
            else:
                native_e = np.linspace(
                    raw_e.min(), raw_e.max(), self.num_energy_points
                )
                native_y = np.interp(native_e, raw_e, norm_y)
            energy = torch.tensor(native_e, dtype=torch.float).unsqueeze(0)
            y = torch.tensor(native_y, dtype=torch.float).unsqueeze(0)
            return y, energy

        uniform_energy_grid = self.target_energy_grid.numpy()
        interp_y = np.interp(uniform_energy_grid, raw_e, norm_y)
        y = torch.tensor(interp_y, dtype=torch.float).unsqueeze(0)
        return y, None

    # ------------------------------------------------------------------
    # Processing the database and turning it into a graph
    # ------------------------------------------------------------------
    # Note that process() is called automatically by the super().__init__() method
    # if the processed files do not exist. It is a magic method present in the super 
    # class that PyG expect us to override.
    def process(self):
        if self.db_path is None:
            raise RuntimeError(
                "PyG is attempting to process the dataset (because the processed .pt cache "
                "file was not found), but `db_path` is None. Please provide "
                "`data.preprocessing.db_path` in your config or CLI arguments so the "
                "dataset can be built."
            )

        data_list = []

        with connect(self.db_path) as db:
            n_rows = db.count()
            for row in tqdm(db.select(), total=n_rows, desc="Processing DB"):
                atoms = row.toatoms()

                # Normalize before interpolation. Edge-step normalization is best
                # for wide FDMNES spectra; robust_local is intended for short MP windows.
                try:
                    y, energy = self._spectrum_tensors(row)
                except Exception as e:
                    print(f"Skipping row id={row.id}: {e}")
                    continue

                # y has (1, N_E) shape to indicate PyG that `y` is a graph property, not a node property.

                # Use helper to build graph
                try:
                    e0_val = float(row.get('E0', 0.0))
                    
                    # Filter out E0 outliers (e.g. non-Fe elements) if range is provided
                    if self.e0_filter_range is not None:
                        e_min, e_max = self.e0_filter_range
                        if not (e_min <= e0_val <= e_max):
                            continue 

                    data = atoms_to_graph(atoms, r_max=self.r_max)
                    data.y = y # Add spectrum target
                    if energy is not None:
                        data.energy = energy
                    data.E0 = torch.tensor([e0_val], dtype=torch.float) 
                    
                    if self.pre_transform is not None:
                        data = self.pre_transform(data)
                        
                    if self.filter_multiple_absorbers and data.absorber_mask.sum() != 1:
                        continue

                    data_list.append(data)
                except ValueError as e:
                    print(f"Skipping row id={row.id}: {e}")
                    continue

        if len(data_list) > 0:
            print(
                f"Processed {len(data_list)} graphs from {self.db_path} "
                f"with {self.spectrum_normalization} spectrum normalization."
            )
        self.save(data_list, self.processed_paths[0])


class XANESOnDiskDataset(OnDiskDataset):
    """
    On-disk dataset for large XANES graph collections.

    This class stores each processed PyG ``Data`` graph as one row in a PyG
    ``OnDiskDataset`` database, so distributed training workers do not each load
    a full CPU copy of the graph dataset.
    """

    normalize_xanes = staticmethod(XANESDataset.normalize_xanes)
    normalize_xanes_robust_local = staticmethod(XANESDataset.normalize_xanes_robust_local)
    _validate_spectrum_normalization = XANESDataset._validate_spectrum_normalization
    _normalize_spectrum = XANESDataset._normalize_spectrum
    _spectrum_tensors = XANESDataset._spectrum_tensors

    def __init__(
        self,
        root: str,
        db_path: str | None = None,
        processed_file_name: str | None = None,
        r_max: float = 5.0,
        emin: float = -30.0,
        emax: float = 100.0,
        num_energy_points: int = 150,
        preprocess: bool = False,
        filter_multiple_absorbers: bool = False,
        e0_filter_range: tuple[float, float] | None = None,
        require_e0_in_grid: bool = True,
        energy_grid_mode: str = "fixed",
        spectrum_normalization: str = "edge_step",
        normalize_e0: bool = True,
        backend: str = "sqlite",
        transform=None,
    ):
        self.db_path = db_path
        self._processed_file_name = processed_file_name
        self.r_max = r_max
        self.emin = emin
        self.emax = emax
        self.num_energy_points = num_energy_points
        self.energy_grid_mode = energy_grid_mode
        _validate_energy_grid_mode(self.energy_grid_mode)
        self.target_energy_grid = (
            torch.linspace(emin, emax, num_energy_points)
            if self.energy_grid_mode == "fixed"
            else None
        )
        self.filter_multiple_absorbers = filter_multiple_absorbers
        self.e0_filter_range = e0_filter_range
        self.require_e0_in_grid = require_e0_in_grid
        self.spectrum_normalization = spectrum_normalization
        self.normalize_e0 = normalize_e0
        self._validate_spectrum_normalization()

        processed_file = self.processed_file_names
        full_cache_path = os.path.join(root, "processed", processed_file)
        if preprocess:
            for path in (full_cache_path, f"{full_cache_path}-wal", f"{full_cache_path}-shm"):
                if os.path.exists(path):
                    print(f"Preprocess=True: Deleting cache to force rebuild: {os.path.basename(path)}")
                    os.remove(path)

        super().__init__(
            root=root,
            transform=transform,
            backend=backend,
            schema=_xanes_on_disk_schema(self.energy_grid_mode),
        )

        if self.normalize_e0:
            _attach_e0_normalization(self)

    @property
    def processed_file_names(self):
        if self._processed_file_name is not None:
            return self._processed_file_name
        return xanes_processed_file_name(
            dataset_backend="on_disk",
            r_max=self.r_max,
            emin=self.emin,
            emax=self.emax,
            num_energy_points=self.num_energy_points,
            spectrum_normalization=self.spectrum_normalization,
            energy_grid_mode=self.energy_grid_mode,
            require_e0_in_grid=self.require_e0_in_grid,
        )

    def serialize(self, data: Data):
        return data.to_dict()

    def deserialize(self, data):
        return Data.from_dict(data)

    def process(self):
        if self.db_path is None:
            raise RuntimeError(
                "PyG is attempting to process the on-disk dataset (because the "
                "processed cache was not found), but `db_path` is None. Please "
                "provide `data.preprocessing.db_path` during preprocessing, or "
                "point `data.dataset_path` at an existing processed on-disk dataset."
            )

        batch = []
        processed_count = 0
        batch_size = 1000

        with connect(self.db_path) as db:
            n_rows = db.count()
            for row in tqdm(db.select(), total=n_rows, desc="Processing DB"):
                atoms = row.toatoms()

                try:
                    y, energy = self._spectrum_tensors(row)
                except Exception as e:
                    print(f"Skipping row id={row.id}: {e}")
                    continue

                try:
                    e0_val = float(row.get("E0", 0.0))

                    if self.e0_filter_range is not None:
                        e_min, e_max = self.e0_filter_range
                        if not (e_min <= e0_val <= e_max):
                            continue

                    data = atoms_to_graph(atoms, r_max=self.r_max)
                    data.y = y
                    if energy is not None:
                        data.energy = energy
                    data.E0 = torch.tensor([e0_val], dtype=torch.float)

                    if self.filter_multiple_absorbers and data.absorber_mask.sum() != 1:
                        continue

                    batch.append(data)
                    if len(batch) >= batch_size:
                        self.extend(batch)
                        processed_count += len(batch)
                        batch = []
                except ValueError as e:
                    print(f"Skipping row id={row.id}: {e}")
                    continue

        if batch:
            self.extend(batch)
            processed_count += len(batch)

        print(
            f"Processed {processed_count} graphs from {self.db_path} "
            f"with {self.spectrum_normalization} spectrum normalization."
        )


def build_xanes_dataset(
    *,
    dataset_backend: str = "on_disk",
    on_disk_backend: str = "sqlite",
    **kwargs,
):
    """
    Build the requested XANES dataset backend.

    ``on_disk`` is intended for the full MP dataset and distributed training.
    ``in_memory`` is intended for small local graph caches.
    """
    if dataset_backend == "on_disk":
        processed_path = kwargs.pop("processed_path", None)
        if processed_path is not None:
            raise ValueError(
                "`processed_path` points to an in-memory .pt cache and is not "
                "supported with dataset_backend='on_disk'. Set data.root to the "
                "on-disk dataset root instead."
            )
        return XANESOnDiskDataset(
            backend=on_disk_backend,
            **kwargs,
        )

    if dataset_backend == "in_memory":
        return XANESDataset(**kwargs)

    raise ValueError(
        "dataset_backend must be either 'on_disk' or 'in_memory', "
        f"got {dataset_backend!r}"
    )


def atoms_to_graph(atoms, r_max=6.0):
    """
    Converts an ASE Atoms object into a PyG Data object ready for E3GNN.
    
    Args:
        atoms (ase.Atoms): The structural data with PBC and tags.
        r_max (float): Neighbor cutoff radius.
        
    Returns:
        torch_geometric.data.Data: Prepared graph.
    """
    # 1. Structural tensors
    z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long) # (N,)
    pos = torch.tensor(atoms.get_positions(), dtype=torch.float) # (N, 3)
    cell = torch.tensor(np.asarray(atoms.get_cell(), dtype=float), dtype=torch.float) # (3, 3)

    # 2. PBC-aware neighbour list
    idx_i, idx_j, S = neighbor_list("ijS", atoms, cutoff=r_max) # [(E,), (E,), (E, 3)]
    edge_index = torch.tensor(np.stack([idx_i, idx_j], axis=0), dtype=torch.long) # (2, E)
    edge_shift = torch.tensor(S @ cell.numpy(), dtype=torch.float) # (E, 3)
    # `S` is a matrix of integer PBC shifts for each edge. True PBC distance is thus 
    # D = r_j - r_i + S @ cell, where r_i and r_j are always the (x,y,z) of the atoms 
    # in the "real" unit cell.

    # 3. Absorber sites
    absorber_mask = torch.tensor(atoms.get_tags(), dtype=torch.bool)

    if not absorber_mask.any():
        raise ValueError("No absorber tag (tag=1) found in structure.")

    # 4. Create PyG Data object
    data = Data(
        edge_index=edge_index, 
        pos=pos,
        z=z, # kwargs from here on
        cell=cell,
        edge_shift=edge_shift,
        absorber_mask=absorber_mask,
    ) # Note that 'y' is added later in the process() method.

    return data

if __name__ == "__main__":
    # Example usage / Testing script
    import argparse
    
    parser = argparse.ArgumentParser(description="Test XANES dataset processing.")
    parser.add_argument("--db", type=str, default="xanes_data.db", help="Path to ASE SQLite database.")
    parser.add_argument("--root", type=str, default="data/processed_test", help="Root directory for PyG processing.")
    parser.add_argument("--rmax", type=float, default=5.0, help="Neighbor cutoff radius.")
    parser.add_argument("--filter-multiple-absorbers", default=False, help="Only keep graphs with exactly one absorber.")
    args = parser.parse_args()

    # Initialize dataset
    print(f"--- Initializing Dataset ---")
    print(f"DB Path: {args.db}")
    print(f"Processed Root: {args.root}")
    
    dataset = XANESDataset(
        root=args.root,
        db_path=args.db,
        r_max=args.rmax,
        filter_multiple_absorbers=args.filter_multiple_absorbers,
        preprocess=True # Force rebuild for testing
    )

    print(f"\n--- Dataset Summary ---")
    print(f"Number of graphs: {len(dataset)}")
    
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"\n--- Sample Graph Inspection ---")
        print(f"Data object: {sample}")
        print(f"z (Atomic numbers): {sample.z.shape} -> {sample.z[:5]}...")
        print(f"pos (Positions): {sample.pos.shape}")
        print(f"edge_index: {sample.edge_index.shape}")
        print(f"edge_shift: {sample.edge_shift.shape}")
        print(f"y (Spectrum): {sample.y.shape}")
        print(f"Absorber count: {sample.absorber_mask.sum().item()}")
