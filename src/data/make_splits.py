"""
Create fixed index splits for large XANES on-disk graph caches.

The dataset is stratified by absorber element, spectroscopy core level, number
of atoms, and the absolute energy origin used for reconstruction.
If a group/stratum has fewer than ``min_stratum_size`` samples, it is merged with
the next-larger stratum by absorber/core-level label only.

The script writes text files containing one graph index per line. Training can
reuse the full on-disk PyG cache while selecting all/small/medium train subsets
and two fixed validation subsets through ``configs/config.yaml``.

The splits are saved to the output directory as:
- train_small.txt (default: 50k graphs)
- train_medium.txt (default: 150k graphs)
- train_all.txt (all graphs except val_tune and val_final)
- val_tune.txt (default: 40k graphs)
- val_final.txt (default: 40k graphs)
"""
import argparse
import os
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from src.data.core_levels import CORE_LEVEL_TO_ID
from src.data.dataset import absorber_z_tensor, build_xanes_dataset, core_level_tensor


@dataclass(frozen=True)
class SampleMeta:
    index: int
    absorber_core_label: str
    stratum: str


def infer_root_from_cache_db(cache_db):
    cache_db = os.path.abspath(cache_db)
    processed_dir = os.path.basename(os.path.dirname(cache_db))
    if processed_dir != "processed":
        raise ValueError(
            "--cache-db must point to a file inside a processed/ directory, "
            "or pass --root explicitly."
        )
    return os.path.dirname(os.path.dirname(cache_db))


def cache_stem_from_path(cache_db):
    return os.path.splitext(os.path.basename(cache_db))[0]


def parse_cache_stem(stem):
    parts = stem.split("_")
    parsed = {}
    if "_per_element" in stem:
        parsed["spectrum_normalization"] = "per_element"
    elif "_per_spectrum" in stem:
        parsed["spectrum_normalization"] = "per_spectrum"
    elif "_edge_step" in stem:
        parsed["spectrum_normalization"] = "edge_step"
    elif "_none" in stem:
        parsed["spectrum_normalization"] = "none"
    for part in parts:
        if part.startswith("rmax"):
            parsed["r_max"] = float(part.removeprefix("rmax"))
        elif part.startswith("emin"):
            parsed["emin"] = float(part.removeprefix("emin"))
        elif part.startswith("emax"):
            parsed["emax"] = float(part.removeprefix("emax"))
        elif part.startswith("e") and part.removeprefix("e").isdigit():
            parsed["num_energy_points"] = int(part.removeprefix("e"))
        elif part == "native":
            parsed["energy_grid_mode"] = "native"
        elif part.startswith("p"):
            try:
                parsed["spectrum_percentile"] = float(part.removeprefix("p"))
            except ValueError:
                pass
        elif part.startswith("max"):
            try:
                parsed["spectrum_max_after_normalization"] = float(part.removeprefix("max"))
            except ValueError:
                pass
        elif part == "e0in":
            parsed["require_e0_in_grid"] = True
        elif part == "e0any":
            parsed["require_e0_in_grid"] = False
    if "energy_grid_mode" not in parsed and (
        "emin" in parsed or "emax" in parsed
    ):
        parsed["energy_grid_mode"] = "fixed"
    return parsed


def quantile_bins(values, n_bins):
    if n_bins <= 1:
        return np.zeros(len(values), dtype=int)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.unique(np.quantile(values, quantiles))
    if len(edges) == 0:
        return np.zeros(len(values), dtype=int)
    return np.searchsorted(edges, values, side="right")


def absorber_core_label(data):
    z_abs = int(absorber_z_tensor(data).item())
    core_level = int(core_level_tensor(data).item())
    return f"z={z_abs}|core={core_level}"


def stratification_energy_origin(data):
    e0 = float(data.E0.reshape(-1)[0])
    if np.isfinite(e0):
        return e0
    origin = float(data.energy_origin_abs.reshape(-1)[0])
    if not np.isfinite(origin):
        raise ValueError("data.energy_origin_abs must be finite for split stratification")
    return origin


def collect_metadata(dataset, n_bins, min_stratum_size):
    n_atoms = np.empty(len(dataset), dtype=float)
    energy_origin = np.empty(len(dataset), dtype=float)
    absorber_core_labels = []

    for idx in tqdm(range(len(dataset)), desc="Reading graph metadata"):
        data = dataset.get(idx)
        n_atoms[idx] = int(data.z.numel())
        energy_origin[idx] = stratification_energy_origin(data)
        absorber_core_labels.append(absorber_core_label(data))

    atom_bins = quantile_bins(n_atoms, n_bins)
    energy_bins = quantile_bins(energy_origin, n_bins)
    detailed = [
        f"{absorber_core_labels[idx]}|natoms={atom_bins[idx]}|origin={energy_bins[idx]}"
        for idx in range(len(dataset))
    ]
    detailed_counts = Counter(detailed)

    metas = []
    for idx, label in enumerate(absorber_core_labels):
        stratum = detailed[idx]
        if detailed_counts[stratum] < min_stratum_size:
            stratum = label
        metas.append(SampleMeta(index=idx, absorber_core_label=label, stratum=stratum))
    return metas


def stratified_take(pool, metas_by_index, size, rng):
    if size > len(pool):
        raise ValueError(f"Requested {size} samples from a pool of only {len(pool)}")
    if size == len(pool):
        result = list(pool)
        rng.shuffle(result)
        return result

    groups = defaultdict(list)
    for idx in pool:
        groups[metas_by_index[idx].stratum].append(idx)
    for values in groups.values():
        rng.shuffle(values)

    total = len(pool)
    quotas = {}
    fractions = []
    for stratum, values in groups.items():
        exact = size * len(values) / total
        quota = int(np.floor(exact))
        if size >= len(groups) and quota == 0:
            quota = 1
        quota = min(quota, len(values))
        quotas[stratum] = quota
        fractions.append((exact - np.floor(exact), stratum))

    while sum(quotas.values()) > size:
        candidates = [
            (quotas[stratum], len(groups[stratum]), stratum)
            for stratum in quotas
            if quotas[stratum] > 0
        ]
        _, _, stratum = max(candidates)
        quotas[stratum] -= 1

    fractions.sort(reverse=True)
    while sum(quotas.values()) < size:
        changed = False
        for _, stratum in fractions:
            if quotas[stratum] < len(groups[stratum]):
                quotas[stratum] += 1
                changed = True
                if sum(quotas.values()) == size:
                    break
        if not changed:
            raise RuntimeError("Could not allocate stratified split quotas")

    result = []
    for stratum, quota in quotas.items():
        result.extend(groups[stratum][:quota])
    rng.shuffle(result)
    return result


def write_indices(path, indices, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for line in header:
            f.write(f"# {line}\n")
        for idx in indices:
            f.write(f"{idx}\n")


def write_summary(path, splits, metas_by_index):
    rows = ["split\tcount\tabsorber_core_counts"]
    for name, indices in splits.items():
        counts = Counter(metas_by_index[idx].absorber_core_label for idx in indices)
        count_text = ",".join(f"{key}:{counts[key]}" for key in sorted(counts))
        rows.append(f"{name}\t{len(indices)}\t{count_text}")
    with open(path, "w") as f:
        f.write("\n".join(rows))
        f.write("\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-db",
        required=True,
        help=(
            "Path to the processed PyG on-disk cache, e.g. "
            "processed/data_rmax5.0_native_emin-5.0_emax45.0_e180_per_element_e0in.db."
        ),
    )
    parser.add_argument("--root", default=None, help="Dataset root. Inferred from --cache-db by default.")
    parser.add_argument("--output-dir", default=None, help="Directory for split index files.")
    parser.add_argument("--small-train-size", type=int, default=50_000)
    parser.add_argument("--medium-train-size", type=int, default=150_000)
    parser.add_argument("--val-tune-size", type=int, default=40_000)
    parser.add_argument("--val-final-size", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratify-bins", type=int, default=5)
    parser.add_argument("--min-stratum-size", type=int, default=25)
    parser.add_argument("--on-disk-backend", default="sqlite")
    parser.add_argument("--rmax", type=float, default=None)
    parser.add_argument("--emin", type=float, default=None)
    parser.add_argument("--emax", type=float, default=None)
    parser.add_argument("--num-energy-points", type=int, default=None)
    parser.add_argument("--energy-grid-mode", choices=["fixed", "native"], default=None)
    parser.add_argument(
        "--spectrum-normalization",
        choices=["edge_step", "per_element", "per_spectrum", "none"],
        default=None,
    )
    parser.add_argument("--spectrum-percentile", type=float, default=None)
    parser.add_argument("--spectrum-max-after-normalization", type=float, default=None)
    parser.add_argument(
        "--allow-e0-outside-grid",
        action="store_true",
        help="Use caches built without requiring 0 eV in the relative-energy grid.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cache_db = os.path.abspath(args.cache_db)
    if not os.path.exists(cache_db):
        raise FileNotFoundError(cache_db)

    root = os.path.abspath(args.root) if args.root else infer_root_from_cache_db(cache_db)
    inferred = parse_cache_stem(cache_stem_from_path(cache_db))
    r_max = args.rmax if args.rmax is not None else inferred.get("r_max", 5.0)
    emin = args.emin if args.emin is not None else inferred.get("emin", -5.0)
    emax = args.emax if args.emax is not None else inferred.get("emax", 45.0)
    num_energy_points = (
        args.num_energy_points
        if args.num_energy_points is not None
        else inferred.get("num_energy_points", 180)
    )
    energy_grid_mode = args.energy_grid_mode or inferred.get("energy_grid_mode", "native")
    spectrum_normalization = (
        args.spectrum_normalization
        or inferred.get("spectrum_normalization", "per_element")
    )
    spectrum_percentile = (
        args.spectrum_percentile
        if args.spectrum_percentile is not None
        else inferred.get("spectrum_percentile", 99.0)
    )
    spectrum_max_after_normalization = (
        args.spectrum_max_after_normalization
        if args.spectrum_max_after_normalization is not None
        else inferred.get("spectrum_max_after_normalization", 2.0)
    )
    require_e0_in_grid = not args.allow_e0_outside_grid
    if "require_e0_in_grid" in inferred and not args.allow_e0_outside_grid:
        require_e0_in_grid = inferred["require_e0_in_grid"]

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = os.path.join("splits", f"{cache_stem_from_path(cache_db)}_seed{args.seed}")
    output_dir = os.path.abspath(output_dir)

    dataset = build_xanes_dataset(
        dataset_backend="on_disk",
        on_disk_backend=args.on_disk_backend,
        root=root,
        db_path=None,
        processed_file_name=os.path.basename(cache_db),
        r_max=r_max,
        emin=emin,
        emax=emax,
        num_energy_points=num_energy_points,
        energy_grid_mode=energy_grid_mode,
        preprocess=False,
        require_e0_in_grid=require_e0_in_grid,
        spectrum_normalization=spectrum_normalization,
        spectrum_percentile=spectrum_percentile,
        spectrum_max_after_normalization=spectrum_max_after_normalization,
        core_level_to_id=CORE_LEVEL_TO_ID,
        normalize_e0=False,
    )

    total_requested = args.medium_train_size + args.val_tune_size + args.val_final_size
    if args.small_train_size > args.medium_train_size:
        raise ValueError("--small-train-size must be <= --medium-train-size")
    if total_requested > len(dataset):
        raise ValueError(
            f"Requested {total_requested} disjoint train/validation samples, "
            f"but the dataset has only {len(dataset)} graphs."
        )

    metas = collect_metadata(dataset, args.stratify_bins, args.min_stratum_size)
    metas_by_index = {meta.index: meta for meta in metas}
    rng = np.random.default_rng(args.seed)
    all_indices = list(range(len(dataset)))

    val_tune = stratified_take(all_indices, metas_by_index, args.val_tune_size, rng)
    remaining = sorted(set(all_indices) - set(val_tune))
    val_final = stratified_take(remaining, metas_by_index, args.val_final_size, rng)
    train_pool = sorted(set(remaining) - set(val_final))
    train_medium = stratified_take(train_pool, metas_by_index, args.medium_train_size, rng)
    train_small = stratified_take(train_medium, metas_by_index, args.small_train_size, rng)

    header = [
        f"source_cache={cache_db}",
        f"seed={args.seed}",
        "one graph index per non-comment line",
    ]
    splits = {
        "train_small": train_small,
        "train_medium": train_medium,
        "train_all": train_pool,
        "val_tune": val_tune,
        "val_final": val_final,
    }
    for name, indices in splits.items():
        write_indices(os.path.join(output_dir, f"{name}.txt"), indices, [*header, f"split={name}"])
    write_summary(os.path.join(output_dir, "summary.tsv"), splits, metas_by_index)

    print(f"Dataset graphs: {len(dataset)}")
    print(f"Wrote splits to: {output_dir}")
    for name, indices in splits.items():
        print(f"{name}: {len(indices)}")


if __name__ == "__main__":
    main()
