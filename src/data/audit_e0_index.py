"""Audit where physical E0 falls on each sample energy grid.

This helps diagnose datasets whose spectra are referenced to the first sampled
energy rather than to the physical edge. For each graph or raw ASE DB row, the
script computes::

    relative_E0 = E0 - energy_origin_abs

and reports the fractional grid index where ``relative_E0`` falls, grouped by
absorber element or absorber/core-level pair.
"""
import argparse
import os
from collections import Counter, defaultdict

import numpy as np
import torch
from ase.db import connect
from omegaconf import OmegaConf
from tqdm import tqdm

from src.data.core_levels import (
    CORE_LEVEL_TO_ID,
    core_level_id_from_label,
    core_level_id_from_row,
    normalize_core_level_mapping,
)
from src.data.dataset import (
    _clean_raw_spectrum,
    _row_energy_metadata,
    absorber_z_from_row,
    absorber_z_tensor,
    build_xanes_dataset,
    core_level_tensor,
)
from src.data.make_splits import parse_cache_stem

try:
    from ase.data import chemical_symbols
except Exception:  # pragma: no cover - ASE should provide this in normal runs.
    chemical_symbols = None


def element_symbol(z_abs):
    if chemical_symbols is None:
        return str(z_abs)
    if 0 <= int(z_abs) < len(chemical_symbols):
        symbol = chemical_symbols[int(z_abs)]
        if symbol:
            return symbol
    return str(z_abs)


def resolve_path(path, root):
    path = os.path.expanduser(str(path))
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(root, path))


def infer_root_from_processed_path(dataset_path):
    dataset_path = os.path.abspath(dataset_path)
    processed_dir = os.path.dirname(dataset_path)
    if os.path.basename(processed_dir) != "processed":
        raise ValueError(
            "Processed dataset paths must be inside a processed/ directory, "
            "or pass --root explicitly."
        )
    return os.path.dirname(processed_dir)


def resolve_processed_dataset_path(dataset_path, root=None):
    dataset_path = os.path.abspath(
        resolve_path(dataset_path, os.path.abspath(root or "."))
    )
    ext = os.path.splitext(dataset_path)[1].lower()
    if root is None:
        root = infer_root_from_processed_path(dataset_path)
    else:
        root = os.path.abspath(root)

    processed_dir = os.path.dirname(dataset_path)
    if os.path.basename(processed_dir) != "processed":
        raise ValueError(f"--dataset-path must point inside processed/: {dataset_path}")

    if ext == ".pt":
        return {
            "dataset_backend": "in_memory",
            "processed_path": dataset_path,
            "processed_file_name": os.path.basename(dataset_path),
            "root": root,
        }
    if ext == ".db":
        return {
            "dataset_backend": "on_disk",
            "processed_path": None,
            "processed_file_name": os.path.basename(dataset_path),
            "root": root,
        }
    raise ValueError(f"--dataset-path must point to a .pt or .db cache, got {dataset_path}")


def get_cfg_value(cfg, path, default=None):
    if cfg is None:
        return default
    value = cfg
    for key in path:
        if value is None or key not in value:
            return default
        value = value[key]
    return value


def core_mapping_from_config(cfg):
    mapping = get_cfg_value(cfg, ("data", "preprocessing", "core_level_to_id"), None)
    return normalize_core_level_mapping(mapping or CORE_LEVEL_TO_ID)


def core_id_to_label_map(mapping):
    mapping = normalize_core_level_mapping(mapping)
    if mapping is None:
        return {}
    return {int(level_id): label for label, level_id in mapping.items()}


def label_for_core_id(core_id, reverse_mapping):
    if core_id is None:
        return "NA"
    return reverse_mapping.get(int(core_id), str(int(core_id)))


def cache_stem_from_path(dataset_path):
    return os.path.splitext(os.path.basename(dataset_path))[0]


def choose_metadata(args, cfg, inferred, key, config_path, default):
    arg_value = getattr(args, key, None)
    if arg_value is not None:
        return arg_value
    if key in inferred:
        return inferred[key]
    return get_cfg_value(cfg, config_path, default)


def build_processed_dataset(args, cfg):
    data_root = os.path.abspath(
        os.path.expanduser(str(get_cfg_value(cfg, ("data", "root"), ".")))
    )
    dataset_path = args.dataset_path or get_cfg_value(cfg, ("data", "dataset_path"), None)
    if dataset_path is None:
        raise ValueError(
            "Provide --dataset-path or set data.dataset_path in the config. "
            "Use --raw-db for an unprocessed ASE database."
        )

    dataset_path = resolve_path(dataset_path, data_root)
    root = os.path.abspath(args.root) if args.root else None
    info = resolve_processed_dataset_path(dataset_path, root=root)
    inferred = parse_cache_stem(cache_stem_from_path(dataset_path))
    preprocess_cfg = get_cfg_value(cfg, ("data", "preprocessing"), {}) or {}
    core_level_to_id = core_mapping_from_config(cfg)

    kwargs = {
        "dataset_backend": info["dataset_backend"],
        "on_disk_backend": args.on_disk_backend,
        "root": info["root"],
        "db_path": None,
        "processed_path": info["processed_path"],
        "processed_file_name": info["processed_file_name"],
        "r_max": args.rmax
        if args.rmax is not None
        else inferred.get(
            "r_max",
            get_cfg_value(cfg, ("data", "preprocessing", "r_max"), 5.0),
        ),
        "emin": choose_metadata(args, cfg, inferred, "emin", ("model", "emin"), -5.0),
        "emax": choose_metadata(args, cfg, inferred, "emax", ("model", "emax"), 45.0),
        "num_energy_points": choose_metadata(
            args,
            cfg,
            inferred,
            "num_energy_points",
            ("model", "num_energy_points"),
            180,
        ),
        "energy_grid_mode": args.energy_grid_mode
        or inferred.get("energy_grid_mode")
        or preprocess_cfg.get("energy_grid_mode", "fixed"),
        "preprocess": False,
        "filter_multiple_absorbers": preprocess_cfg.get("filter_multiple_absorbers", False),
        "e0_filter_range": preprocess_cfg.get("e0_filter_range", None),
        "require_e0_in_grid": inferred.get(
            "require_e0_in_grid",
            preprocess_cfg.get("require_e0_in_grid", True),
        ),
        "spectrum_normalization": args.spectrum_normalization
        or inferred.get("spectrum_normalization")
        or preprocess_cfg.get("spectrum_normalization", "edge_step"),
        "spectrum_percentile": inferred.get(
            "spectrum_percentile",
            preprocess_cfg.get("spectrum_percentile", 99.0),
        ),
        "spectrum_max_after_normalization": inferred.get(
            "spectrum_max_after_normalization",
            preprocess_cfg.get("spectrum_max_after_normalization", 2.0),
        ),
        "core_level_to_id": core_level_to_id,
        "core_level": args.core_level
        if args.core_level is not None
        else preprocess_cfg.get("core_level", None),
        "core_level_key": args.core_level_key
        if args.core_level_key is not None
        else preprocess_cfg.get("core_level_key", "core_level"),
        "normalize_e0": False,
    }
    dataset = build_xanes_dataset(**kwargs)
    fixed_grid = None
    if kwargs["energy_grid_mode"] == "fixed":
        fixed_grid = torch.linspace(
            float(kwargs["emin"]),
            float(kwargs["emax"]),
            int(kwargs["num_energy_points"]),
        )
    return dataset, kwargs, fixed_grid, core_level_to_id


def e0_fractional_index(energy, relative_e0):
    energy = np.asarray(energy, dtype=float).reshape(-1)
    if energy.size < 2:
        raise ValueError("energy grid must contain at least two points")
    if not np.all(np.isfinite(energy)):
        raise ValueError("energy grid contains non-finite values")
    if np.any(np.diff(energy) <= 0.0):
        raise ValueError("energy grid must be strictly increasing")
    if not np.isfinite(relative_e0):
        return None, "missing_e0"
    if relative_e0 < energy[0] or relative_e0 > energy[-1]:
        return None, "outside_grid"
    grid_index = np.arange(energy.size, dtype=float)
    return float(np.interp(relative_e0, energy, grid_index)), None


def empty_group():
    return {
        "total": 0,
        "missing_e0": 0,
        "outside_grid": 0,
        "invalid_grid": 0,
        "indices": [],
        "nearest_indices": [],
        "relative_e0": [],
        "energy_min": [],
        "energy_max": [],
        "num_points": [],
        "z": None,
        "symbol": None,
        "core_id": None,
        "core_label": None,
    }


def group_key(z_abs, core_id, core_label, group_by):
    if group_by == "z_core":
        return f"Z={z_abs}|core={core_label}"
    return f"Z={z_abs}"


def update_group(groups, args, z_abs, core_id, core_label, energy, e0, origin):
    key = group_key(z_abs, core_id, core_label, args.group_by)
    group = groups[key]
    group["total"] += 1
    group["z"] = int(z_abs)
    group["symbol"] = element_symbol(z_abs)
    group["core_id"] = core_id
    group["core_label"] = core_label

    relative_e0 = float(e0) - float(origin) if np.isfinite(float(e0)) else float("nan")
    try:
        frac_index, reason = e0_fractional_index(energy, relative_e0)
    except ValueError:
        group["invalid_grid"] += 1
        return

    if reason == "missing_e0":
        group["missing_e0"] += 1
        return
    if reason == "outside_grid":
        group["outside_grid"] += 1
        return

    nearest = int(np.rint(frac_index))
    group["indices"].append(frac_index)
    group["nearest_indices"].append(nearest)
    group["relative_e0"].append(relative_e0)
    flat_energy = np.asarray(energy).reshape(-1)
    group["energy_min"].append(float(flat_energy[0]))
    group["energy_max"].append(float(flat_energy[-1]))
    group["num_points"].append(int(flat_energy.size))


def graph_energy(data, fixed_grid):
    energy = getattr(data, "energy", None)
    if energy is not None:
        return energy.detach().cpu().numpy().reshape(-1)
    if fixed_grid is None:
        raise ValueError("graph has no data.energy and no fixed grid was configured")
    return fixed_grid.detach().cpu().numpy().reshape(-1)


def scan_processed_dataset(dataset, fixed_grid, core_level_to_id, args):
    reverse_core = core_id_to_label_map(core_level_to_id)
    groups = defaultdict(empty_group)
    n = len(dataset)
    if args.max_samples is not None:
        n = min(n, args.max_samples)

    for idx in tqdm(range(n), desc="Auditing processed graphs", disable=args.no_progress):
        data = dataset.get(idx)
        z_abs = int(absorber_z_tensor(data).reshape(-1)[0].item())
        core_id = int(core_level_tensor(data).reshape(-1)[0].item())
        core_label = label_for_core_id(core_id, reverse_core)
        energy = graph_energy(data, fixed_grid)
        e0 = float(torch.as_tensor(data.E0).reshape(-1)[0].item())
        origin = float(torch.as_tensor(data.energy_origin_abs).reshape(-1)[0].item())
        update_group(groups, args, z_abs, core_id, core_label, energy, e0, origin)
    return groups


def raw_row_core_id(row, args, core_level_to_id):
    if args.core_level is not None:
        return core_level_id_from_label(args.core_level, core_level_to_id)
    core_key = args.core_level_key if args.core_level_key is not None else "core_level"
    return core_level_id_from_row(row, core_level_to_id, key=core_key)


def scan_raw_db(db_path, args, core_level_to_id):
    reverse_core = core_id_to_label_map(core_level_to_id)
    groups = defaultdict(empty_group)
    with connect(db_path) as db:
        rows = db.select()
        total = db.count()
        if args.max_samples is not None:
            total = min(total, args.max_samples)
        for row_idx, row in enumerate(
            tqdm(rows, total=total, desc="Auditing raw DB rows", disable=args.no_progress)
        ):
            if args.max_samples is not None and row_idx >= args.max_samples:
                break
            z_abs = absorber_z_from_row(row)
            core_id = raw_row_core_id(row, args, core_level_to_id)
            core_label = label_for_core_id(core_id, reverse_core)
            energy, _ = _clean_raw_spectrum(row.data.get("xanes"))
            e0, origin = _row_energy_metadata(row)
            update_group(groups, args, z_abs, core_id, core_label, energy, e0, origin)
    return groups


def stat(values, fn, default=float("nan")):
    if len(values) == 0:
        return default
    arr = np.asarray(values, dtype=float)
    return float(fn(arr))


def percentile(values, q):
    return stat(values, lambda arr: np.percentile(arr, q))


def mode_and_fraction(values):
    if len(values) == 0:
        return "", float("nan")
    counts = Counter(int(v) for v in values)
    mode, count = counts.most_common(1)[0]
    return str(mode), count / len(values)


def summarize_groups(groups):
    rows = []
    for key, group in groups.items():
        indices = group["indices"]
        nearest_mode, nearest_frac = mode_and_fraction(group["nearest_indices"])
        rows.append(
            {
                "group": key,
                "absorber_z": group["z"],
                "element": group["symbol"],
                "core_level": "NA" if group["core_id"] is None else group["core_id"],
                "core_label": group["core_label"] or "NA",
                "n_total": group["total"],
                "n_valid": len(indices),
                "missing_e0": group["missing_e0"],
                "outside_grid": group["outside_grid"],
                "invalid_grid": group["invalid_grid"],
                "index_mean": stat(indices, np.mean),
                "index_std": stat(indices, np.std),
                "index_min": stat(indices, np.min),
                "index_p05": percentile(indices, 5),
                "index_p50": percentile(indices, 50),
                "index_p95": percentile(indices, 95),
                "index_max": stat(indices, np.max),
                "nearest_index_mode": nearest_mode,
                "nearest_index_mode_frac": nearest_frac,
                "relative_e0_mean_eV": stat(group["relative_e0"], np.mean),
                "relative_e0_std_eV": stat(group["relative_e0"], np.std),
                "relative_e0_min_eV": stat(group["relative_e0"], np.min),
                "relative_e0_max_eV": stat(group["relative_e0"], np.max),
                "energy_min_mean_eV": stat(group["energy_min"], np.mean),
                "energy_max_mean_eV": stat(group["energy_max"], np.mean),
                "num_points_mean": stat(group["num_points"], np.mean),
                "num_points_min": stat(group["num_points"], np.min),
                "num_points_max": stat(group["num_points"], np.max),
            }
        )
    return sorted(rows, key=lambda row: (int(row["absorber_z"]), str(row["core_label"])))


def format_value(value):
    if isinstance(value, float):
        if np.isnan(value):
            return "nan"
        return f"{value:.6g}"
    return str(value)


def align_column(column, value):
    if column in {"element", "core_label"}:
        return value.ljust
    return value.rjust


def format_table(rows, columns, padding=2):
    rendered_rows = [
        {column: format_value(row[column]) for column in columns}
        for row in rows
    ]
    widths = {
        column: max([len(column)] + [len(row[column]) for row in rendered_rows])
        for column in columns
    }
    separator = " " * padding
    lines = [
        separator.join(align_column(column, column)(widths[column]) for column in columns)
    ]
    lines.extend(
        separator.join(
            align_column(column, row[column])(widths[column]) for column in columns
        )
        for row in rendered_rows
    )
    return "\n".join(lines) + "\n"


def write_table(rows, output_path=None):
    columns = [
        "element",
        "core_label",
        "n_total",
        "n_valid",
        "index_mean",
        "index_std",
        "index_min",
        "index_p05",
        "index_p50",
        "index_p95",
        "index_max",
        "relative_e0_mean_eV",
        "relative_e0_std_eV",
        "relative_e0_min_eV",
        "relative_e0_max_eV",
        "energy_min_mean_eV",
        "energy_max_mean_eV",
    ]
    text = format_table(rows, columns)
    if output_path is None:
        print(text, end="")
        return
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(text)
    print(f"Wrote E0-index audit to: {os.path.abspath(output_path)}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Processed .pt or .db cache. Defaults to data.dataset_path in --config.",
    )
    parser.add_argument("--raw-db", default=None, help="Raw ASE DB to audit before preprocessing.")
    parser.add_argument("--root", default=None, help="Dataset root for a processed cache.")
    parser.add_argument("--output", default=None, help="Optional output table path.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--group-by", choices=["z", "z_core"], default="z")
    parser.add_argument("--no-progress", action="store_true")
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
    parser.add_argument(
        "--core-level",
        default=None,
        help="Constant core-level label for raw DBs or processed caches with a fixed edge.",
    )
    parser.add_argument(
        "--core-level-key",
        default=None,
        help="ASE metadata key for raw DB core-level labels. Defaults to config or 'core_level'.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.raw_db and args.dataset_path:
        raise ValueError("Use either --raw-db or --dataset-path, not both.")

    cfg = OmegaConf.load(args.config) if args.config else None
    if args.core_level is None:
        args.core_level = get_cfg_value(cfg, ("data", "preprocessing", "core_level"), None)
    if args.core_level_key is None:
        args.core_level_key = get_cfg_value(
            cfg, ("data", "preprocessing", "core_level_key"), None
        )
    core_level_to_id = core_mapping_from_config(cfg)

    if args.raw_db:
        groups = scan_raw_db(resolve_path(args.raw_db, "."), args, core_level_to_id)
    else:
        dataset, _, fixed_grid, core_level_to_id = build_processed_dataset(args, cfg)
        groups = scan_processed_dataset(dataset, fixed_grid, core_level_to_id, args)

    write_table(summarize_groups(groups), args.output)


if __name__ == "__main__":
    main()
