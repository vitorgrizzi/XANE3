"""Audit target-scale statistics for configured train/validation splits."""
import argparse
import heapq
import os
from collections import Counter

import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from src.data.dataset import (
    absorber_z_tensor,
    align_spectrum_to_grid,
    build_xanes_dataset,
)


def resolve_path(path, root):
    path = os.path.expanduser(str(path))
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(root, path))


def load_index_file(path):
    indices = []
    with open(path, "r") as f:
        for line in f:
            text = line.strip()
            if text and not text.startswith("#"):
                indices.append(int(text))
    return indices


def resolve_processed_dataset_path(dataset_path, db_path, root):
    dataset_path = resolve_path(dataset_path, root)
    if db_path is not None:
        raise ValueError("data.preprocessing.db_path must be null when data.dataset_path is set")

    ext = os.path.splitext(dataset_path)[1].lower()
    processed_dir = os.path.dirname(dataset_path)
    if os.path.basename(processed_dir) != "processed":
        raise ValueError(f"data.dataset_path must be inside a processed/ directory: {dataset_path}")

    if ext == ".pt":
        return {
            "dataset_backend": "in_memory",
            "processed_path": dataset_path,
            "processed_file_name": os.path.basename(dataset_path),
            "root": os.path.dirname(processed_dir),
        }
    if ext == ".db":
        return {
            "dataset_backend": "on_disk",
            "processed_path": None,
            "processed_file_name": os.path.basename(dataset_path),
            "root": os.path.dirname(processed_dir),
        }
    raise ValueError(f"data.dataset_path must point to a .pt or .db cache, got {dataset_path}")


def build_dataset_from_config(cfg):
    data_cfg = cfg.data
    preprocess_cfg = data_cfg.get("preprocessing") or {}
    root = os.path.abspath(os.path.expanduser(str(data_cfg.get("root", "."))))
    db_path = (
        resolve_path(preprocess_cfg.get("db_path"), root)
        if preprocess_cfg.get("db_path")
        else None
    )
    dataset_backend = preprocess_cfg.get("backend", "on_disk")
    processed_path = None
    processed_file_name = None
    dataset_root = root

    if data_cfg.get("dataset_path"):
        info = resolve_processed_dataset_path(data_cfg.dataset_path, db_path, root)
        dataset_backend = info["dataset_backend"]
        processed_path = info["processed_path"]
        processed_file_name = info["processed_file_name"]
        dataset_root = info["root"]
        db_path = None

    kwargs = dict(
        dataset_backend=dataset_backend,
        on_disk_backend=preprocess_cfg.get("on_disk_backend", "sqlite"),
        root=dataset_root,
        db_path=db_path,
        processed_path=processed_path,
        r_max=preprocess_cfg.get("r_max", 5.0),
        emin=cfg.model.emin,
        emax=cfg.model.emax,
        num_energy_points=cfg.model.num_energy_points,
        energy_grid_mode=preprocess_cfg.get("energy_grid_mode", "fixed"),
        preprocess=False,
        filter_multiple_absorbers=preprocess_cfg.get("filter_multiple_absorbers", False),
        e0_filter_range=preprocess_cfg.get("e0_filter_range", None),
        require_e0_in_grid=preprocess_cfg.get("require_e0_in_grid", True),
        spectrum_normalization=preprocess_cfg.get("spectrum_normalization", "edge_step"),
        spectrum_percentile=preprocess_cfg.get("spectrum_percentile", 99.0),
        spectrum_max_after_normalization=preprocess_cfg.get(
            "spectrum_max_after_normalization", 2.0
        ),
        core_level_to_id=preprocess_cfg["core_level_to_id"],
        core_level=preprocess_cfg.get("core_level", None),
        core_level_key=preprocess_cfg.get("core_level_key", "core_level"),
        normalize_e0=cfg.model.get("pred_E0", False),
        pred_E0_target=cfg.model.get("pred_E0_target", "energy_origin"),
    )
    if processed_file_name is not None:
        kwargs["processed_file_name"] = processed_file_name
    return build_xanes_dataset(**kwargs), kwargs["energy_grid_mode"]


def configured_splits(cfg):
    root = os.path.abspath(os.path.expanduser(str(cfg.data.get("root", "."))))
    result = {}
    for name, key in (
        ("train", "train_indices_path"),
        ("val", "val_indices_path"),
        ("final_val", "final_val_indices_path"),
    ):
        path = cfg.data.get(key)
        if path:
            result[name] = resolve_path(path, root)
    return result


def masked_row_mean(values, mask):
    counts = mask.sum(dim=-1).clamp(min=1)
    return (values * mask.to(values.dtype)).sum(dim=-1) / counts.to(values.dtype)


def audit_split(dataset, indices, split_name, energy_grid, energy_grid_mode, max_samples=None, top_k=10):
    if max_samples is not None:
        indices = indices[:max_samples]

    top_rows = []
    row_zero_mse = []
    zero_mse_sum = 0.0
    abs_sum = 0.0
    mean_sum = 0.0
    valid_frac_sum = 0.0
    valid_points_sum = 0.0
    e_min_sum = 0.0
    e_max_sum = 0.0
    y_min = float("inf")
    y_max = float("-inf")
    z_counts = Counter()

    for idx in tqdm(indices, desc=f"Auditing {split_name}"):
        data = dataset.get(int(idx))
        y = data.y.float()
        mask = torch.ones_like(y, dtype=torch.bool)
        if energy_grid_mode == "native":
            target_y, mask = align_spectrum_to_grid(data.energy.float(), y, energy_grid)
        else:
            target_y = y

        zero_mse = masked_row_mean(target_y.pow(2), mask)
        abs_y = masked_row_mean(target_y.abs(), mask)
        mean_y = masked_row_mean(target_y, mask)
        row_mse = float(zero_mse.reshape(-1)[0].item())
        row_zero_mse.append(row_mse)
        row_y_max = float(target_y[mask].max().item())
        row_y_min = float(target_y[mask].min().item())
        z_abs = int(absorber_z_tensor(data).reshape(-1)[0].item())
        if top_k > 0:
            item = (row_mse, int(idx), z_abs, row_y_min, row_y_max)
            if len(top_rows) < top_k:
                heapq.heappush(top_rows, item)
            else:
                heapq.heappushpop(top_rows, item)

        zero_mse_sum += row_mse
        abs_sum += float(abs_y.sum().item())
        mean_sum += float(mean_y.sum().item())
        valid_frac_sum += float(mask.float().mean(dim=-1).sum().item())
        valid_points_sum += float(mask.sum(dim=-1).sum().item())
        y_min = min(y_min, row_y_min)
        y_max = max(y_max, row_y_max)
        z_counts.update([str(z_abs)])

        energy = getattr(data, "energy", None)
        if energy is not None:
            e_min_sum += float(energy.reshape(-1)[0].item())
            e_max_sum += float(energy.reshape(-1)[-1].item())

    n = max(1, len(indices))
    quantiles = torch.tensor(row_zero_mse).quantile(
        torch.tensor([0.5, 0.9, 0.99, 0.999])
    )
    return {
        "split": split_name,
        "n": len(indices),
        "zero_pred_mse": zero_mse_sum / n,
        "zero_mse_p50": float(quantiles[0].item()),
        "zero_mse_p90": float(quantiles[1].item()),
        "zero_mse_p99": float(quantiles[2].item()),
        "zero_mse_p999": float(quantiles[3].item()),
        "mean_abs_y": abs_sum / n,
        "mean_y": mean_sum / n,
        "valid_frac": valid_frac_sum / n,
        "valid_points": valid_points_sum / n,
        "energy_min": e_min_sum / n if e_min_sum else float("nan"),
        "energy_max": e_max_sum / n if e_max_sum else float("nan"),
        "y_min": y_min,
        "y_max": y_max,
        "z_counts": ",".join(f"{z}:{z_counts[z]}" for z in sorted(z_counts, key=int)),
        "top_rows": sorted(top_rows, reverse=True),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    dataset, energy_grid_mode = build_dataset_from_config(cfg)
    energy_grid = torch.linspace(cfg.model.emin, cfg.model.emax, cfg.model.num_energy_points)
    splits = configured_splits(cfg)
    if not splits:
        raise ValueError("No configured split files found in data.*_indices_path")

    print(
        "split\tn\tzero_pred_mse\tzero_mse_p50\tzero_mse_p90\t"
        "zero_mse_p99\tzero_mse_p999\tmean_abs_y\tmean_y\tvalid_frac\t"
        "valid_points\tenergy_min\tenergy_max\ty_min\ty_max\tz_counts"
    )
    for split_name, path in splits.items():
        stats = audit_split(
            dataset,
            load_index_file(path),
            split_name,
            energy_grid,
            energy_grid_mode,
            max_samples=args.max_samples,
            top_k=args.top_k,
        )
        print(
            f"{stats['split']}\t{stats['n']}\t{stats['zero_pred_mse']:.6f}\t"
            f"{stats['zero_mse_p50']:.6f}\t{stats['zero_mse_p90']:.6f}\t"
            f"{stats['zero_mse_p99']:.6f}\t{stats['zero_mse_p999']:.6f}\t"
            f"{stats['mean_abs_y']:.6f}\t{stats['mean_y']:.6f}\t"
            f"{stats['valid_frac']:.6f}\t{stats['valid_points']:.2f}\t"
            f"{stats['energy_min']:.4f}\t{stats['energy_max']:.4f}\t"
            f"{stats['y_min']:.6f}\t{stats['y_max']:.6f}\t{stats['z_counts']}"
        )
        if args.top_k > 0:
            print(f"# top_{args.top_k}_{stats['split']}: row_zero_mse\tidx\tabsorber_z\ty_min\ty_max")
            for row_mse, idx, z_abs, y_min, y_max in stats["top_rows"]:
                print(f"# {row_mse:.6f}\t{idx}\t{z_abs}\t{y_min:.6f}\t{y_max:.6f}")


if __name__ == "__main__":
    main()
