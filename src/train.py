import os
import time
import math
import hashlib
import json
import sqlite3
import struct
from contextlib import nullcontext
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.optim as optim
from torch_geometric.data import Batch, OnDiskDataset
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed
from src.model import XANES_E3GNN
from src.loss import SpectrumLoss
from src.config import load_training_config
from src.data.dataset import (
    align_spectrum_to_grid,
    absorber_z_tensor,
    build_xanes_dataset,
    core_level_tensor,
    _processed_path_fingerprint,
    normalize_pred_e0_target,
    pred_e0_target_tensor,
    processed_sidecar_path,
)
from src.data.core_levels import core_level_num_classes, normalize_core_level_mapping
from src.visualization import generate_validation_plots

def normalize_mixed_precision(value):
    """Return an Accelerate-compatible mixed precision mode."""
    if value is None:
        return "no"

    mode = str(value).lower()
    aliases = {"none": "no", "false": "no", "off": "no", "0": "no"}
    mode = aliases.get(mode, mode)
    valid_modes = {"no", "fp16", "bf16"}
    if mode not in valid_modes:
        raise ValueError(
            f"training.mixed_precision must be one of {sorted(valid_modes)}, got {value!r}"
        )
    return mode


def configure_torch_backends(allow_tf32):
    """Apply process-wide CUDA backend flags controlled by the training config."""
    allow_tf32 = bool(allow_tf32)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = allow_tf32


def resolve_core_level_config(model_cfg, preprocess_cfg):
    """Resolve and validate the model/data core-level contract."""
    core_level_to_id = normalize_core_level_mapping(preprocess_cfg["core_level_to_id"])
    num_core_levels = int(model_cfg["num_core_levels"] or 0)
    if core_level_to_id is None:
        raise ValueError(
            "data.preprocessing.core_level_to_id is required so processed graphs "
            "and checkpoints can interpret core_level ids."
        )

    required_classes = core_level_num_classes(core_level_to_id)
    if num_core_levels == 0:
        num_core_levels = required_classes
    elif num_core_levels < required_classes:
        raise ValueError(
            "model.num_core_levels is smaller than the configured core_level_to_id "
            f"mapping requires ({num_core_levels} < {required_classes})."
        )
    return core_level_to_id, num_core_levels
    return allow_tf32


def get_gpu_memory():
    if torch.cuda.is_available():
        # returns memory in GB
        return torch.cuda.max_memory_allocated() / 1024**3
    return 0


def energy_grid_mode_from_data_config(data_config):
    if data_config is None or "energy_grid_mode" not in data_config:
        raise ValueError("flat data_config.energy_grid_mode is required for training")
    energy_grid_mode = data_config["energy_grid_mode"]
    energy_grid_mode = str(energy_grid_mode)
    if energy_grid_mode not in {"fixed", "native"}:
        raise ValueError(
            "data_config.energy_grid_mode must be 'fixed' or "
            f"'native', got {energy_grid_mode!r}"
        )
    return energy_grid_mode


def spectrum_targets_for_loss(
    model,
    data,
    loss_energy_grid,
    accelerator=None,
    energy_grid_mode="fixed",
):
    """
    Build targets for the active readout mode.

    Native-grid training predicts on the model/global energy grid. Interpolate
    each native target onto that grid and return a mask so bins outside the
    sample's real support are ignored.
    """
    if energy_grid_mode != "native":
        return data.y, None

    native_energy = data.energy
    target_y, target_mask = align_spectrum_to_grid(
        native_energy.to(device=data.y.device, dtype=data.y.dtype),
        data.y,
        loss_energy_grid.to(device=data.y.device, dtype=data.y.dtype),
    )
    return target_y, target_mask


CACHE_WAIT_SECONDS = 2.0
ENERGY_SUPPORT_CACHE_VERSION = 1


def _atomic_torch_save(payload, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _load_energy_support_cache(cache_path, metadata):
    if not cache_path or not os.path.exists(cache_path):
        return None
    try:
        payload = torch.load(cache_path, map_location="cpu")
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("metadata") != metadata:
        return None
    counts = payload.get("energy_support_count_by_z_core")
    if not isinstance(counts, torch.Tensor):
        return None
    return counts


def _index_sequence_digest(indices):
    digest = hashlib.sha1()
    count = 0
    for idx in indices:
        digest.update(int(idx).to_bytes(8, byteorder="little", signed=True))
        count += 1
    return {"count": count, "sha1": digest.hexdigest()}


def _train_indices_metadata(train_dataset):
    indices = getattr(train_dataset, "indices", None)
    if indices is None:
        return {"kind": "full", "count": len(train_dataset)}
    return {"kind": "subset", **_index_sequence_digest(indices)}


def _energy_grid_metadata(energy_grid):
    grid = torch.as_tensor(energy_grid, dtype=torch.float).detach().cpu().contiguous().view(-1)
    digest = hashlib.sha1(grid.numpy().tobytes()).hexdigest()
    return {
        "num_points": int(grid.numel()),
        "first": float(grid[0].item()) if grid.numel() else None,
        "last": float(grid[-1].item()) if grid.numel() else None,
        "sha1": digest,
    }


def _energy_support_cache_metadata(
    dataset,
    train_dataset,
    energy_grid,
    energy_grid_mode,
    max_z,
    num_core_levels,
):
    source_path = getattr(dataset, "processed_cache_path", None)
    metadata = {
        "version": ENERGY_SUPPORT_CACHE_VERSION,
        "dataset_len": len(dataset),
        "train_indices": _train_indices_metadata(train_dataset),
        "energy_grid_mode": str(energy_grid_mode),
        "energy_grid": _energy_grid_metadata(energy_grid),
        "max_z": int(max_z),
        "num_core_levels": int(num_core_levels),
    }
    if source_path and os.path.exists(source_path):
        metadata["source"] = _processed_path_fingerprint(source_path)
    return metadata


def _energy_support_cache_path(dataset, metadata):
    source_path = getattr(dataset, "processed_cache_path", None)
    if not source_path:
        return None
    key = hashlib.sha1(json.dumps(metadata, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return processed_sidecar_path(source_path, f"energy_support_{key}")


def _wait_for_energy_support_cache(cache_path, metadata, accelerator=None):
    if accelerator is not None and accelerator.is_main_process:
        return None
    while True:
        counts = _load_energy_support_cache(cache_path, metadata)
        if counts is not None:
            return counts
        time.sleep(CACHE_WAIT_SECONDS)


def _subset_base_and_indices(dataset):
    indices = None
    current = dataset
    while isinstance(current, torch.utils.data.Subset):
        subset_indices = [int(idx) for idx in current.indices]
        if indices is None:
            indices = subset_indices
        else:
            indices = [subset_indices[int(idx)] for idx in indices]
        current = current.dataset
    return current, indices


def _sqlite_int64_blob_scalar(value):
    if value is None:
        raise ValueError("missing SQLite tensor blob")
    return struct.unpack_from("<q", value)[0]


def _sqlite_float32_blob_bounds(value):
    if value is None:
        raise ValueError("missing SQLite energy tensor blob")
    if len(value) < 8:
        raise ValueError("native energy tensor blob has fewer than two float32 values")
    first = struct.unpack_from("<f", value, 0)[0]
    last = struct.unpack_from("<f", value, len(value) - 4)[0]
    return first, last


def _sqlite_support_layout(dataset, require_energy=False):
    if not isinstance(dataset, OnDiskDataset) or getattr(dataset, "backend", None) != "sqlite":
        raise ValueError("energy-support counts require a SQLite-backed OnDiskDataset")

    processed_paths = getattr(dataset, "processed_paths", None)
    db_path = processed_paths[0] if processed_paths else None
    if not db_path or not os.path.exists(db_path):
        raise ValueError("energy-support counts require an existing processed SQLite cache")

    schema = getattr(dataset, "schema", None)
    if not isinstance(schema, dict):
        raise ValueError("processed SQLite dataset is missing a schema")
    required = {"absorber_z", "core_level"}
    if require_energy:
        required.add("energy")
    missing = sorted(required - set(schema))
    if missing:
        raise ValueError(
            "processed SQLite dataset is missing required energy-support columns: "
            + ", ".join(missing)
        )

    layout = {
        "db_path": db_path,
        "table": dataset.__class__.__name__,
        "absorber_z": "COL_absorber_z",
        "core_level": "COL_core_level",
    }
    if require_energy:
        layout["energy"] = "COL_energy"
    return layout


def _validate_energy_support_pair(counts, z_abs, core_level, graph_idx=None):
    graph_label = "" if graph_idx is None else f" {graph_idx}"
    if z_abs < 0 or z_abs >= counts.size(0):
        raise ValueError(
            f"training graph{graph_label} absorber Z={z_abs} exceeds "
            f"model.max_z={counts.size(0) - 1}"
        )
    if core_level < 0 or core_level >= counts.size(1):
        raise ValueError(
            f"training graph{graph_label} core_level={core_level} exceeds "
            f"model.num_core_levels={counts.size(1)}"
        )


def _populate_energy_support_indices(connection, indices):
    join_table = "energy_support_indices"
    connection.execute(f"CREATE TEMP TABLE {join_table} (id INTEGER NOT NULL)")
    connection.executemany(
        f"INSERT INTO {join_table} (id) VALUES (?)",
        ((int(idx),) for idx in indices),
    )
    return join_table


def _compute_fixed_energy_support_from_sqlite(
    dataset,
    counts,
):
    base_dataset, indices = _subset_base_and_indices(dataset)
    layout = _sqlite_support_layout(base_dataset)

    db_path = layout["db_path"]
    table = layout["table"]
    z_col = layout["absorber_z"]
    core_col = layout["core_level"]
    total_count = 0

    with sqlite3.connect(db_path) as connection:
        if indices is None:
            query = (
                f"SELECT {z_col}, {core_col}, COUNT(*) FROM {table} "
                f"GROUP BY {z_col}, {core_col}"
            )
            cursor = connection.execute(query)
        else:
            join_table = _populate_energy_support_indices(connection, indices)
            query = (
                f"SELECT data.{z_col}, data.{core_col}, COUNT(*) "
                f"FROM {table} AS data "
                f"INNER JOIN {join_table} AS wanted ON data.id = wanted.id "
                f"GROUP BY data.{z_col}, data.{core_col}"
            )
            cursor = connection.execute(query)

        for z_blob, core_blob, count in cursor:
            z_abs = int(_sqlite_int64_blob_scalar(z_blob))
            core_level = int(_sqlite_int64_blob_scalar(core_blob))
            count = int(count)
            total_count += count
            _validate_energy_support_pair(counts, z_abs, core_level)
            counts[z_abs, core_level] += count

    expected_count = len(dataset)
    if total_count != expected_count:
        raise ValueError(
            "SQLite energy-support count did not cover the requested split: "
            f"counted={total_count}, expected={expected_count}"
        )
    return counts


def _compute_native_energy_support_from_sqlite(
    dataset,
    counts,
    energy_grid,
    show_progress=False,
):
    base_dataset, indices = _subset_base_and_indices(dataset)
    layout = _sqlite_support_layout(base_dataset, require_energy=True)

    db_path = layout["db_path"]
    table = layout["table"]
    z_col = layout["absorber_z"]
    core_col = layout["core_level"]
    energy_col = layout["energy"]
    expected_count = len(dataset)
    total_count = 0

    with sqlite3.connect(db_path) as connection:
        if indices is None:
            query = (
                f"SELECT id, {z_col}, {core_col}, {energy_col} "
                f"FROM {table} ORDER BY id"
            )
            cursor = connection.execute(query)
        else:
            join_table = _populate_energy_support_indices(connection, indices)
            query = (
                f"SELECT data.id, data.{z_col}, data.{core_col}, data.{energy_col} "
                f"FROM {table} AS data "
                f"INNER JOIN {join_table} AS wanted ON data.id = wanted.id "
                f"ORDER BY data.id"
            )
            cursor = connection.execute(query)

        progress = tqdm(
            total=expected_count,
            desc="Computing energy support",
            unit="graph",
            leave=True,
            disable=not show_progress,
        )
        try:
            rows = cursor.fetchmany(10000)
            while rows:
                for graph_idx, z_blob, core_blob, energy_blob in rows:
                    z_abs = int(_sqlite_int64_blob_scalar(z_blob))
                    core_level = int(_sqlite_int64_blob_scalar(core_blob))
                    _validate_energy_support_pair(counts, z_abs, core_level, graph_idx)

                    native_start, native_end = _sqlite_float32_blob_bounds(energy_blob)
                    valid = (energy_grid >= native_start) & (energy_grid <= native_end)
                    if not torch.any(valid):
                        raise ValueError(
                            f"training graph {graph_idx} has no overlap with the model energy grid "
                            f"[{float(energy_grid[0]):.3f}, {float(energy_grid[-1]):.3f}]"
                        )
                    counts[z_abs, core_level] += valid.to(dtype=torch.long)

                total_count += len(rows)
                progress.update(len(rows))
                rows = cursor.fetchmany(10000)
        finally:
            progress.close()

    if total_count != expected_count:
        raise ValueError(
            "SQLite energy-support count did not cover the requested split: "
            f"counted={total_count}, expected={expected_count}"
        )
    return counts


def compute_energy_support_count_by_z_core(
    dataset,
    energy_grid,
    energy_grid_mode,
    max_z,
    num_core_levels,
    show_progress=False,
):
    """
    Count which global energy bins are supervised in the training split.

    The resulting tensor has shape [Z, core_level, energy_bin]. Fixed-grid
    graphs support every bin by construction; native-grid graphs support only
    bins inside their stored per-sample energy interval.
    """
    energy_grid_mode = str(energy_grid_mode)
    if energy_grid_mode not in {"fixed", "native"}:
        raise ValueError(
            "energy_grid_mode must be 'fixed' or 'native', "
            f"got {energy_grid_mode!r}"
        )

    energy_grid = torch.as_tensor(energy_grid, dtype=torch.float).detach().cpu().view(-1)
    if energy_grid.numel() < 2:
        raise ValueError("energy support grid must contain at least two points")

    counts = torch.zeros(
        int(max_z) + 1,
        max(1, int(num_core_levels or 0)),
        energy_grid.numel(),
        dtype=torch.long,
    )

    if energy_grid_mode == "fixed":
        return _compute_fixed_energy_support_from_sqlite(
            dataset,
            counts,
        )
    return _compute_native_energy_support_from_sqlite(
        dataset,
        counts,
        energy_grid,
        show_progress=show_progress,
    )


def copy_energy_support_to_model(
    model,
    dataset,
    train_dataset,
    energy_grid,
    energy_grid_mode,
    accelerator=None,
):
    metadata = _energy_support_cache_metadata(
        dataset,
        train_dataset,
        energy_grid,
        energy_grid_mode,
        model.max_z,
        model.num_core_levels,
    )
    cache_path = _energy_support_cache_path(dataset, metadata)
    counts = _load_energy_support_cache(cache_path, metadata)
    if counts is not None:
        if accelerator is None or accelerator.is_main_process:
            print(f"Loaded cached energy-support counts: {cache_path}", flush=True)
    elif cache_path and accelerator is not None and not accelerator.is_main_process:
        counts = _wait_for_energy_support_cache(cache_path, metadata, accelerator=accelerator)
    if counts is None:
        if accelerator is None or accelerator.is_main_process:
            print(f"Computing energy-support counts: {cache_path or '<disabled>'}", flush=True)
        counts = compute_energy_support_count_by_z_core(
            train_dataset,
            energy_grid,
            energy_grid_mode,
            model.max_z,
            model.num_core_levels,
            show_progress=accelerator is None or accelerator.is_main_process,
        )
        if cache_path:
            _atomic_torch_save(
                {
                    "metadata": metadata,
                    "energy_support_count_by_z_core": counts.detach().cpu(),
                },
                cache_path,
            )
            if accelerator is None or accelerator.is_main_process:
                print(f"Wrote energy-support counts: {cache_path}", flush=True)
    if accelerator is not None:
        accelerator.wait_for_everyone()
    if counts.shape != model.energy_support_count_by_z_core.shape:
        raise ValueError(
            "training energy-support counts do not match the model table shape. "
            f"computed={tuple(counts.shape)}, model={tuple(model.energy_support_count_by_z_core.shape)}"
        )
    model.energy_support_count_by_z_core.copy_(
        counts.to(device=model.energy_support_count_by_z_core.device)
    )


def load_index_file(path):
    """Read one integer graph index per line, with blank/comment lines ignored."""
    indices = []
    seen = set()
    with open(path, "r") as f:
        for line_number, line in enumerate(f, start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            try:
                index = int(text)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number} is not an integer index: {text!r}") from exc
            if index in seen:
                raise ValueError(f"{path}:{line_number} repeats index {index}")
            seen.add(index)
            indices.append(index)
    if not indices:
        raise ValueError(f"{path} did not contain any graph indices")
    return indices


def subset_from_index_file(dataset, path, split_name):
    indices = load_index_file(path)
    n_dataset = len(dataset)
    bad = [idx for idx in indices if idx < 0 or idx >= n_dataset]
    if bad:
        raise ValueError(
            f"{split_name} index file {path} contains indices outside "
            f"[0, {n_dataset - 1}], first bad index: {bad[0]}"
        )
    return torch.utils.data.Subset(dataset, indices)


def build_train_validation_splits(dataset, data_config):
    train_indices_path = data_config.get("train_indices_path")
    val_indices_path = data_config.get("val_indices_path")
    final_val_indices_path = data_config.get("final_val_indices_path")

    if bool(train_indices_path) != bool(val_indices_path):
        raise ValueError(
            "Set both data.train_indices_path and data.val_indices_path, "
            "or leave both null to use the fallback random split."
        )

    final_val_dataset = None
    if train_indices_path and val_indices_path:
        train_dataset = subset_from_index_file(dataset, train_indices_path, "train")
        val_dataset = subset_from_index_file(dataset, val_indices_path, "validation")
    else:
        val_fraction = float(data_config.get("val_fraction", 0.2))
        if not (0.0 < val_fraction < 1.0):
            raise ValueError(f"data.val_fraction must be between 0 and 1, got {val_fraction}")
        n_total = len(dataset)
        n_val = max(1, int(round(n_total * val_fraction)))
        n_train = n_total - n_val
        if n_train <= 0:
            raise ValueError("dataset is too small for the requested validation fraction")
        split_seed = int(data_config.get("split_seed", 42))
        generator = torch.Generator().manual_seed(split_seed)
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [n_train, n_val], generator=generator
        )

    if final_val_indices_path:
        final_val_dataset = subset_from_index_file(dataset, final_val_indices_path, "final validation")

    return train_dataset, val_dataset, final_val_dataset


def resolve_split_paths(data_config):
    root_path = hydra.utils.to_absolute_path(data_config.get("root", "."))
    resolved = OmegaConf.to_container(data_config, resolve=True)
    for key in ("train_indices_path", "val_indices_path", "final_val_indices_path"):
        if resolved.get(key):
            resolved[key] = resolve_data_path(resolved[key], root_path)
    return resolved


def resolve_data_path(path, root_path):
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(root_path, path))


def resolve_processed_dataset_path(dataset_path, db_path, root_path):
    dataset_path = resolve_data_path(dataset_path, root_path)
    if db_path is not None:
        raise ValueError(
            "data.preprocessing.db_path is for the raw ASE database and must be null when "
            "data.dataset_path points directly to a processed graph cache."
        )
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Processed graph cache not found: {dataset_path}")

    extension = os.path.splitext(dataset_path)[1].lower()
    if extension == ".pt":
        processed_dir = os.path.dirname(dataset_path)
        if os.path.basename(processed_dir) != "processed":
            raise ValueError(
                "In-memory data.dataset_path must point to a file inside the dataset "
                f"processed/ directory, got: {dataset_path}"
            )
        return {
            "dataset_backend": "in_memory",
            "processed_path": dataset_path,
            "root": os.path.dirname(processed_dir),
            "processed_file_name": os.path.basename(dataset_path),
        }
    if extension != ".db":
        raise ValueError(
            "data.dataset_path must point to either an in-memory .pt cache "
            f"or an on-disk .db cache, got: {dataset_path}"
        )

    processed_dir = os.path.dirname(dataset_path)
    if os.path.basename(processed_dir) != "processed":
        raise ValueError(
            "On-disk data.dataset_path must point to a file inside the dataset "
            f"processed/ directory, got: {dataset_path}"
        )

    return {
        "dataset_backend": "on_disk",
        "processed_path": None,
        "root": os.path.dirname(processed_dir),
        "processed_file_name": os.path.basename(dataset_path),
    }


def create_next_run_dir(root_path):
    runs_root = os.path.join(root_path, "runs")
    os.makedirs(runs_root, exist_ok=True)

    existing_run_numbers = []
    for entry in os.scandir(runs_root):
        suffix = entry.name[3:] if entry.is_dir() and entry.name.startswith("run") else ""
        if suffix.isdigit():
            existing_run_numbers.append(int(suffix))

    run_number = max(existing_run_numbers, default=0) + 1
    while True:
        candidate = os.path.join(runs_root, f"run{run_number}")
        try:
            os.makedirs(candidate)
            return os.path.abspath(candidate)
        except FileExistsError:
            run_number += 1


def broadcast_object(value, accelerator):
    if accelerator.num_processes <= 1:
        return value
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        raise RuntimeError("Distributed training is active, but torch.distributed is not initialized.")

    values = [value]
    torch.distributed.broadcast_object_list(values, src=0)
    return values[0]


def prepare_run_dir(root_path, accelerator, configured_run_dir=None):
    requested_run_dir = configured_run_dir or os.environ.get("E3GNN_RUN_DIR")
    if accelerator.is_main_process:
        if requested_run_dir:
            run_dir = os.path.abspath(os.path.expanduser(requested_run_dir))
            os.makedirs(run_dir, exist_ok=True)
        else:
            run_dir = create_next_run_dir(root_path)
    else:
        run_dir = None
    run_dir = broadcast_object(run_dir, accelerator)
    accelerator.wait_for_everyone()
    return run_dir


def resolve_run_artifact_path(path, run_dir):
    if path is None:
        return None
    path = os.path.expanduser(str(path))
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(run_dir, path))


def ensure_parent_dir(path):
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_run_config_snapshot(cfg, run_dir):
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved["runtime"] = {"run_dir": run_dir}
    output_path = os.path.join(run_dir, "config.yaml")
    with open(output_path, "w") as f:
        f.write(OmegaConf.to_yaml(OmegaConf.create(resolved)))
    return output_path


def e0_mae_ev(model, pred_e0, true_e0, data, accelerator):
    if pred_e0 is None or true_e0 is None:
        return torch.zeros((), device=accelerator.device)

    unwrapped_model = accelerator.unwrap_model(model)
    target_label = unwrapped_model.pred_E0_target
    z_abs = absorber_z_tensor(data).to(device=pred_e0.device)
    core_level = core_level_tensor(data).to(device=pred_e0.device)
    e0_mean = unwrapped_model.e0_mean_by_z_core.to(device=pred_e0.device, dtype=pred_e0.dtype)
    e0_std = unwrapped_model.e0_std_by_z_core.to(device=pred_e0.device, dtype=pred_e0.dtype)
    e0_count = unwrapped_model.e0_count_by_z_core.to(device=pred_e0.device)
    if torch.any(e0_count[z_abs, core_level] == 0):
        missing = torch.stack([z_abs, core_level], dim=1)[
            e0_count[z_abs, core_level] == 0
        ].detach().cpu().unique(dim=0).tolist()
        raise ValueError(
            f"missing {target_label} normalization statistics for Z/core pairs: {missing}"
        )

    e0_mean = e0_mean[z_abs, core_level].view(-1, 1)
    e0_std = e0_std[z_abs, core_level].view(-1, 1)
    pred_e0_ev = pred_e0 * e0_std + e0_mean
    true_e0_ev = true_e0 * e0_std + e0_mean
    return torch.mean(torch.abs(pred_e0_ev - true_e0_ev))


def model_pred_e0_target(model, accelerator):
    unwrapped_model = accelerator.unwrap_model(model)
    return normalize_pred_e0_target(unwrapped_model.pred_E0_target)


def load_model_weights(model, state_dict):
    """Load only current-schema checkpoints."""
    model.load_state_dict(state_dict, strict=True)
    expected = 0 if model.pred_E0_target == "E0" else 1
    actual = int(model.pred_E0_target_id.item())
    if actual != expected:
        raise RuntimeError(
            "checkpoint scalar target does not match model.pred_E0_target: "
            f"state_id={actual}, config={model.pred_E0_target!r}"
        )


def normalize_checkpoint_load_mode(value):
    if value is None:
        return "resume"
    mode = str(value).lower()
    aliases = {
        "fine_tune": "finetune",
        "fine-tune": "finetune",
        "init": "finetune",
        "initialize": "finetune",
        "initialise": "finetune",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"finetune", "resume"}:
        raise ValueError(
            "training.load_mode must be 'finetune' or 'resume', "
            f"got {value!r}"
        )
    return mode


def normalize_trainable_modules(value):
    if value is None:
        return ["readout_moe"]
    if isinstance(value, str):
        modules = [part.strip() for part in value.split(",")]
    else:
        modules = [str(part).strip() for part in value]
    modules = [module for module in modules if module]
    if not modules:
        raise ValueError("training.trainable_modules must name at least one module")
    return modules


def capture_runtime_buffers(model):
    """Keep dataset-derived buffers when initializing from a pretrained checkpoint."""
    buffer_names = (
        "spectrum_scale_by_z_core",
        "spectrum_scale_count_by_z_core",
        "energy_support_count_by_z_core",
        "e0_mean_by_z_core",
        "e0_std_by_z_core",
        "e0_count_by_z_core",
    )
    return {
        name: getattr(model, name).detach().clone()
        for name in buffer_names
        if hasattr(model, name)
    }


def restore_runtime_buffers(model, buffer_state):
    for name, value in buffer_state.items():
        target = getattr(model, name)
        if target.shape != value.shape:
            raise ValueError(
                f"runtime buffer {name} shape changed during checkpoint load: "
                f"checkpoint={tuple(target.shape)}, current={tuple(value.shape)}"
            )
        target.copy_(value.to(device=target.device, dtype=target.dtype))


def set_finetune_trainable_modules(model, module_names):
    module_names = normalize_trainable_modules(module_names)
    train_all = any(module in {"*", "all"} for module in module_names)

    for _, param in model.named_parameters():
        param.requires_grad_(False)

    matched_counts = {module: 0 for module in module_names if module not in {"*", "all"}}
    for name, param in model.named_parameters():
        if train_all:
            param.requires_grad_(True)
            continue
        for module in matched_counts:
            if name == module or name.startswith(module + "."):
                param.requires_grad_(True)
                matched_counts[module] += param.numel()
                break

    missing = [module for module, count in matched_counts.items() if count == 0]
    if missing:
        raise ValueError(
            "training.trainable_modules did not match any parameters: "
            f"{missing}"
        )

    return module_names


def trainable_parameters(model):
    return [param for param in model.parameters() if param.requires_grad]


def normalize_ema_config(value):
    cfg = dict(value or {})
    enabled = bool(cfg.get("enabled", False))
    decay = float(cfg.get("decay", 0.999))
    if not 0.0 < decay < 1.0:
        raise ValueError(f"training.ema.decay must be between 0 and 1, got {decay}")

    start_step = cfg.get("start_step")
    if start_step is not None:
        start_step = int(start_step)
        if start_step < 0:
            raise ValueError(
                f"training.ema.start_step must be >= 0 when set, got {start_step}"
            )

    return {
        "enabled": enabled,
        "decay": decay,
        "start_step": start_step,
        "validate": bool(cfg.get("validate", True)),
    }


def resolve_ema_start_step(ema_config, training_config, steps_per_epoch, step_based):
    if ema_config["start_step"] is not None:
        return ema_config["start_step"]
    if not training_config.get("use_loss_annealing", False):
        return 0
    if step_based:
        warmup_steps, fade_steps = resolve_step_annealing_config(
            training_config, steps_per_epoch
        )
        return warmup_steps + fade_steps
    warmup_epochs = int(training_config.get("warmup_epochs", 0))
    fade_epochs = int(training_config.get("fade_epochs", 1))
    return (warmup_epochs + fade_epochs) * steps_per_epoch


def clone_state_dict(state_dict):
    return {
        key: value.detach().clone() if torch.is_tensor(value) else value
        for key, value in state_dict.items()
    }


class ModelEMA:
    def __init__(self, decay, start_step=0):
        self.decay = float(decay)
        self.start_step = int(start_step)
        self.shadow = {}
        self.num_updates = 0

    @staticmethod
    def tracked_parameters(model):
        for name, param in model.named_parameters():
            if torch.is_floating_point(param):
                yield name, param

    def is_ready(self):
        return bool(self.shadow)

    @torch.no_grad()
    def update(self, model, global_step):
        if global_step < self.start_step:
            return False

        if not self.shadow:
            self.shadow = {
                name: param.detach().clone()
                for name, param in self.tracked_parameters(model)
            }
        else:
            for name, param in self.tracked_parameters(model):
                if name not in self.shadow:
                    raise KeyError(f"EMA state is missing parameter {name!r}")
                self.shadow[name].mul_(self.decay).add_(
                    param.detach(), alpha=1.0 - self.decay
                )
        self.num_updates += 1
        return True

    @torch.no_grad()
    def apply_to(self, model):
        if not self.shadow:
            raise RuntimeError("EMA weights are not initialized yet")

        backup = {}
        for name, param in self.tracked_parameters(model):
            if name not in self.shadow:
                raise KeyError(f"EMA state is missing parameter {name!r}")
            backup[name] = param.detach().clone()
            param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        return backup

    @torch.no_grad()
    def restore(self, model, backup):
        params = dict(self.tracked_parameters(model))
        for name, value in backup.items():
            params[name].copy_(value)

    def state_dict(self):
        return {
            "shadow": {
                name: value.detach().cpu().clone()
                for name, value in self.shadow.items()
            },
            "decay": self.decay,
            "start_step": self.start_step,
            "num_updates": self.num_updates,
        }

    def load_state_dict(self, state_dict, model):
        shadow = state_dict.get("shadow")
        if shadow is None:
            raise ValueError("EMA checkpoint state is missing the shadow weights")

        params = dict(self.tracked_parameters(model))
        if not shadow:
            self.shadow = {}
            self.num_updates = int(state_dict.get("num_updates", 0))
            return

        missing = [name for name in params if name not in shadow]
        unexpected = [name for name in shadow if name not in params]
        if missing or unexpected:
            raise ValueError(
                "EMA checkpoint state does not match model parameters: "
                f"missing={missing}, unexpected={unexpected}"
            )

        self.shadow = {
            name: shadow[name].detach().to(device=param.device, dtype=param.dtype).clone()
            for name, param in params.items()
        }
        self.num_updates = int(state_dict.get("num_updates", 0))


def selected_checkpoint_state_dict(model, accelerator, ema, checkpoint_model):
    if checkpoint_model == "raw":
        return clone_state_dict(accelerator.get_state_dict(model))
    if checkpoint_model != "ema":
        raise ValueError(f"unknown checkpoint_model {checkpoint_model!r}")

    unwrapped_model = accelerator.unwrap_model(model)
    backup = ema.apply_to(unwrapped_model)
    try:
        return clone_state_dict(accelerator.get_state_dict(model))
    finally:
        ema.restore(unwrapped_model, backup)


def validate_selected_model(
    model,
    loader,
    criterion,
    device,
    energy_grid,
    accelerator,
    data_config,
    ema=None,
    use_ema=False,
):
    checkpoint_model = "raw"
    backup = None
    unwrapped_model = accelerator.unwrap_model(model)
    if ema is not None and use_ema and ema.is_ready():
        backup = ema.apply_to(unwrapped_model)
        checkpoint_model = "ema"

    try:
        metrics = validate(
            model,
            loader,
            criterion,
            device,
            energy_grid,
            accelerator,
            data_config=data_config,
        )
    finally:
        if backup is not None:
            ema.restore(unwrapped_model, backup)
    return metrics, checkpoint_model


def copy_spectrum_scales_to_model(model, dataset):
    """Copy per-(absorber Z, core level) spectrum scales into model buffers."""
    model.spectrum_scale_by_z_core.fill_(1.0)
    model.spectrum_scale_count_by_z_core.zero_()
    if model.spectrum_normalization != "per_element":
        return

    stat_shape = dataset.spectrum_scale_by_z_core.shape
    if (
        stat_shape[0] > model.spectrum_scale_by_z_core.shape[0]
        or stat_shape[1] > model.spectrum_scale_by_z_core.shape[1]
    ):
        raise ValueError(
            "spectrum scale statistics exceed the model table shape. "
            f"dataset={tuple(stat_shape)}, model={tuple(model.spectrum_scale_by_z_core.shape)}"
        )
    z_slice = slice(0, stat_shape[0])
    core_slice = slice(0, stat_shape[1])
    model.spectrum_scale_by_z_core[z_slice, core_slice].copy_(dataset.spectrum_scale_by_z_core)
    model.spectrum_scale_count_by_z_core[z_slice, core_slice].copy_(dataset.spectrum_scale_count_by_z_core)


def validate(model, loader, criterion, device, energy_grid, accelerator, data_config):
    model.eval()
    energy_grid_mode = energy_grid_mode_from_data_config(data_config)
    total_loss = 0.0
    total_mse = 0.0
    total_grad = 0.0
    total_lap = 0.0
    total_grad_mse = 0.0
    total_lap_mse = 0.0
    total_e0 = 0.0
    total_e0_mae_ev = 0.0
    total_graphs = 0
    # No need to compute gradients for validation
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            batch_energy_grid = energy_grid
            spectra_pred, e0_pred = model(data, batch_energy_grid, return_spectra=True)
            target_y, target_mask = spectrum_targets_for_loss(
                model,
                data,
                batch_energy_grid,
                accelerator,
                energy_grid_mode=energy_grid_mode,
            )
            true_e0 = pred_e0_target_tensor(data, model_pred_e0_target(model, accelerator))
            loss, mse, grad_loss, lap_loss, e0_loss = criterion(
                spectra_pred,
                target_y,
                batch_energy_grid,
                e0_pred,
                true_e0,
                target_mask=target_mask,
            )
            grad_mse, lap_mse = criterion.derivative_metrics(
                spectra_pred,
                target_y,
                batch_energy_grid,
                target_mask=target_mask,
            )
            e0_mae = e0_mae_ev(model, e0_pred, true_e0, data, accelerator)
            n_graphs = data.num_graphs
            total_loss += loss.item() * n_graphs
            total_mse += mse.item() * n_graphs
            total_grad += grad_loss.item() * n_graphs
            total_lap += lap_loss.item() * n_graphs
            total_grad_mse += grad_mse.item() * n_graphs
            total_lap_mse += lap_mse.item() * n_graphs
            total_e0 += (e0_loss.item() if isinstance(e0_loss, torch.Tensor) else e0_loss) * n_graphs
            total_e0_mae_ev += e0_mae.item() * n_graphs
            total_graphs += n_graphs

    metrics = torch.tensor(
        [
            total_loss,
            total_mse,
            total_grad,
            total_lap,
            total_grad_mse,
            total_lap_mse,
            total_e0,
            total_e0_mae_ev,
            total_graphs,
        ],
        device=device,
    )
    metrics = accelerator.reduce(metrics, reduction="sum")
    
    n = metrics[8].item()
    if n == 0: n = 1
    return (
        metrics[0].item() / n,
        metrics[1].item() / n,
        metrics[2].item() / n,
        metrics[3].item() / n,
        metrics[4].item() / n,
        metrics[5].item() / n,
        metrics[6].item() / n,
        metrics[7].item() / n,
    )


def format_metric_line(label, metrics):
    if len(metrics) == 8:
        loss, mse, grad, lap, grad_mse, lap_mse, e0, e0_mae_ev_value = metrics
        derivative_text = (
            f"grad={grad:.6f}, lap={lap:.6f}, "
            f"grad_mse={grad_mse:.6f}, lap_mse={lap_mse:.6f}, "
        )
    else:
        loss, mse, grad, lap, e0, e0_mae_ev_value = metrics
        derivative_text = f"grad={grad:.6f}, lap={lap:.6f}, "
    return (
        f"{label}: loss={loss:.6f}, mse={mse:.6f}, "
        f"{derivative_text}e0_loss={e0:.6f}, "
        f"e0_mae_ev={e0_mae_ev_value:.4f}"
    )


def parse_optional_positive_int(value, name):
    if value is None:
        return None
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer when set, got {value}")
    return value


def parse_optional_nonnegative_int(value, name):
    if value is None:
        return None
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0 when set, got {value}")
    return value


def require_config_keys(config, name, keys):
    missing = [key for key in keys if key not in config]
    if missing:
        raise ValueError(f"{name} is missing required keys: {missing}")


def resolve_step_annealing_config(config, steps_per_epoch):
    warmup_steps = config.get("warmup_steps")
    fade_steps = config.get("fade_steps")
    if warmup_steps is None:
        warmup_steps = int(config.get("warmup_epochs", 0)) * steps_per_epoch
    else:
        warmup_steps = int(warmup_steps)
    if fade_steps is None:
        fade_steps = int(config.get("fade_epochs", 1)) * steps_per_epoch
    else:
        fade_steps = int(fade_steps)
    if warmup_steps < 0:
        raise ValueError(f"training.warmup_steps must be >= 0, got {warmup_steps}")
    if fade_steps < 0:
        raise ValueError(f"training.fade_steps must be >= 0, got {fade_steps}")
    return warmup_steps, fade_steps


def resolve_derivative_reference_de(training_config):
    reference_de = training_config.get("derivative_reference_de")
    if reference_de is not None:
        reference_de = float(reference_de)
        if reference_de <= 0:
            raise ValueError(f"training.derivative_reference_de must be > 0, got {reference_de}")
        return reference_de

    keys = (
        "derivative_reference_emin",
        "derivative_reference_emax",
        "derivative_reference_num_points",
    )
    values = [training_config.get(key) for key in keys]
    if any(value is not None for value in values) and any(value is None for value in values):
        raise ValueError(
            "Set all of training.derivative_reference_emin, "
            "training.derivative_reference_emax, and "
            "training.derivative_reference_num_points, or set none of them."
        )

    if all(value is None for value in values):
        emin = -30.0
        emax = 100.0
        num_points = 150
    else:
        emin = float(values[0])
        emax = float(values[1])
        num_points = int(values[2])
    if num_points <= 1:
        raise ValueError(
            "training.derivative_reference_num_points must be > 1, "
            f"got {num_points}"
        )
    if emax <= emin:
        raise ValueError(
            "training.derivative_reference_emax must be greater than "
            f"training.derivative_reference_emin, got {emin} to {emax}"
        )
    return (emax - emin) / (num_points - 1)


def apply_loss_annealing(criterion, config, epoch, global_step, steps_per_epoch, step_based):
    max_lambda_grad = config.get('lambda_grad', 11.0)
    max_lambda_lap = config.get('lambda_lap', 8.0)
    if not config.get('use_loss_annealing', False):
        criterion.lambda_grad = max_lambda_grad
        criterion.lambda_lap = max_lambda_lap
        return False

    if step_based:
        warmup_steps, fade_steps = resolve_step_annealing_config(config, steps_per_epoch)
        if global_step < warmup_steps:
            criterion.lambda_grad = 0.0
            criterion.lambda_lap = 0.0
            return True
        if fade_steps > 0 and global_step < warmup_steps + fade_steps:
            fade_progress = (global_step - warmup_steps) / fade_steps
            criterion.lambda_grad = max_lambda_grad * fade_progress
            criterion.lambda_lap = max_lambda_lap * fade_progress
            return True
        criterion.lambda_grad = max_lambda_grad
        criterion.lambda_lap = max_lambda_lap
        return False

    warmup_epochs = config.get('warmup_epochs', 0)
    fade_epochs = config.get('fade_epochs', 1)
    if epoch < warmup_epochs:
        criterion.lambda_grad = 0.0
        criterion.lambda_lap = 0.0
        return True
    if fade_epochs > 0 and epoch < warmup_epochs + fade_epochs:
        fade_progress = (epoch - warmup_epochs) / fade_epochs
        criterion.lambda_grad = max_lambda_grad * fade_progress
        criterion.lambda_lap = max_lambda_lap * fade_progress
        return True
    criterion.lambda_grad = max_lambda_grad
    criterion.lambda_lap = max_lambda_lap
    return False


def is_annealing_complete(config, epoch, global_step, steps_per_epoch, step_based):
    if not config.get('use_loss_annealing', False):
        return True
    if step_based:
        warmup_steps, fade_steps = resolve_step_annealing_config(config, steps_per_epoch)
        return global_step >= warmup_steps + fade_steps
    return epoch >= config.get('warmup_epochs', 0) + config.get('fade_epochs', 1)


def iter_training_microbatches(batch, microbatch_size):
    if microbatch_size is None or batch.num_graphs <= microbatch_size:
        yield batch
        return
    for start in range(0, batch.num_graphs, microbatch_size):
        graphs = batch.index_select(slice(start, start + microbatch_size))
        yield Batch.from_data_list(graphs)


def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    energy_grid,
    accelerator,
    config,
    epoch,
    global_step,
    steps_per_epoch,
    data_config,
    max_steps=None,
    ema=None,
):
    model.train()
    energy_grid_mode = energy_grid_mode_from_data_config(data_config)
    total_loss = 0.0
    total_mse = 0.0
    total_grad = 0.0
    total_lap = 0.0
    total_e0 = 0.0
    total_e0_mae_ev = 0.0
    total_graphs = 0
    steps_ran = 0
    grad_clip = config.get('grad_clip')
    microbatch_size = config.get('microbatch_size')
    if microbatch_size is not None and energy_grid_mode != 'fixed':
        raise ValueError("training.microbatch_size requires a fixed energy grid")
    
    # Reset GPU memory stats to measure peak memory usage during current epoch only
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        
    for batch_data in tqdm(loader, desc="Training", leave=False, disable=not accelerator.is_main_process):
        if max_steps is not None and global_step >= max_steps:
            break

        apply_loss_annealing(
            criterion,
            config,
            epoch=epoch,
            global_step=global_step,
            steps_per_epoch=steps_per_epoch,
            step_based=max_steps is not None,
        )

        optimizer.zero_grad(set_to_none=True)
        batch_graphs = batch_data.num_graphs
        graphs_seen = 0
        for microbatch in iter_training_microbatches(batch_data, microbatch_size):
            microbatch = microbatch.to(device)
            n_graphs = microbatch.num_graphs
            graphs_seen += n_graphs
            # DDP synchronizes the accumulated gradients on the final backward pass.
            sync = nullcontext() if graphs_seen == batch_graphs else accelerator.no_sync(model)
            with sync:
                spectra_pred, e0_pred = model(microbatch, energy_grid, return_spectra=True)
                target_y, target_mask = spectrum_targets_for_loss(
                    model, microbatch, energy_grid, accelerator, energy_grid_mode=energy_grid_mode,
                )
                true_e0 = pred_e0_target_tensor(microbatch, model_pred_e0_target(model, accelerator))
                loss, mse, grad_loss, lap_loss, e0_loss = criterion(
                    spectra_pred, target_y, energy_grid, e0_pred, true_e0, target_mask=target_mask,
                )
                with torch.no_grad():
                    e0_mae = e0_mae_ev(model, e0_pred, true_e0, microbatch, accelerator)

                # Fixed-grid losses are graph means. Weight a short microbatch accordingly.
                accelerator.backward(loss if n_graphs == batch_graphs else loss * (n_graphs / batch_graphs))

            total_loss += loss.item() * n_graphs
            total_mse += mse.item() * n_graphs
            total_grad += grad_loss.item() * n_graphs
            total_lap += lap_loss.item() * n_graphs
            total_e0 += (e0_loss.item() if isinstance(e0_loss, torch.Tensor) else e0_loss) * n_graphs
            total_e0_mae_ev += e0_mae.item() * n_graphs
            total_graphs += n_graphs
            del microbatch, spectra_pred, e0_pred, target_y, target_mask, true_e0
            del loss, mse, grad_loss, lap_loss, e0_loss, e0_mae

        # Gradient clipping to prevent exploding gradients
        if grad_clip is not None:
            accelerator.clip_grad_norm_(model.parameters(), grad_clip)

        # Update model parameters with the gradients stored in .grad attribute computed by backpropagation
        optimizer.step() 
        global_step += 1
        if ema is not None:
            ema.update(accelerator.unwrap_model(model), global_step)
        
        steps_ran += 1
        
    metrics = torch.tensor([total_loss, total_mse, total_grad, total_lap, total_e0, total_e0_mae_ev, total_graphs], device=device)
    metrics = accelerator.reduce(metrics, reduction="sum")
    
    n = metrics[6].item()
    if n == 0: n = 1
    return (
        metrics[0].item() / n,
        metrics[1].item() / n,
        metrics[2].item() / n,
        metrics[3].item() / n,
        metrics[4].item() / n,
        metrics[5].item() / n,
        global_step,
        steps_ran,
    )


def run_training(
    model,
    train_loader,
    val_loader,
    config,
    accelerator,
    *,
    data_config,
    final_val_loader=None,
    model_config=None,
    inference_config=None,
):
    """
    Run the full training loop with given loaders and config.
    
    Args:
        model: XANES_E3GNN model.
        train_loader: DataLoader for training set.
        val_loader: DataLoader for validation set.
        config: Dictionary or OmegaConf containing lr, epochs/steps, criterion, energy_grid, etc.
        accelerator: HuggingFace Accelerator instance.
        data_config: Dictionary containing preprocessing metadata, including energy_grid_mode.
        model_config: Dictionary containing model hyperparameters for self-contained checkpoints.
    """
    device = accelerator.device
    energy_grid_mode_from_data_config(data_config)

    criterion = config['criterion']
    energy_grid = config['energy_grid']
    
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    start_epoch = 0
    global_step = 0
    save_path = config.get('save_path')
    log_path = config.get('log_path')
    load_path = config.get('load_path')
    load_mode = normalize_checkpoint_load_mode(config.get("load_mode"))
    trainable_module_names = ["all"]

    checkpoint = None
    if load_path:
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"training.load_path does not exist: {load_path}")
        if accelerator.is_main_process:
            print(f"Loading checkpoint from {load_path} ({load_mode})")
        runtime_buffers = capture_runtime_buffers(model) if load_mode == "finetune" else None
        checkpoint = torch.load(load_path, map_location=device)
        state_key = "model_state_dict"
        if load_mode == "resume" and checkpoint.get("checkpoint_model") == "ema":
            state_key = "raw_model_state_dict"
            if state_key not in checkpoint:
                raise ValueError(
                    "EMA checkpoint is missing raw_model_state_dict required "
                    "for training resume"
                )
        load_model_weights(model, checkpoint[state_key])
        if load_mode == "finetune":
            restore_runtime_buffers(model, runtime_buffers)
            trainable_module_names = set_finetune_trainable_modules(
                model,
                config.get("trainable_modules"),
            )
            if accelerator.is_main_process:
                print(
                    "Initialized fine-tuning from checkpoint; trainable modules: "
                    f"{', '.join(trainable_module_names)}"
                )
        elif load_mode == "resume":
            checkpoint_trainable_modules = checkpoint.get("trainable_modules")
            if checkpoint_trainable_modules and checkpoint_trainable_modules != ["all"]:
                trainable_module_names = set_finetune_trainable_modules(
                    model,
                    checkpoint_trainable_modules,
                )

    params_to_optimize = trainable_parameters(model)
    if not params_to_optimize:
        raise ValueError("no trainable parameters remain after applying fine-tune settings")

    # AdamW optimizer with optional weight decay (equivalent to L2 regularization)
    optimizer = optim.AdamW(
        params_to_optimize,
        lr=config['lr'],
        weight_decay=config.get('weight_decay', 0.01),
    )

    # Reduce LR by half if validation loss doesn't decrease for patience//2 epochs
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=config['patience'] // 2
    )
    # Note: ReduceLROnPlateau requires a metric to step, so it should intentionally
    #       NOT be passed to accelerator.prepare(). We will step it manually.

    if checkpoint is not None and load_mode == "resume":
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch']
        global_step = checkpoint['global_step']
        best_val_loss = checkpoint['best_val_loss']
        if accelerator.is_main_process:
            print(f"Resuming training from epoch {start_epoch + 1}, step {global_step}")

    # Constants for logging
    total_params = sum(p.numel() for p in model.parameters())
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_mem_gb = torch.cuda.memory_allocated(device) / 1024**3 if torch.cuda.is_available() and str(device).startswith('cuda') else 0

    loaders = [train_loader, val_loader]
    if final_val_loader is not None:
        loaders.append(final_val_loader)
    device_placement = None
    if config.get('microbatch_size') is not None:
        # Split and recollate on CPU, then move only one microbatch at a time.
        device_placement = [None, None, False] + [None] * (len(loaders) - 1)
    model, optimizer, train_loader, val_loader, *final_loaders = accelerator.prepare(
        model, optimizer, *loaders, device_placement=device_placement,
    )
    final_val_loader = final_loaders[0] if final_loaders else None

    steps_per_epoch = len(train_loader)
    if steps_per_epoch <= 0:
        raise ValueError("train_loader is empty")
    max_steps = parse_optional_positive_int(
        config.get('number_of_steps'), "training.number_of_steps"
    )
    step_based_training = max_steps is not None
    if global_step == 0 and start_epoch > 0:
        global_step = start_epoch * steps_per_epoch
    if step_based_training:
        remaining_steps = max(0, max_steps - global_step)
        total_epochs = start_epoch + math.ceil(remaining_steps / steps_per_epoch)
    else:
        total_epochs = config['epochs']
    resolved_warmup_steps = None
    resolved_fade_steps = None
    if step_based_training and config.get('use_loss_annealing', False):
        resolved_warmup_steps, resolved_fade_steps = resolve_step_annealing_config(
            config, steps_per_epoch
        )
    ema_config = normalize_ema_config(config.get("ema"))
    ema = None
    if ema_config["enabled"]:
        ema_config["start_step"] = resolve_ema_start_step(
            ema_config, config, steps_per_epoch, step_based_training
        )
        ema = ModelEMA(
            decay=ema_config["decay"],
            start_step=ema_config["start_step"],
        )
        checkpoint_ema_state = (
            checkpoint.get("ema_state_dict") if checkpoint is not None else None
        )
        if (
            checkpoint is not None
            and load_mode == "resume"
        ):
            if checkpoint_ema_state is None:
                raise ValueError(
                    "EMA is enabled, so resume checkpoints must include "
                    "ema_state_dict. Regenerate the checkpoint with the current "
                    "EMA-enabled trainer or set training.ema.enabled=false."
                )
            ema.load_state_dict(
                checkpoint_ema_state, accelerator.unwrap_model(model)
            )
        if accelerator.is_main_process:
            print(
                "EMA enabled: "
                f"decay={ema.decay}, start_step={ema.start_step}, "
                f"validate={ema_config['validate']}"
            )

    # Initialize local text log file if starting fresh
    if accelerator.is_main_process:
        ensure_parent_dir(save_path)
        ensure_parent_dir(log_path)
        if log_path and start_epoch == 0:
            with open(log_path, 'w') as f:
                f.write("=== XANES E3GNN Training Log ===\n")
                f.write(f"Run Directory: {config.get('run_dir', 'unknown')}\n")
                f.write(f"Checkpoint Path: {save_path if save_path else 'disabled'}\n")
                f.write(f"Log Path: {log_path}\n")
                f.write(f"Device: {device}\n")
                f.write(f"Accelerate Processes: {accelerator.num_processes}\n")
                f.write(f"Learning Rate: {config['lr']}\n")
                f.write(f"Training Batch Size Per Process: {config['batch_size']}\n")
                if config.get('microbatch_size') is not None:
                    f.write(f"Training Microbatch Size Per Process: {config['microbatch_size']}\n")
                f.write(f"Validation Batch Size Per Process: {config.get('inference_batch_size', config['batch_size'])}\n")
                f.write(f"Validation DataLoader Workers Per Process: {config.get('inference_num_workers', 'training default')}\n")
                f.write(f"Max Epochs: {config['epochs']}\n")
                f.write(f"Max Steps: {max_steps if max_steps is not None else 'disabled'}\n")
                f.write(f"Steps Per Epoch: {steps_per_epoch}\n")
                if resolved_warmup_steps is not None:
                    f.write(f"Warmup Steps: {resolved_warmup_steps}\n")
                    f.write(f"Fade Steps: {resolved_fade_steps}\n")
                f.write(f"Patience: {config['patience']}\n")
                if ema is None:
                    f.write("EMA: disabled\n")
                else:
                    f.write(
                        "EMA: enabled "
                        f"(decay={ema.decay}, start_step={ema.start_step}, "
                        f"validate={ema_config['validate']})\n"
                    )
                f.write(f"Mixed Precision: {config.get('mixed_precision', 'no')}\n")
                f.write(f"Allow TF32: {config.get('allow_tf32', False)}\n")
                f.write(f"Normalize Derivative Losses: {config.get('normalize_derivative_losses', False)}\n")
                if config.get('derivative_reference_de') is not None:
                    f.write(f"Derivative Reference dE: {config['derivative_reference_de']:.8f} eV\n")
                f.write(f"Train Graphs: {config.get('train_size', 'unknown')}\n")
                f.write(f"Validation Graphs: {config.get('val_size', 'unknown')}\n")
                f.write(f"Final Validation Graphs: {config.get('final_val_size', 0)}\n")
                f.write(f"Scalar Target: {config.get('pred_E0_target', 'energy_origin')}\n")
                f.write(f"Checkpoint Load Mode: {load_mode if load_path else 'scratch'}\n")
                f.write(f"Trainable Modules: {', '.join(trainable_module_names)}\n")
                f.write(f"Trainable Parameters: {num_params/1e6:.2f}M\n")
                f.write(f"Total Parameters: {total_params/1e6:.2f}M\n")
                f.write(f"Model GPU Memory: {model_mem_gb:.4f} GB\n")
                f.write("E0 loss columns are lambda_e0-weighted per-(Z, core-level) normalized L1; E0 MAE [eV] columns are unnormalized absolute errors.\n")
                f.write("T/V Grad MSE and T/V Lap MSE are lambda-weighted loss contributions; Grad MSE and Lap MSE are unweighted validation diagnostics using derivative normalization if enabled.\n")
                f.write("-" * 40 + "\n")
                f.write(f"{'Epoch':<8} {'Step':<10} {'Train Loss':<12} {'Val Loss':<12} {'T MSE':<12} {'V MSE':<12} {'T Grad MSE':<12} {'V Grad MSE':<12} {'T Lap MSE':<12} {'V Lap MSE':<12} {'Grad MSE':<12} {'Lap MSE':<12} {'T E0 Loss':<13} {'V E0 Loss':<13} {'T E0 MAE [eV]':<15} {'V E0 MAE [eV]':<15} {'LR':<10} {'GPU (GB)':<10} {'Time (m)':<10}\n")
                f.write("-" * 240 + "\n")
        elif log_path and start_epoch > 0:
            with open(log_path, 'a') as f:
                f.write(f"--- Resumed training from epoch {start_epoch + 1} ---\n")

    annealing_complete_seen = is_annealing_complete(
        config,
        epoch=start_epoch,
        global_step=global_step,
        steps_per_epoch=steps_per_epoch,
        step_based=step_based_training,
    )

    # Training loop, each iteration is one epoch
    for epoch in range(start_epoch, total_epochs):
        if max_steps is not None and global_step >= max_steps:
            break
        epoch_start = time.time()
             
        train_loss, train_mse, train_grad, train_lap, train_e0, train_e0_mae_ev, global_step, steps_ran = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            energy_grid,
            accelerator,
            config,
            epoch=epoch,
            global_step=global_step,
            steps_per_epoch=steps_per_epoch,
            max_steps=max_steps,
            data_config=data_config,
            ema=ema,
        ) 
        if steps_ran == 0:
            break
        optimizer.zero_grad(set_to_none=True)
        val_metrics, checkpoint_model = validate_selected_model(
            model,
            val_loader,
            criterion,
            device,
            energy_grid,
            accelerator,
            data_config=data_config,
            ema=ema,
            use_ema=ema_config["validate"] if ema is not None else False,
        )
        val_loss, val_mse, val_grad, val_lap, val_grad_mse, val_lap_mse, val_e0, val_e0_mae_ev = val_metrics
        epoch_time_min = (time.time() - epoch_start) / 60

        annealing_complete = is_annealing_complete(
            config,
            epoch=epoch,
            global_step=global_step,
            steps_per_epoch=steps_per_epoch,
            step_based=step_based_training,
        )
        just_completed_annealing = (not annealing_complete_seen) and annealing_complete
        if just_completed_annealing:
            annealing_complete_seen = True

        # Reset best_val_loss at the first epoch of full integration 
        # so the shifted loss scale doesn't prevent future checkpointing
        if just_completed_annealing:
            best_val_loss = float('inf')
            epochs_without_improvement = 0

        if annealing_complete:
            scheduler.step(val_loss) # Reduce LR if `val_loss` doesn't decrease
        current_lr = optimizer.param_groups[0]['lr']
        
        if accelerator.is_main_process:
            step_text = f" | Step {global_step}/{max_steps}" if max_steps is not None else f" | Step {global_step}"
            val_label = "Val EMA" if checkpoint_model == "ema" else "Val"
            print(
                f"Epoch {epoch+1}/{total_epochs}{step_text} | "
                f"Train: {train_loss:.4f} | {val_label}: {val_loss:.4f} | "
                f"Time: {epoch_time_min:.2f}m | LR: {current_lr:.2e}"
            )
            
            # Log to wandb if active
            if wandb.run is not None:
                wandb.log({
                    "epoch": epoch,
                    "global_step": global_step,
                    "steps_ran": steps_ran,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_mse": train_mse,
                    "val_mse": val_mse,
                    "train_grad": train_grad,
                    "val_grad": val_grad,
                    "train_lap": train_lap,
                    "val_lap": val_lap,
                    "val_grad_mse": val_grad_mse,
                    "val_lap_mse": val_lap_mse,
                    "train_e0": train_e0,
                    "val_e0": val_e0,
                    "train_e0_mae_ev": train_e0_mae_ev,
                    "val_e0_mae_ev": val_e0_mae_ev,
                    "lambda_grad": criterion.lambda_grad,
                    "lambda_lap": criterion.lambda_lap,
                    "lr": current_lr,
                    "gpu_mem_gb": get_gpu_memory(),
                    "epoch_time_min": epoch_time_min,
                    "ema_active": 1 if checkpoint_model == "ema" else 0,
                    "ema_updates": ema.num_updates if ema is not None else 0,
                })
                
            # Log to local text file
            if log_path:
                gpu_mem = get_gpu_memory()
                with open(log_path, 'a') as f:
                    f.write(
                        f"{epoch+1:<8} {global_step:<10} {train_loss:<12.4f} {val_loss:<12.4f} "
                        f"{train_mse:<12.4f} {val_mse:<12.4f} {train_grad:<12.4f} {val_grad:<12.4f} "
                        f"{train_lap:<12.4f} {val_lap:<12.4f} {val_grad_mse:<12.4f} {val_lap_mse:<12.4f} "
                        f"{train_e0:<12.4f} {val_e0:<12.4f} "
                        f"{train_e0_mae_ev:<15.4f} {val_e0_mae_ev:<15.4f} {current_lr:<10.2e} {gpu_mem:<10.2f} {epoch_time_min:<10.2f}\n"
                    )
            
        # Checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            if save_path and accelerator.is_main_process:
                raw_state_dict = clone_state_dict(accelerator.get_state_dict(model))
                state_dict = raw_state_dict
                checkpoint_payload = {
                    'epoch': epoch + 1,
                    'global_step': global_step,
                    'model_state_dict': state_dict,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_loss': best_val_loss,
                    'model_config': model_config,
                    'data_config': data_config,
                    'spectrum_normalization': data_config["spectrum_normalization"],
                    'inference_config': inference_config,
                    'checkpoint_load_mode': load_mode if load_path else 'scratch',
                    'training_seed': config.get('seed'),
                    'trainable_modules': trainable_module_names,
                    'run_dir': config.get('run_dir'),
                    'checkpoint_model': checkpoint_model,
                }
                if ema is not None:
                    checkpoint_payload['ema_config'] = dict(ema_config)
                    checkpoint_payload['ema_state_dict'] = ema.state_dict()
                    if checkpoint_model == "ema":
                        checkpoint_payload['raw_model_state_dict'] = raw_state_dict
                        checkpoint_payload['model_state_dict'] = selected_checkpoint_state_dict(
                            model,
                            accelerator,
                            ema,
                            checkpoint_model,
                        )
                torch.save(checkpoint_payload, save_path)
        else:
            if annealing_complete:
                epochs_without_improvement += 1
                if epochs_without_improvement >= config['patience']:
                    if accelerator.is_main_process:
                        print(f"Early stopping at epoch {epoch+1}")
                    break

    if final_val_loader is not None:
        accelerator.wait_for_everyone()
        final_source = "current model"
        if save_path and os.path.exists(save_path):
            checkpoint = torch.load(save_path, map_location=device)
            load_model_weights(accelerator.unwrap_model(model), checkpoint["model_state_dict"])
            checkpoint_model = checkpoint.get("checkpoint_model", "raw")
            final_source = f"best {checkpoint_model} checkpoint: {save_path}"
        accelerator.wait_for_everyone()
        optimizer.zero_grad(set_to_none=True)
        final_metrics = validate(
            model,
            final_val_loader,
            criterion,
            device,
            energy_grid,
            accelerator,
            data_config=data_config,
        )
        if accelerator.is_main_process:
            line = format_metric_line("Final validation", final_metrics)
            print(f"{line} ({final_source})")
            if log_path:
                with open(log_path, "a") as f:
                    f.write("-" * 240 + "\n")
                    f.write(f"{line} | Source: {final_source}\n")


def main(cfg: DictConfig):
    microbatch_size = parse_optional_positive_int(cfg.training.get('microbatch_size'), 'training.microbatch_size')
    mixed_precision = normalize_mixed_precision(cfg.training.get('mixed_precision', 'no'))
    allow_tf32 = configure_torch_backends(cfg.training.get('allow_tf32', True))
    accelerator = Accelerator(mixed_precision=mixed_precision)
    if cfg.training.get('seed') is not None:
        set_seed(int(cfg.training.seed))
    root_path = hydra.utils.to_absolute_path(cfg.data.get('root', '.'))
    configured_run_dir = cfg.training.get('run_dir')
    if configured_run_dir:
        configured_run_dir = hydra.utils.to_absolute_path(configured_run_dir)
    run_dir = prepare_run_dir(root_path, accelerator, configured_run_dir)
    
    if accelerator.is_main_process:
        print(OmegaConf.to_yaml(cfg))
        config_snapshot_path = save_run_config_snapshot(cfg, run_dir)
        print(f"Run directory: {run_dir}")
        print(f"Resolved config snapshot: {config_snapshot_path}")
    
    # Setup WandB
    if accelerator.is_main_process and cfg.wandb.mode != 'disabled':
        # Safely attempt to login. Will look for WANDB_API_KEY env var
        # or you can pass it here: wandb.login(key="YOUR_KEY")
        wandb.login()
        
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            config=OmegaConf.to_container(cfg, resolve=True),
            mode=cfg.wandb.mode,
            dir=run_dir,
        )

    # Device
    device = accelerator.device
    if accelerator.is_main_process:
        if accelerator.num_processes == 1:
            print(f"Using 1 device: {device}")
        else:
            print(f"Using {accelerator.num_processes} devices/processes; main process device: {device}")
        print(f"Mixed precision: {mixed_precision}")
        print(f"Allow TF32: {allow_tf32}")

    # 3. Data Loading
    preprocess_cfg = cfg.data.get('preprocessing', {})
    core_level_to_id, num_core_levels = resolve_core_level_config(cfg.model, preprocess_cfg)
    pred_E0_target = normalize_pred_e0_target(cfg.model.get("pred_E0_target", "energy_origin"))
    db_path = (
        resolve_data_path(preprocess_cfg.get('db_path'), root_path)
        if preprocess_cfg.get('db_path')
        else None
    )
    dataset_path = cfg.data.get('dataset_path')
    dataset_backend = preprocess_cfg.get('backend', 'on_disk')
    dataset_root_path = root_path
    proc_path = None
    processed_file_name = None
    if dataset_path:
        dataset_info = resolve_processed_dataset_path(dataset_path, db_path, root_path)
        dataset_backend = dataset_info["dataset_backend"]
        proc_path = dataset_info["processed_path"]
        processed_file_name = dataset_info["processed_file_name"]
        dataset_root_path = dataset_info["root"] or dataset_root_path
        db_path = None

    dataset_kwargs = {
        "dataset_backend": dataset_backend,
        "on_disk_backend": preprocess_cfg.get('on_disk_backend', 'sqlite'),
        "root": dataset_root_path,
        "db_path": db_path,
        "processed_path": proc_path,
        "r_max": preprocess_cfg.get('r_max', 5.0),
        "emin": cfg.model.emin,
        "emax": cfg.model.emax,
        "num_energy_points": cfg.model.num_energy_points,
        "energy_grid_mode": preprocess_cfg.get('energy_grid_mode', 'fixed'),
        "preprocess": preprocess_cfg.get('enabled', False),
        "filter_multiple_absorbers": preprocess_cfg.get('filter_multiple_absorbers', False),
        "e0_filter_range": preprocess_cfg.get('e0_filter_range', None),
        "require_e0_in_grid": preprocess_cfg.get('require_e0_in_grid', True),
        "spectrum_normalization": preprocess_cfg.get('spectrum_normalization', 'edge_step'),
        "spectrum_percentile": preprocess_cfg.get('spectrum_percentile', 99.0),
        "spectrum_max_after_normalization": preprocess_cfg.get('spectrum_max_after_normalization', 2.0),
        "core_level_to_id": core_level_to_id,
        "core_level": preprocess_cfg.get("core_level", None),
        "core_level_key": preprocess_cfg.get("core_level_key", "core_level"),
        "normalize_e0": cfg.model.get('pred_E0', False),
        "pred_E0_target": pred_E0_target,
    }
    if processed_file_name is not None:
        dataset_kwargs["processed_file_name"] = processed_file_name
    dataset = build_xanes_dataset(**dataset_kwargs)
    
    # Split dataset into train, tuning validation, and optional final validation.
    split_config = resolve_split_paths(cfg.data)
    train_dataset, val_dataset, final_val_dataset = build_train_validation_splits(
        dataset, split_config
    )
    if accelerator.is_main_process:
        print(f"Train graphs: {len(train_dataset)}")
        print(f"Validation graphs: {len(val_dataset)}")
        if final_val_dataset is not None:
            print(f"Final validation graphs: {len(final_val_dataset)}")

    inference_cfg = cfg.inference
    require_config_keys(inference_cfg, "inference", ("energy_axis", "e0_source"))
    checkpoint_inference_config = OmegaConf.to_container(inference_cfg, resolve=True)
    inference_batch_size = parse_optional_positive_int(
        inference_cfg.get('batch_size'), "inference.batch_size"
    )
    if inference_batch_size is None:
        inference_batch_size = int(cfg.training.batch_size)
    inference_num_workers = parse_optional_nonnegative_int(
        inference_cfg.get('num_workers'), "inference.num_workers"
    )
    if inference_num_workers is None:
        inference_num_workers = int(cfg.data.num_workers)
    if accelerator.is_main_process:
        print(f"Training batch size per process: {cfg.training.batch_size}")
        if microbatch_size is not None:
            print(f"Training microbatch size per process: {microbatch_size}")
        print(f"Validation batch size per process: {inference_batch_size}")
        print(f"Training DataLoader workers per process: {cfg.data.num_workers}")
        print(f"Validation DataLoader workers per process: {inference_num_workers}")
    
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.training.batch_size,
        shuffle=True, num_workers=cfg.data.num_workers,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=inference_batch_size,
        shuffle=False, num_workers=inference_num_workers,
    )
    final_val_loader = None
    if final_val_dataset is not None:
        final_val_loader = DataLoader(
            final_val_dataset, batch_size=inference_batch_size,
            shuffle=False, num_workers=inference_num_workers,
        )
    
    # Instantiate Model
    model = XANES_E3GNN(
        max_z=cfg.model.max_z,
        num_layers=cfg.model.num_layers,
        lmax=cfg.model.lmax,
        mul_0=cfg.model.mul_0,
        mul_1=cfg.model.mul_1,
        mul_2=cfg.model.mul_2,
        r_max=preprocess_cfg.get('r_max', 5.0),
        num_basis=cfg.model.num_basis,
        num_radial=cfg.model.num_radial,
        radial_basis_type=cfg.model.get('radial_basis_type', 'bessel'),
        basis_scales=cfg.model.basis_scales,
        emin=cfg.model.emin,
        emax=cfg.model.emax,
        num_energy_points=cfg.model.num_energy_points,
        dropout=cfg.model.get('dropout', 0.1),
        global_bg=cfg.model.get('global_bg', True),
        spectrum_readout=cfg.model.get('spectrum_readout', 'gaussian'),
        pred_E0=cfg.model.get('pred_E0', False),
        pred_E0_target=pred_E0_target,
        readout_moe_num_experts=cfg.model.get('readout_moe_num_experts', 1),
        num_core_levels=num_core_levels,
        core_level_emb_dim=cfg.model.core_level_emb_dim,
        equivariance_backend=cfg.model.get('equivariance_backend', 'e3nn'),
    ).to(device)
    model.spectrum_normalization = preprocess_cfg.get('spectrum_normalization', 'edge_step')
    model.pred_E0_target = pred_E0_target
    copy_spectrum_scales_to_model(model, dataset)
    energy_grid = torch.linspace(model.emin, model.emax, cfg.model.num_energy_points).to(device)
    copy_energy_support_to_model(
        model,
        dataset,
        train_dataset,
        energy_grid.detach().cpu(),
        preprocess_cfg.get('energy_grid_mode', 'fixed'),
        accelerator=accelerator,
    )
    
    if cfg.model.get('pred_E0', False):
        stat_shape = dataset.e0_mean_by_z_core.shape
        if (
            stat_shape[0] > model.e0_mean_by_z_core.shape[0]
            or stat_shape[1] > model.e0_mean_by_z_core.shape[1]
        ):
            raise ValueError(
                "scalar-target normalization statistics exceed the model table shape. "
                f"dataset={tuple(stat_shape)}, model={tuple(model.e0_mean_by_z_core.shape)}"
            )
        z_slice = slice(0, stat_shape[0])
        core_slice = slice(0, stat_shape[1])
        model.e0_mean_by_z_core.zero_()
        model.e0_std_by_z_core.fill_(1.0)
        model.e0_count_by_z_core.zero_()
        model.e0_mean_by_z_core[z_slice, core_slice].copy_(dataset.e0_mean_by_z_core)
        model.e0_std_by_z_core[z_slice, core_slice].copy_(dataset.e0_std_by_z_core)
        model.e0_count_by_z_core[z_slice, core_slice].copy_(dataset.e0_count_by_z_core)

    
    # Optimization & Criterion parameters
    lambda_grad = cfg.training.get('lambda_grad', 11.0)
    lambda_lap = cfg.training.get('lambda_lap', 8.0)
    lambda_e0 = cfg.training.get('lambda_e0', 1.0)
    derivative_reference_de = resolve_derivative_reference_de(cfg.training)
    criterion = SpectrumLoss(
        lambda_grad=lambda_grad,
        lambda_lap=lambda_lap,
        lambda_e0=lambda_e0,
        normalize_derivative_losses=cfg.training.get(
            'normalize_derivative_losses',
            True,
        ),
        derivative_reference_de=derivative_reference_de,
    )
    
    config = {
        'seed': cfg.training.get('seed'),
        'lr': cfg.training.lr,
        'batch_size': cfg.training.batch_size,
        'microbatch_size': microbatch_size,
        'inference_batch_size': inference_batch_size,
        'inference_num_workers': inference_num_workers,
        'epochs': cfg.training.epochs,
        'number_of_steps': cfg.training.get('number_of_steps'),
        'criterion': criterion,
        'energy_grid': energy_grid,
        'save_path': resolve_run_artifact_path(cfg.training.save_path, run_dir) if cfg.training.save_path else None,
        'load_path': hydra.utils.to_absolute_path(cfg.training.load_path) if cfg.training.get('load_path') else None,
        'load_mode': cfg.training.get('load_mode', 'resume'),
        'trainable_modules': cfg.training.get('trainable_modules', ['readout_moe']),
        'log_path': resolve_run_artifact_path(cfg.training.log_path, run_dir) if cfg.training.get('log_path') else None,
        'run_dir': run_dir,
        'validation_plot_dir': os.path.join(run_dir, "validation_plots"),
        'patience': cfg.training.patience,
        'grad_clip': cfg.training.grad_clip,
        'weight_decay': cfg.training.get('weight_decay', 0.01),
        'device': device,
        'lambda_grad': cfg.training.get('lambda_grad', 11.0),
        'lambda_lap': cfg.training.get('lambda_lap', 8.0),
        'normalize_derivative_losses': cfg.training.get(
            'normalize_derivative_losses',
            True,
        ),
        'derivative_reference_de': derivative_reference_de,
        'use_loss_annealing': cfg.training.get('use_loss_annealing', False),
        'warmup_epochs': cfg.training.get('warmup_epochs', 0),
        'fade_epochs': cfg.training.get('fade_epochs', 1),
        'warmup_steps': cfg.training.get('warmup_steps'),
        'fade_steps': cfg.training.get('fade_steps'),
        'ema': (
            OmegaConf.to_container(cfg.training.ema, resolve=True)
            if 'ema' in cfg.training
            else {}
        ),
        'mixed_precision': mixed_precision,
        'allow_tf32': allow_tf32,
        'pred_E0_target': pred_E0_target,
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'final_val_size': len(final_val_dataset) if final_val_dataset is not None else 0,
    }
    
    model_config = OmegaConf.to_container(cfg.model, resolve=True)
    model_config["emin"] = float(model.emin)
    model_config["emax"] = float(model.emax)
    model_config["num_core_levels"] = num_core_levels
    model_config["pred_E0_target"] = pred_E0_target
    cfg_data = OmegaConf.to_container(cfg.data, resolve=True)
    data_config = {
        "root": cfg_data["root"],
        "dataset_path": cfg_data["dataset_path"],
        "train_indices_path": split_config.get("train_indices_path"),
        "val_indices_path": split_config.get("val_indices_path"),
        "final_val_indices_path": split_config.get("final_val_indices_path"),
        "num_workers": cfg_data["num_workers"],
        "split_seed": cfg_data["split_seed"],
        "val_fraction": cfg_data["val_fraction"],
        "db_path": db_path,
        "backend": dataset_backend,
        "on_disk_backend": dataset_kwargs["on_disk_backend"],
        "r_max": dataset_kwargs["r_max"],
        "energy_grid_mode": dataset_kwargs["energy_grid_mode"],
        "preprocess": dataset_kwargs["preprocess"],
        "filter_multiple_absorbers": dataset_kwargs["filter_multiple_absorbers"],
        "e0_filter_range": dataset_kwargs["e0_filter_range"],
        "require_e0_in_grid": dataset_kwargs["require_e0_in_grid"],
        "spectrum_normalization": dataset_kwargs["spectrum_normalization"],
        "spectrum_percentile": dataset_kwargs["spectrum_percentile"],
        "spectrum_max_after_normalization": dataset_kwargs["spectrum_max_after_normalization"],
        "core_level_to_id": core_level_to_id,
        "core_level": dataset_kwargs["core_level"],
        "core_level_key": dataset_kwargs["core_level_key"],
    }

    # Run Training
    run_training(
        model, train_loader, val_loader, config, accelerator,
        final_val_loader=final_val_loader,
        model_config=model_config,
        data_config=data_config,
        inference_config=checkpoint_inference_config,
    )

    # Post-training evaluation plots
    num_samples = cfg.training.get('num_val_samples', 0)
    if accelerator.is_main_process and num_samples > 0 and config['save_path'] and os.path.exists(config['save_path']):
        print(f"\nTraining finished. Generating {num_samples} validation plots...")
        try:
            # Reload the best model to ensure we plot the best results
            checkpoint = torch.load(config['save_path'], map_location=device)
            load_model_weights(model, checkpoint['model_state_dict'])
            best_model = model.to(device)
            
            output_dir = config['validation_plot_dir']
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, "best_model_val_samples.png")
            
            generate_validation_plots(
                model=best_model,
                val_dataset=val_dataset,
                energy_grid=energy_grid,
                num_samples=num_samples,
                output_path=output_path,
                device=device,
                inference_config=checkpoint_inference_config,
            )
        except Exception as e:
            print(f"Warning: Could not generate validation plots: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train XANES E3GNN model.")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/config.yaml", 
        help="Path to the config.yaml file."
    )
    parser.add_argument("--config-name", help="Named YAML in the repository configs directory")
    parser.add_argument("--cfg", choices=["job"], help="Print configuration and exit without training")
    parser.add_argument("--resolve", action="store_true", help="Resolve interpolation when printing --cfg job")
    args, overrides = parser.parse_known_args()
    
    config_path = (
        os.path.join(os.path.dirname(__file__), "..", "configs", args.config_name + ".yaml")
        if args.config_name else os.path.abspath(args.config)
    )
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}. If you submit from a run "
            "directory, either copy config.yaml there or pass an absolute "
            "path to the repo config file."
        )

    cfg = load_training_config(config_path, overrides)
    if args.cfg == "job":
        print(OmegaConf.to_yaml(cfg, resolve=args.resolve))
    else:
        main(cfg)
