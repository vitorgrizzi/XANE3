import torch
import random
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

from torch_geometric.data import DataLoader
from src.inference import load_model
from src.data.dataset import build_xanes_dataset
from src.visualization import generate_validation_plots


def resolve_config_path(path, root_path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(root_path, path))


def resolved_dataset_from_config(data_config, db_override=None):
    root_path = os.path.abspath(data_config.get('root', '.'))
    preprocess_config = data_config.get('preprocessing') or data_config
    db_path = (
        os.path.abspath(db_override)
        if db_override
        else resolve_config_path(preprocess_config.get('db_path'), root_path)
    )
    processed_path = None
    processed_file_name = None
    dataset_backend = preprocess_config.get('backend', data_config.get('dataset_backend'))

    dataset_path = data_config.get('dataset_path')
    if dataset_path:
        dataset_path = resolve_config_path(dataset_path, root_path)
        extension = os.path.splitext(dataset_path)[1].lower()
        if extension == ".pt":
            dataset_backend = "in_memory"
            processed_path = dataset_path
            processed_dir = os.path.dirname(dataset_path)
            if os.path.basename(processed_dir) != "processed":
                raise ValueError(
                    "In-memory data.dataset_path must point to a file inside a processed/ directory"
                )
            root_path = os.path.dirname(processed_dir)
            processed_file_name = os.path.basename(dataset_path)
        elif extension == ".db":
            dataset_backend = "on_disk"
            processed_dir = os.path.dirname(dataset_path)
            if os.path.basename(processed_dir) != "processed":
                raise ValueError(
                    "On-disk data.dataset_path must point to a file inside a processed/ directory"
                )
            root_path = os.path.dirname(processed_dir)
            processed_file_name = os.path.basename(dataset_path)
        else:
            raise ValueError(f"Unsupported data.dataset_path extension: {dataset_path}")
        db_path = None

    if dataset_backend is None:
        dataset_backend = 'in_memory' if processed_path else 'on_disk'

    return root_path, db_path, processed_path, processed_file_name, dataset_backend, preprocess_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on random validation example(s).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--db", type=str, help="Override database path if different from config")
    parser.add_argument("--output", type=str, default="val_evaluation.png", help="Where to save the plot")
    parser.add_argument("-n", "--num_samples", type=int, default=1, help="Number of random samples to draw")
    
    args = parser.parse_args()
    
    # 1. Load Model and Config
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, model_config, data_config, inference_config = load_model(args.checkpoint, device)
    
    # 2. Setup Dataset
    (
        root_path,
        db_path,
        processed_path,
        processed_file_name,
        dataset_backend,
        preprocess_config,
    ) = resolved_dataset_from_config(data_config, args.db)
    
    if db_path is None and data_config.get('dataset_path') is None:
         db_path = "xanes_dataset.db"
         print(f"Warning: db_path not found in config. Defaulting to {db_path}")

    dataset_source = data_config.get('dataset_path') or db_path
    print(f"Loading dataset from {dataset_source}...")
    dataset_kwargs = dict(
        dataset_backend=dataset_backend,
        on_disk_backend=preprocess_config.get('on_disk_backend', 'sqlite'),
        root=root_path,
        db_path=db_path,
        processed_path=processed_path,
        r_max=data_config['r_max'],
        emin=model_config['emin'],
        emax=model_config['emax'],
        num_energy_points=model_config['num_energy_points'],
        energy_grid_mode=data_config.get('energy_grid_mode', 'fixed'),
        preprocess=False,
        filter_multiple_absorbers=data_config.get('filter_multiple_absorbers', False),
        e0_filter_range=data_config.get('e0_filter_range', None),
        require_e0_in_grid=data_config.get('require_e0_in_grid', True),
        spectrum_normalization=data_config.get('spectrum_normalization', 'edge_step'),
        spectrum_percentile=data_config.get('spectrum_percentile', 99.0),
        spectrum_max_after_normalization=data_config.get('spectrum_max_after_normalization', 2.0),
        core_level_to_id=data_config['core_level_to_id'],
        core_level=data_config.get('core_level', None),
        core_level_key=data_config.get('core_level_key', 'core_level'),
        normalize_e0=model_config['pred_E0'],
        pred_E0_target=model_config['pred_E0_target'],
    )
    if processed_file_name is not None:
        dataset_kwargs["processed_file_name"] = processed_file_name
    dataset = build_xanes_dataset(**dataset_kwargs)
    
    g = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [0.8, 0.2], generator=g)
    
    print(f"Validation set size: {len(val_dataset)}")
    
    if len(val_dataset) == 0:
        print("Error: Validation set is empty.")
        return

    # 3, 4 & 5. Generate plots using shared utility
    energy_grid = torch.linspace(model_config['emin'], model_config['emax'], model_config['num_energy_points']).to(device)
    
    generate_validation_plots(
        model=model,
        val_dataset=val_dataset,
        energy_grid=energy_grid,
        num_samples=args.num_samples,
        output_path=args.output,
        device=device,
        inference_config=inference_config,
    )

if __name__ == "__main__":
    main()
