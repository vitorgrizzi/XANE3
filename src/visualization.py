import torch
import matplotlib.pyplot as plt
import numpy as np
import os
import random

from src.data import align_spectrum_to_grid, absorber_z_tensor, core_level_tensor, unscale_spectra


DEFAULT_INFERENCE_CONFIG = {
    "energy_axis": "absolute",
    "e0_source": "predicted",
}
VALID_E0_SOURCES = {"predicted", "stored"}


def _format_mse(mse):
    if not np.isfinite(mse):
        return "nan"
    return f"{mse:.4g}"


def _validation_plot_in_raw_units(model):
    return getattr(model, "spectrum_normalization", None) == "per_element"


def _inference_e0_source(inference_config):
    cfg = {**DEFAULT_INFERENCE_CONFIG, **(inference_config or {})}
    source = cfg.get("e0_source", "predicted")
    if source not in VALID_E0_SOURCES:
        raise ValueError(
            f"Unknown inference e0_source: {source!r}. Expected one of "
            "'predicted' or 'stored'."
        )
    return source


def _dataset_e0_stats(dataset, z_abs, core_level):
    current = dataset
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if (
            hasattr(current, "e0_mean_by_z_core")
            and hasattr(current, "e0_std_by_z_core")
            and hasattr(current, "e0_count_by_z_core")
            and current.e0_count_by_z_core[z_abs, core_level].item() > 0
        ):
            return (
                float(current.e0_mean_by_z_core[z_abs, core_level]),
                float(current.e0_std_by_z_core[z_abs, core_level]),
            )
        current = getattr(current, "dataset", None)
    return None, None


def _model_e0_stats(model, z_abs, core_level):
    if (
        model is not None
        and hasattr(model, "e0_mean_by_z_core")
        and hasattr(model, "e0_std_by_z_core")
        and hasattr(model, "e0_count_by_z_core")
        and model.e0_count_by_z_core[z_abs, core_level].item() > 0
    ):
        return (
            float(model.e0_mean_by_z_core[z_abs, core_level].item()),
            float(model.e0_std_by_z_core[z_abs, core_level].item()),
        )
    return None, None


def _unnormalize_e0(value, data, dataset=None, model=None, prefer_model=False):
    z_abs = int(absorber_z_tensor(data).item())
    core_level = int(core_level_tensor(data).item())
    mean, std = _model_e0_stats(model, z_abs, core_level) if prefer_model else (None, None)
    if mean is None or std is None:
        mean, std = _dataset_e0_stats(dataset, z_abs, core_level)
    if mean is None or std is None:
        mean, std = _model_e0_stats(model, z_abs, core_level)
    if mean is None or std is None:
        return float(value)
    return float(value) * std + mean


def _stored_energy_origin(data, dataset=None, model=None):
    target = model.pred_E0_target
    value = data.E0.item() if target == "E0" else data.energy_origin_abs.item()
    if target in {"E0", "energy_origin"}:
        return _unnormalize_e0(value, data, dataset=dataset, model=model)
    if not np.isfinite(value):
        raise ValueError(f"stored {target} must be finite for absolute-axis plotting")
    return float(value)


def _resolve_plot_e0(data, e0_pred, model, dataset, inference_config):
    cfg = {**DEFAULT_INFERENCE_CONFIG, **(inference_config or {})}
    source = _inference_e0_source(cfg)
    if cfg.get("energy_axis", "relative") != "absolute":
        return None, cfg

    if source == "predicted":
        if e0_pred is not None:
            return _unnormalize_e0(
                e0_pred.item(),
                data,
                dataset=dataset,
                model=model,
                prefer_model=True,
            ), cfg
        raise ValueError(
            "validation plotting requested e0_source='predicted', but the model "
            "did not return an absolute-energy scalar. Train with model.pred_E0=true, use "
            "inference.energy_axis='relative', or use e0_source='stored' for "
            "datasets that carry energy_origin_abs metadata."
        )

    return _stored_energy_origin(data, dataset=dataset, model=model), cfg


def plot_spectra_comparison(
    energies, 
    spectrum_true, 
    spectrum_pred, 
    title=None, 
    ax=None, 
    show_legend=True
):
    """
    Plots a single comparison between true and predicted spectra.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(energies, spectrum_true, 'k-', lw=1.5, label='True', alpha=0.7)
    ax.plot(energies, spectrum_pred, 'r--', lw=1.2, label='Predicted')
    ax.fill_between(energies, spectrum_true, spectrum_pred, color='red', alpha=0.1)
    
    if title:
        ax.set_title(title, fontsize=10)
    
    ax.grid(alpha=0.3)
    if show_legend:
        ax.legend()
        
    return ax

def generate_validation_plots(
    model, 
    val_dataset, 
    energy_grid, 
    num_samples=6, 
    output_path="val_plots.png",
    device="cpu",
    inference_config=None,
):
    """
    Selects random samples from validation dataset, runs inference, and saves a grid plot.
    """
    if len(val_dataset) == 0:
        return
        
    n = min(num_samples, len(val_dataset))
    indices = random.sample(range(len(val_dataset)), n)
    
    model.eval()
    
    # Calculate grid size
    cols = 3 if n >= 3 else n
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows), constrained_layout=True)
    
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i in range(n):
        idx = indices[i]
        data = val_dataset[idx]
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long)
        data = data.to(device)
        native_energy_grid = getattr(data, "energy", None)
        use_native_mask = native_energy_grid is not None
        if use_native_mask:
            sample_energy_grid = energy_grid
        else:
            sample_energy_grid = energy_grid
        
        with torch.no_grad():
            spectra_pred, e0_pred = model.predict_spectra(data, sample_energy_grid)
            spectra_true = data.y
            target_mask = None
            if use_native_mask:
                spectra_true, target_mask = align_spectrum_to_grid(
                    native_energy_grid.to(device=data.y.device, dtype=data.y.dtype),
                    data.y,
                    sample_energy_grid.to(device=data.y.device, dtype=data.y.dtype),
                )
            metric_pred = spectra_pred.cpu().squeeze().numpy()
            metric_true = spectra_true.cpu().squeeze().numpy()
            if _validation_plot_in_raw_units(model):
                spectra_pred = unscale_spectra(data, spectra_pred, model=model)
                spectra_true = unscale_spectra(data, spectra_true, model=model)
            spectrum_pred = spectra_pred.cpu().squeeze().numpy()
            spectrum_true = spectra_true.cpu().squeeze().numpy()
            if target_mask is not None:
                mask_np = target_mask.cpu().squeeze().numpy().astype(bool)
                spectrum_true_for_plot = spectrum_true.copy()
                spectrum_true_for_plot[~mask_np] = np.nan
                if np.any(mask_np):
                    mse = np.mean((metric_true[mask_np] - metric_pred[mask_np])**2)
                else:
                    mse = np.nan
            else:
                spectrum_true_for_plot = spectrum_true
                mse = np.mean((metric_true - metric_pred)**2)
            energies = sample_energy_grid.cpu().squeeze().numpy()
        
        # Build title with optional absolute-origin information
        title = f"Val Index: {idx}\nMSE: {_format_mse(mse)}"
        
        e0_plot, axis_cfg = _resolve_plot_e0(
            data, e0_pred, model, val_dataset, inference_config
        )
        energies_plot = energies + e0_plot if e0_plot is not None else energies
        if e0_plot is not None:
            title += f"\nOrigin ({axis_cfg.get('e0_source', 'predicted')}): {e0_plot:.2f}"
        elif axis_cfg.get("energy_axis") == "absolute":
            title += "\nrelative axis (origin unavailable)"
        
        plot_spectra_comparison(
            energies_plot, 
            spectrum_true_for_plot,
            spectrum_pred, 
            title=title,
            ax=axes[i],
            show_legend=(i == 0)
        )
        
        if i % cols == 0: axes[i].set_ylabel("Absorption")
        if i >= (rows-1) * cols: axes[i].set_xlabel("Energy (eV)")

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Validation plots saved to {output_path}")
