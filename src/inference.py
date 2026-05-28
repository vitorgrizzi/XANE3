"""
Inference script for predicting XANES spectra from structure files.

Usage:
    python src/inference.py --checkpoint best_model.pt --structure structure.cif

Native-grid checkpoints use the checkpoint's global model grid by default.
Passing --emin and --emax overrides the output grid; direct readout requires the
checkpoint's processed bin count and configured span.
"""
import argparse
import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg') # Set non-interactive backend to prevent hanging on headless environments
import matplotlib.pyplot as plt
from ase.io import read
from src.model import XANES_E3GNN
from src.data import (
    XANESDataset,
    absorber_z_tensor,
    atoms_to_graph,
    core_level_tensor,
    normalize_pred_e0_target,
    normalize_per_spectrum_percentile,
    unscale_spectra,
)
from src.data.core_levels import (
    core_level_id_from_label,
    core_level_id_from_row,
    normalize_core_level_mapping,
)


DEFAULT_INFERENCE_CONFIG = {
    "energy_axis": "absolute",
    "e0_source": "predicted",
}
DEFAULT_SPECTRUM_NORMALIZATION = "edge_step"
VALID_E0_SOURCES = {"predicted", "stored"}
REQUIRED_CHECKPOINT_KEYS = (
    "model_state_dict",
    "model_config",
    "data_config",
    "spectrum_normalization",
    "inference_config",
)
REQUIRED_MODEL_CONFIG_KEYS = (
    "max_z",
    "num_layers",
    "lmax",
    "mul_0",
    "mul_1",
    "mul_2",
    "num_basis",
    "num_radial",
    "radial_basis_type",
    "basis_scales",
    "emin",
    "emax",
    "num_energy_points",
    "dropout",
    "global_bg",
    "spectrum_readout",
    "pred_E0",
    "pred_E0_target",
    "readout_moe_num_experts",
    "num_core_levels",
    "core_level_emb_dim",
    "equivariance_backend",
)
REQUIRED_DATA_CONFIG_KEYS = (
    "root",
    "dataset_path",
    "db_path",
    "backend",
    "on_disk_backend",
    "r_max",
    "energy_grid_mode",
    "spectrum_normalization",
    "spectrum_percentile",
    "spectrum_max_after_normalization",
    "filter_multiple_absorbers",
    "e0_filter_range",
    "require_e0_in_grid",
    "core_level_to_id",
    "core_level",
    "core_level_key",
)
REQUIRED_INFERENCE_CONFIG_KEYS = ("energy_axis", "e0_source")


def inference_e0_source(inference_config):
    cfg = {**DEFAULT_INFERENCE_CONFIG, **(inference_config or {})}
    e0_source = cfg.get("e0_source", "predicted")
    if e0_source not in VALID_E0_SOURCES:
        raise ValueError(
            f"Unknown inference e0_source: {e0_source!r}. Expected one of "
            "'predicted' or 'stored'."
        )
    return e0_source


def require_keys(mapping, name, keys):
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(
            f"{name} is missing current-schema keys {missing}. "
            "Regenerate the checkpoint with the current code."
        )


def load_model_weights(model, state_dict):
    model.load_state_dict(state_dict, strict=True)
    expected = 0 if model.pred_E0_target == "E0" else 1
    actual = int(model.pred_E0_target_id.item())
    if actual != expected:
        raise RuntimeError(
            "checkpoint scalar target does not match model.pred_E0_target: "
            f"state_id={actual}, config={model.pred_E0_target!r}"
        )


def load_model(checkpoint_path, device):
    """
    Loads the trained model and its configuration directly from a self-contained checkpoint.
    """
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a current-schema training dictionary")
    require_keys(checkpoint, "checkpoint", REQUIRED_CHECKPOINT_KEYS)
    state_dict = checkpoint['model_state_dict']
    model_config = checkpoint['model_config']
    data_config = checkpoint['data_config']
    spectrum_normalization = checkpoint['spectrum_normalization']
    inference_config = checkpoint['inference_config']
    require_keys(model_config, "checkpoint model_config", REQUIRED_MODEL_CONFIG_KEYS)
    require_keys(data_config, "checkpoint data_config", REQUIRED_DATA_CONFIG_KEYS)
    require_keys(inference_config, "checkpoint inference_config", REQUIRED_INFERENCE_CONFIG_KEYS)
    if "preprocessing" in data_config:
        raise ValueError(
            "checkpoint data_config uses the old nested preprocessing layout. "
            "Regenerate the checkpoint with the current flat data_config schema."
        )
    if data_config["spectrum_normalization"] != spectrum_normalization:
        raise ValueError(
            "checkpoint spectrum_normalization does not match data_config.spectrum_normalization"
        )
    print("Using model and data configuration from checkpoint.")

    # Initialize model with config parameters
    model = XANES_E3GNN(
        max_z=model_config['max_z'],
        num_layers=model_config['num_layers'],
        lmax=model_config['lmax'],
        mul_0=model_config['mul_0'],
        mul_1=model_config['mul_1'],
        mul_2=model_config['mul_2'],
        r_max=data_config['r_max'],
        num_basis=model_config['num_basis'],
        num_radial=model_config['num_radial'],
        radial_basis_type=model_config['radial_basis_type'],
        basis_scales=model_config['basis_scales'],
        emin=model_config['emin'],
        emax=model_config['emax'],
        num_energy_points=model_config['num_energy_points'],
        dropout=model_config['dropout'],
        global_bg=model_config['global_bg'],
        spectrum_readout=model_config['spectrum_readout'],
        pred_E0=model_config['pred_E0'],
        pred_E0_target=model_config['pred_E0_target'],
        readout_moe_num_experts=model_config['readout_moe_num_experts'],
        num_core_levels=model_config['num_core_levels'],
        core_level_emb_dim=model_config['core_level_emb_dim'],
        equivariance_backend=model_config['equivariance_backend'],
    )
    model_config["emin"] = float(model.emin)
    model_config["emax"] = float(model.emax)
    
    load_model_weights(model, state_dict)
    model.core_level_to_id = normalize_core_level_mapping(data_config["core_level_to_id"])
    model.core_level = data_config["core_level"]
    model.core_level_key = data_config["core_level_key"]
    model.spectrum_normalization = spectrum_normalization
    model.data_config = data_config
    model.inference_config = inference_config
    model.to(device)
    model.eval() # Set model to evaluation mode, turns dropout into identity
    
    return model, model_config, data_config, inference_config


def unnormalize_predicted_e0(model, e0_pred, data):
    """Convert a normalized predicted scalar target tensor back to eV."""
    if e0_pred is None:
        return None

    target_label = model.pred_E0_target
    z_abs = int(absorber_z_tensor(data).item())
    core_level = int(core_level_tensor(data).item())
    if model.e0_count_by_z_core[z_abs, core_level].item() == 0:
        raise ValueError(
            f"missing {target_label} normalization statistics for "
            f"absorber Z={z_abs}, core_level={core_level}"
        )
    mean = model.e0_mean_by_z_core[z_abs, core_level].item()
    std = model.e0_std_by_z_core[z_abs, core_level].item()
    return (e0_pred.item() * std) + mean


def resolve_energy_axis(
    energy_grid,
    inference_config,
    row_energy_origin_abs=None,
    row_E0=None,
    predicted_e0=None,
    pred_E0_target="energy_origin",
):
    """Return the requested plotting/saving energy axis and absolute origin used."""
    cfg = {**DEFAULT_INFERENCE_CONFIG, **(inference_config or {})}
    e0_source = inference_e0_source(cfg)
    if cfg.get("energy_axis") != "absolute":
        return energy_grid, None

    if e0_source == "predicted":
        if predicted_e0 is not None:
            return energy_grid + predicted_e0, predicted_e0
        raise ValueError(
            "inference requested e0_source='predicted', but the checkpoint does "
            "not provide a predicted absolute-energy scalar. Train with "
            "model.pred_E0=true, use "
            "energy_axis='relative', or use e0_source='stored' for DB rows that "
            "carry energy_origin_abs metadata."
        )

    target = normalize_pred_e0_target(pred_E0_target)
    stored_name = "E0" if target == "E0" else "energy_origin_abs"
    stored_origin = row_E0 if target == "E0" else row_energy_origin_abs
    if stored_origin is not None:
        stored_origin = float(stored_origin)
        if not np.isfinite(stored_origin):
            raise ValueError(f"stored {stored_name} must be finite for absolute-axis inference")
        return energy_grid + stored_origin, stored_origin

    raise ValueError(
        "inference requested e0_source='stored', but this sample does not carry "
        f"stored {stored_name} metadata. Use e0_source='predicted' with a "
        "checkpoint trained with model.pred_E0=true, or set energy_axis='relative'."
    )


def resolve_structure_energy_axis(
    energy_grid,
    inference_config,
    predicted_e0=None,
):
    """
    Resolve the energy axis for standalone structures that have no stored row origin.

    Standalone structures do not carry stored energy-origin metadata, so
    absolute-axis inference requires a checkpoint with a predicted scalar head.
    """
    energies, e0 = resolve_energy_axis(
        energy_grid,
        inference_config,
        predicted_e0=predicted_e0,
    )
    source = "predicted" if e0 is not None else None
    return energies, e0, source


def e0_label(inference_config):
    return inference_e0_source(inference_config)


def _format_energy_bounds(bounds):
    if bounds is None:
        return None
    return f"[{float(bounds[0]):.3f}, {float(bounds[1]):.3f}] eV"


def build_explicit_energy_grid(
    emin,
    emax,
    num_energy_points=None,
    energy_step=None,
    default_num_energy_points=None,
    allowed_bounds=None,
):
    """Build a user-requested relative inference grid, or return None."""
    if emin is None and emax is None:
        if energy_step is not None:
            raise ValueError("--de requires --emin and --emax to define the inference interval.")
        return None
    if emin is None or emax is None:
        raise ValueError("Both --emin and --emax are required to define an inference grid.")
    if num_energy_points is not None and energy_step is not None:
        raise ValueError("Use either --num_energy_points or --de, not both.")
    emin = float(emin)
    emax = float(emax)
    if emin >= emax:
        raise ValueError("--emin must be smaller than --emax.")
    if allowed_bounds is not None:
        allowed_emin, allowed_emax = map(float, allowed_bounds)
        if emin < allowed_emin or emax > allowed_emax:
            raise ValueError(
                f"Requested inference grid [{emin:.3f}, {emax:.3f}] eV must "
                f"fall within the checkpoint energy span "
                f"{_format_energy_bounds((allowed_emin, allowed_emax))}. "
                "Choose --emin and --emax inside the configured model.emin/model.emax range."
            )
    if energy_step is not None:
        energy_step = float(energy_step)
        if energy_step <= 0.0:
            raise ValueError("--de must be positive.")
        num_energy_points = int(round((emax - emin) / energy_step)) + 1
    elif num_energy_points is None:
        num_energy_points = default_num_energy_points

    if num_energy_points is None:
        raise ValueError("Either --num_energy_points, --de, or a checkpoint default point count is required.")
    num_energy_points = int(num_energy_points)
    if num_energy_points < 2:
        raise ValueError("--num_energy_points must be at least 2.")
    return np.linspace(emin, emax, int(num_energy_points), dtype=float)


def prediction_grid_for_sample(
    data_config,
    explicit_energy_grid=None,
    sample_label="sample",
    allowed_bounds=None,
    checkpoint_default_grid=None,
):
    """Resolve the relative grid used for prediction."""
    energy_grid_mode = data_config["energy_grid_mode"]
    if energy_grid_mode != "native":
        return explicit_energy_grid

    if explicit_energy_grid is not None:
        return explicit_energy_grid
    if checkpoint_default_grid is not None:
        return checkpoint_default_grid

    raise ValueError(
        f"Checkpoint was trained with data.energy_grid_mode='native', but {sample_label} "
        "does not provide a checkpoint default grid. Pass --emin and --emax "
        "(optionally --de or --num_energy_points) to choose the inference relative grid"
        + (
            f" within the checkpoint energy span {_format_energy_bounds(allowed_bounds)}."
            if allowed_bounds is not None
            else "."
        )
    )


def _checkpoint_energy_grid(model):
    return np.linspace(
        float(model.emin),
        float(model.emax),
        int(model.num_energy_points),
        dtype=float,
    )


def _support_pair_from_data(model, data):
    z_abs = int(absorber_z_tensor(data).item())
    if hasattr(data, "core_level"):
        core_level = int(core_level_tensor(data).item())
    elif int(model.num_core_levels or 0) == 0:
        core_level = 0
    else:
        raise ValueError("core_level is required to apply the training energy-support mask")
    return z_abs, core_level


def _resample_support_count(source_grid, source_count, target_grid):
    source_grid = np.asarray(source_grid, dtype=float)
    source_count = np.asarray(source_count, dtype=np.int64)
    target_grid = np.asarray(target_grid, dtype=float)
    if (
        target_grid.shape == source_grid.shape
        and np.allclose(target_grid, source_grid, rtol=0.0, atol=1e-6)
    ):
        return source_count.copy()

    right = np.searchsorted(source_grid, target_grid, side="left")
    right = np.clip(right, 0, source_grid.size - 1)
    left = np.clip(right - 1, 0, source_grid.size - 1)
    choose_right = np.abs(source_grid[right] - target_grid) < np.abs(target_grid - source_grid[left])
    nearest = np.where(choose_right, right, left)
    result = source_count[nearest].copy()
    result[(target_grid < source_grid[0]) | (target_grid > source_grid[-1])] = 0
    return result


def prediction_support_count(model, data, energy_grid):
    """Return per-bin training support counts for one inference graph."""
    if not hasattr(model, "energy_support_count_by_z_core"):
        raise ValueError("checkpoint does not store energy_support_count_by_z_core")

    z_abs, core_level = _support_pair_from_data(model, data)
    support_table = model.energy_support_count_by_z_core
    if z_abs < 0 or z_abs >= support_table.size(0):
        raise ValueError(f"absorber Z={z_abs} exceeds checkpoint support table")
    if core_level < 0 or core_level >= support_table.size(1):
        raise ValueError(f"core_level={core_level} exceeds checkpoint support table")

    source_count = support_table[z_abs, core_level].detach().cpu().numpy().astype(np.int64)
    if not np.any(source_count > 0):
        raise ValueError(
            "checkpoint has no training energy support for "
            f"absorber Z={z_abs}, core_level={core_level}"
        )

    target_grid = (
        energy_grid.detach().cpu().numpy()
        if torch.is_tensor(energy_grid)
        else np.asarray(energy_grid, dtype=float)
    )
    support_count = _resample_support_count(
        _checkpoint_energy_grid(model),
        source_count,
        target_grid,
    )
    if not np.any(support_count > 0):
        raise ValueError(
            "requested inference energy grid has no bins supported by the "
            f"training split for absorber Z={z_abs}, core_level={core_level}"
        )
    return support_count


def mask_unsupported_intensities(intensities, support_count):
    if support_count is None:
        return intensities
    support_count = np.asarray(support_count)
    masked = np.asarray(intensities, dtype=float).copy()
    if masked.shape != support_count.shape:
        raise ValueError(
            "support count shape does not match predicted intensity shape: "
            f"{support_count.shape} != {masked.shape}"
        )
    masked[support_count <= 0] = np.nan
    return masked


def normalize_target_xanes(E, mu, spectrum_normalization=DEFAULT_SPECTRUM_NORMALIZATION):
    if isinstance(spectrum_normalization, dict):
        mode = spectrum_normalization["spectrum_normalization"]
        percentile = spectrum_normalization["spectrum_percentile"]
        max_after_normalization = spectrum_normalization[
            "spectrum_max_after_normalization"
        ]
    else:
        mode = spectrum_normalization or DEFAULT_SPECTRUM_NORMALIZATION
        percentile = 99.0
        max_after_normalization = 2.0

    if mode == "edge_step":
        norm_xas, _ = XANESDataset.normalize_xanes(E=E, mu=mu)
    elif mode == "per_spectrum":
        norm_mu, _ = normalize_per_spectrum_percentile(
            mu,
            percentile=percentile,
            max_after_normalization=max_after_normalization,
        )
        norm_xas = np.column_stack([E, norm_mu])
    elif mode in {"per_element", "none"}:
        norm_xas = np.column_stack([E, mu])
    else:
        raise ValueError(f"Unknown spectrum_normalization: {mode}")
    return norm_xas


def predict(
    model,
    atoms,
    r_max,
    device,
    num_energy_points=100,
    energy_grid=None,
    core_level_id=None,
    apply_energy_support_mask=False,
):
    """Predicts the spectrum for an ASE Atoms object."""
    # Convert Atoms to PyG Data
    data = atoms_to_graph(atoms, r_max=r_max)
    if model.num_core_levels > 0:
        if core_level_id is None:
            raise ValueError(
                "This checkpoint requires core_level conditioning. Pass --core_level "
                "for structure inference, or use database rows with edge/core_level metadata."
            )
        data.core_level = torch.tensor([int(core_level_id)], dtype=torch.long)
    
    # Add dummy batch attribute
    data.batch = torch.zeros(data.num_nodes, dtype=torch.long)
    data = data.to(device)
    
    with torch.no_grad():
        if energy_grid is None:
            grid_points = (
                model.num_energy_points
                if model.spectrum_readout == "direct"
                else num_energy_points
            )
            energy_grid = torch.linspace(
                model.emin,
                model.emax,
                grid_points,
                device=device
            )
        else:
            energy_grid = torch.as_tensor(energy_grid, dtype=torch.float, device=device)
        
        spectrum, e0 = model.predict_spectra(data, energy_grid)
        spectrum = unscale_spectra(data, spectrum, model=model)
        support_count = (
            prediction_support_count(model, data, energy_grid)
            if apply_energy_support_mask
            else None
        )
        
        e0_val = unnormalize_predicted_e0(model, e0, data)
        intensities = spectrum.squeeze().cpu().numpy()
        intensities = mask_unsupported_intensities(intensities, support_count)
            
        return energy_grid.cpu().numpy(), intensities, e0_val, support_count

def tag_absorber_atoms(atoms, args):
    """Applying given absorber tags or Z filters to an Atoms object."""
    tags = np.zeros(len(atoms), dtype=int)
    if args.absorber_z is not None:
        z_array = atoms.get_atomic_numbers()
        indices = np.where(z_array == args.absorber_z)[0]
        if len(indices) > 0:
            tags[indices] = 1
    if args.tag_absorbers is not None:
        tags[args.tag_absorbers] = 1
    
    if args.absorber_z is not None or args.tag_absorbers is not None:
        atoms.set_tags(tags)

def plot_spectrum(energies, intensities, title, output_path, target_xanes=None):
    """Plots the predicted (and optionally target) spectrum."""
    plt.figure(figsize=(8, 5))
    plt.plot(energies, intensities, lw=2, color='navy', label='Predicted')
    plt.xlabel("Energy (eV)")
    plt.ylabel("Intensity (a.u.)")
    
    # Limit x-axis to predicted energies
    plt.xlim(energies.min(), energies.max())
    
    mse_text = ""
    if target_xanes is not None:
        try:
            plt.plot(target_xanes[:, 0], target_xanes[:, 1], lw=1.5, color='darkorange', alpha=0.8, linestyle='--', label='Target')
            plt.legend()
            
            # Calculate MSE over the predicted range
            valid = (energies >= target_xanes[0, 0]) & (energies <= target_xanes[-1, 0])
            valid = valid & np.isfinite(intensities)
            if np.any(valid):
                target_interp = np.interp(energies[valid], target_xanes[:, 0], target_xanes[:, 1])
                mse = np.mean((intensities[valid] - target_interp)**2)
                mse_text = f" (MSE: {mse:.4f})"
        except Exception:
            pass # ignore plotting target if it's malformed
            
    plt.title(title + mse_text)
    plt.grid(alpha=0.3)
    plt.savefig(output_path)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Predict XANES spectrum for a structure or a database.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--structure", type=str, help="Path to structure file (CIF, POSCAR, XYZ)")
    parser.add_argument("--db", type=str, help="Path to ASE SQLite database for batch inference")
    parser.add_argument("--plot_db", action="store_true", help="Generate and save a PNG plot for each database item")
    parser.add_argument("--output", type=str, default="prediction.png", help="Path to save the plot or NPZ results")
    parser.add_argument("--tag_absorbers", type=int, nargs='+', help="Specific indices of absorber atoms (set tag=1)")
    parser.add_argument("--absorber_z", type=int, help="Atomic number (Z) of absorbers to auto-tag")
    parser.add_argument("--core_level", type=str, help="Spectroscopy core level for structure inference, e.g. K, L1, L2, or L3")
    parser.add_argument("--emin", type=float, help="Minimum relative energy for an explicit inference grid")
    parser.add_argument("--emax", type=float, help="Maximum relative energy for an explicit inference grid")
    parser.add_argument("--num_energy_points", type=int, help="Number of points for the inference grid")
    parser.add_argument("--de", "--dE", dest="energy_step", type=float, help="Approximate energy spacing in eV for the inference grid")
    
    args = parser.parse_args()
    
    if not args.structure and not args.db:
        parser.error("At least one of --structure or --db must be provided.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print(f"Loading model from {args.checkpoint}...")
    model, model_config, data_config, inference_config = load_model(args.checkpoint, device)
    structure_core_level_id = None
    if model.num_core_levels > 0:
        if args.structure and args.core_level is None:
            parser.error("This checkpoint requires --core_level for structure inference.")
        if args.core_level is not None:
            try:
                structure_core_level_id = core_level_id_from_label(
                    args.core_level,
                    model.core_level_to_id,
                )
            except ValueError as exc:
                parser.error(str(exc))
    
    # Configuration aliases
    r_max = data_config['r_max']
    default_num_e_points = model_config['num_energy_points']
    num_e_points = (
        args.num_energy_points
        if args.num_energy_points is not None
        else default_num_e_points
    )
    if num_e_points < 2:
        parser.error("--num_energy_points must be at least 2.")
    checkpoint_energy_bounds = (model_config['emin'], model_config['emax'])
    checkpoint_default_grid = np.linspace(
        model_config["emin"],
        model_config["emax"],
        int(default_num_e_points),
        dtype=float,
    )
    try:
        explicit_energy_grid = build_explicit_energy_grid(
            args.emin,
            args.emax,
            num_energy_points=args.num_energy_points,
            energy_step=args.energy_step,
            default_num_energy_points=default_num_e_points,
            allowed_bounds=checkpoint_energy_bounds,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if explicit_energy_grid is not None:
        num_e_points = len(explicit_energy_grid)
        if model_config["spectrum_readout"] == "direct":
            if num_e_points != int(default_num_e_points) or not np.allclose(
                [explicit_energy_grid[0], explicit_energy_grid[-1]],
                [model_config["emin"], model_config["emax"]],
                rtol=0.0,
                atol=1e-6,
            ):
                parser.error(
                    "Direct spectrum readout is tied to the checkpoint's processed "
                    "energy bins. Use the checkpoint grid "
                    f"[{model_config['emin']}, {model_config['emax']}] with "
                    f"{default_num_e_points} points."
                )
    elif (
        model_config["spectrum_readout"] == "direct"
        and args.num_energy_points is not None
        and int(args.num_energy_points) != int(default_num_e_points)
    ):
        parser.error(
            "Direct spectrum readout is tied to the checkpoint's "
            f"model.num_energy_points={default_num_e_points}; omit --num_energy_points "
            "or pass --emin/--emax with the same point count."
        )
    apply_energy_support_mask = data_config["energy_grid_mode"] == "native"

    # CASE 1: Single structure file
    if args.structure:
        print(f"Reading structure from {args.structure}...")
        atoms = read(args.structure)
        tag_absorber_atoms(atoms, args)
        
        print("Running inference...")
        try:
            prediction_grid = prediction_grid_for_sample(
                data_config,
                explicit_energy_grid=explicit_energy_grid,
                sample_label="standalone structure",
                allowed_bounds=checkpoint_energy_bounds,
                checkpoint_default_grid=checkpoint_default_grid,
            )
            energies, intensities, e0_pred, support_count = predict(
                model,
                atoms,
                r_max,
                device,
                num_e_points,
                energy_grid=prediction_grid,
                core_level_id=structure_core_level_id,
                apply_energy_support_mask=apply_energy_support_mask,
            )
            if support_count is not None:
                masked_bins = int(np.count_nonzero(support_count <= 0))
                if masked_bins:
                    print(f"Masked {masked_bins} unsupported native-grid energy bins.")
            energies_plot, e0_plot, e0_plot_source = resolve_structure_energy_axis(
                energies,
                inference_config,
                predicted_e0=e0_pred,
            )
            if e0_plot is not None:
                title = f"Predicted XANES (energy origin {e0_plot_source}: {e0_plot:.2f} eV): {os.path.basename(args.structure)}"
            else:
                title = f"Predicted XANES Spectrum: {os.path.basename(args.structure)}"
                
            plot_spectrum(energies_plot, intensities, title, args.output)
            print(f"Prediction saved to {args.output}")
        except ValueError as e:
            tip = ""
            if "absorber" in str(e).lower() or "tag" in str(e).lower():
                tip = "\nTip: Ensure absorber atoms are tagged (tag=1)."
            print(f"Error: {e}{tip}")

    # CASE 2: ASE Database batch inference
    elif args.db:
        from ase.db import connect
        print(f"Processing database: {args.db}")
        results = []
        plot_dir = "db_predictions"
        if args.plot_db:
            os.makedirs(plot_dir, exist_ok=True)

        with connect(args.db) as db:
            for row in db.select():
                atoms = row.toatoms()
                tag_absorber_atoms(atoms, args)
                
                try:
                    res_dict = {
                        'id': row.id,
                        'source': row.get('source', 'unknown')
                    }

                    target = row.data.get('xanes', None)
                    prediction_grid = prediction_grid_for_sample(
                        data_config,
                        explicit_energy_grid=explicit_energy_grid,
                        sample_label=f"DB row {row.id}",
                        allowed_bounds=checkpoint_energy_bounds,
                        checkpoint_default_grid=checkpoint_default_grid,
                    )
                    core_level_id = None
                    if model.num_core_levels > 0:
                        if model.core_level is not None:
                            core_level_id = core_level_id_from_label(
                                model.core_level,
                                model.core_level_to_id,
                            )
                        else:
                            core_level_id = core_level_id_from_row(
                                row,
                                model.core_level_to_id,
                                key=model.core_level_key,
                            )

                    energies, intensities, e0_pred, support_count = predict(
                        model,
                        atoms,
                        r_max,
                        device,
                        num_e_points,
                        energy_grid=prediction_grid,
                        core_level_id=core_level_id,
                        apply_energy_support_mask=apply_energy_support_mask,
                    )
                    row_energy_origin_abs = row.get('energy_origin_abs')
                    row_E0 = row.get('E0')
                    energies_plot, e0_plot = resolve_energy_axis(
                        energies,
                        inference_config,
                        row_energy_origin_abs=row_energy_origin_abs,
                        row_E0=row_E0,
                        predicted_e0=e0_pred,
                        pred_E0_target=model.pred_E0_target,
                    )
                    if e0_pred is not None:
                        pred_key = (
                            "E0_pred"
                            if model.pred_E0_target == "E0"
                            else "energy_origin_abs_pred"
                        )
                        res_dict[pred_key] = e0_pred
                    if e0_plot is not None:
                        e0_plot_source = e0_label(inference_config)
                        title = f"Predicted XANES (energy origin {e0_plot_source}: {e0_plot:.2f} eV): DB ID {row.id}"
                        res_dict['energy_origin_abs'] = e0_plot
                        res_dict['energy_origin_source'] = e0_plot_source
                    else:
                        title = f"Predicted XANES Spectrum: DB ID {row.id}"
                        
                    res_dict['energies'] = energies_plot
                    res_dict['intensities'] = intensities
                    if support_count is not None:
                        res_dict['energy_support_count'] = support_count
                        res_dict['energy_support_mask'] = support_count > 0
                    results.append(res_dict)
                    
                    if args.plot_db:
                        if target is not None:
                            try:
                                target = np.asarray(target)
                                if target.ndim == 2:
                                    # Normalize target XANES using the same logic as training
                                    idx = np.argsort(target[:, 0])
                                    E_raw, mu_raw = target[idx, 0], target[idx, 1]
                                    target = normalize_target_xanes(
                                        E_raw, mu_raw, data_config
                                    )
                                    if e0_plot is not None:
                                        target = target.copy()
                                        target[:, 0] += e0_plot
                            except Exception as n_err:
                                print(f"Warning: normalization of target failed for row {row.id}: {n_err}")
                                
                        out_path = os.path.join(plot_dir, f"prediction_id_{row.id}.png")
                        plot_spectrum(energies_plot, intensities, title, out_path, target)

                except Exception as e:
                    print(f"Skipping row {row.id}: {e}")

        if results:
            out_path = args.output if args.output.endswith('.npz') else "predictions.npz"
            np.savez(out_path, results=results)
            print(f"Saved {len(results)} predictions to {out_path}")
            if args.plot_db:
                print(f"Generated {len(results)} plots in '{plot_dir}/'")
        else:
            print("No predictions generated.")

if __name__ == "__main__":
    main()
