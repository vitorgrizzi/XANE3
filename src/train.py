import os
import time
import math
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.optim as optim
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import wandb
from accelerate import Accelerator
from src.model import XANES_E3GNN
from src.loss import SpectrumLoss
from src.data.dataset import build_xanes_dataset, xanes_processed_file_name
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
    return allow_tf32


def get_gpu_memory():
    if torch.cuda.is_available():
        # returns memory in GB
        return torch.cuda.max_memory_allocated() / 1024**3
    return 0


def resolve_batch_energy_grid(data, fallback_energy_grid):
    """Use native per-graph energy grids when the dataset provides them."""
    energy = getattr(data, "energy", None)
    if energy is not None:
        return energy
    return fallback_energy_grid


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
    resolved = OmegaConf.to_container(data_config, resolve=True)
    for key in ("train_indices_path", "val_indices_path", "final_val_indices_path"):
        if resolved.get(key):
            resolved[key] = hydra.utils.to_absolute_path(resolved[key])
    return resolved


def resolve_on_disk_graph_cache_path(graph_cache_path, root_path, db_path, cfg):
    graph_cache_path = hydra.utils.to_absolute_path(graph_cache_path)
    if db_path is not None:
        raise ValueError(
            "data.db_path is for the raw ASE database and must be null when "
            "data.graph_cache_path points directly to a processed graph cache."
        )
    if not os.path.exists(graph_cache_path):
        raise FileNotFoundError(f"Processed graph cache not found: {graph_cache_path}")

    processed_dir = os.path.dirname(graph_cache_path)
    if os.path.basename(processed_dir) != "processed":
        raise ValueError(
            "data.graph_cache_path must point to a file inside the dataset "
            f"processed/ directory, got: {graph_cache_path}"
        )

    expected_name = xanes_processed_file_name(
        dataset_backend="on_disk",
        r_max=cfg.data.r_max,
        emin=cfg.model.emin,
        emax=cfg.model.emax,
        num_energy_points=cfg.model.num_energy_points,
        spectrum_normalization=cfg.data.get("spectrum_normalization", "edge_step"),
        energy_grid_mode=cfg.data.get("energy_grid_mode", "fixed"),
        require_e0_in_grid=cfg.data.get("require_e0_in_grid", True),
    )
    if os.path.basename(graph_cache_path) != expected_name:
        raise ValueError(
            "data.graph_cache_path does not match the configured graph-cache "
            f"parameters. Expected a file named {expected_name!r}, got "
            f"{os.path.basename(graph_cache_path)!r}."
        )

    return os.path.dirname(processed_dir), None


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


def validate(model, loader, criterion, device, energy_grid, accelerator):
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_grad = 0.0
    total_lap = 0.0
    total_e0 = 0.0
    total_graphs = 0
    # No need to compute gradients for validation
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            batch_energy_grid = resolve_batch_energy_grid(data, energy_grid)
            spectra_pred, e0_pred = model(data, batch_energy_grid, return_spectra=True)
            loss, mse, grad_loss, lap_loss, e0_loss = criterion(spectra_pred, data.y, batch_energy_grid, e0_pred, data.E0.view(-1, 1))
            n_graphs = data.num_graphs
            total_loss += loss.item() * n_graphs
            total_mse += mse.item() * n_graphs
            total_grad += grad_loss.item() * n_graphs
            total_lap += lap_loss.item() * n_graphs
            total_e0 += (e0_loss.item() if isinstance(e0_loss, torch.Tensor) else e0_loss) * n_graphs
            total_graphs += n_graphs

    metrics = torch.tensor([total_loss, total_mse, total_grad, total_lap, total_e0, total_graphs], device=device)
    metrics = accelerator.reduce(metrics, reduction="sum")
    
    n = metrics[5].item()
    if n == 0: n = 1
    return metrics[0].item() / n, metrics[1].item() / n, metrics[2].item() / n, metrics[3].item() / n, metrics[4].item() / n


def format_metric_line(label, metrics):
    loss, mse, grad, lap, e0 = metrics
    return (
        f"{label}: loss={loss:.6f}, mse={mse:.6f}, "
        f"grad={grad:.6f}, lap={lap:.6f}, e0={e0:.6f}"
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


def apply_loss_annealing(criterion, config, epoch, global_step, steps_per_epoch, step_based):
    max_lambda_grad = config.get('lambda_grad', 0.0)
    max_lambda_lap = config.get('lambda_lap', 0.0)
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
    max_steps=None,
):
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_grad = 0.0
    total_lap = 0.0
    total_e0 = 0.0
    total_graphs = 0
    steps_ran = 0
    grad_clip = config.get('grad_clip')
    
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

        batch_data = batch_data.to(device)
        optimizer.zero_grad(set_to_none=True) # erases gradients from previous step (pytorch accumulates gradients by default)

        batch_energy_grid = resolve_batch_energy_grid(batch_data, energy_grid)
        spectra_pred, e0_pred = model(batch_data, batch_energy_grid, return_spectra=True)
        loss, mse, grad_loss, lap_loss, e0_loss = criterion(spectra_pred, batch_data.y, batch_energy_grid, e0_pred, batch_data.E0.view(-1, 1))
        
        # Backpropagate loss through computational graph to fill .grad attribute of model parameter tensors
        accelerator.backward(loss) 

        # Gradient clipping to prevent exploding gradients
        if grad_clip is not None:
            accelerator.clip_grad_norm_(model.parameters(), grad_clip)

        # Update model parameters with the gradients stored in .grad attribute computed by backpropagation
        optimizer.step() 
        
        # The loss returned is the average over the batch (MSE with reduction='mean'), 
        # so we multiply by the number of graphs in the batch to get the total batch loss
        n_graphs = batch_data.num_graphs
        total_loss += loss.item() * n_graphs
        total_mse += mse.item() * n_graphs
        total_grad += grad_loss.item() * n_graphs
        total_lap += lap_loss.item() * n_graphs
        total_e0 += (e0_loss.item() if isinstance(e0_loss, torch.Tensor) else e0_loss) * n_graphs
        total_graphs += n_graphs
        global_step += 1
        steps_ran += 1
        
    metrics = torch.tensor([total_loss, total_mse, total_grad, total_lap, total_e0, total_graphs], device=device)
    metrics = accelerator.reduce(metrics, reduction="sum")
    
    n = metrics[5].item()
    if n == 0: n = 1
    return (
        metrics[0].item() / n,
        metrics[1].item() / n,
        metrics[2].item() / n,
        metrics[3].item() / n,
        metrics[4].item() / n,
        global_step,
        steps_ran,
    )


def run_training(
    model,
    train_loader,
    val_loader,
    config,
    accelerator,
    final_val_loader=None,
    model_config=None,
    data_config=None,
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
        model_config: Dictionary containing model hyperparameters for self-contained checkpoints.
    """
    device = accelerator.device

    # AdamW optimizer with optional weight decay (equivalent to L2 regularization)
    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config.get('weight_decay', 0.01))

    # Reduce LR by half if validation loss doesn't decrease for patience//2 epochs
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=config['patience'] // 2
    )
    # Note: ReduceLROnPlateau requires a metric to step, so it should intentionally 
    #       NOT be passed to accelerator.prepare(). We will step it manually.

    criterion = config['criterion']
    energy_grid = config['energy_grid']
    
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    start_epoch = 0
    global_step = 0
    save_path = config.get('save_path')
    log_path = config.get('log_path')
    load_path = config.get('load_path')

    # Constants for logging
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_mem_gb = torch.cuda.memory_allocated(device) / 1024**3 if torch.cuda.is_available() and str(device).startswith('cuda') else 0

    # Load checkpoint if provided
    if load_path and os.path.exists(load_path):
        if accelerator.is_main_process:
            print(f"Loading checkpoint from {load_path}")
        checkpoint = torch.load(load_path, map_location=device)
        
        # Checkpoint is a dict with 'model_state_dict'
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch']
        global_step = checkpoint.get('global_step', 0)
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        if accelerator.is_main_process:
            print(f"Resuming training from epoch {start_epoch + 1}, step {global_step}")

    if final_val_loader is None:
        model, optimizer, train_loader, val_loader = accelerator.prepare(
            model, optimizer, train_loader, val_loader
        )
    else:
        model, optimizer, train_loader, val_loader, final_val_loader = accelerator.prepare(
            model, optimizer, train_loader, val_loader, final_val_loader
        )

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
                f.write(f"Validation Batch Size Per Process: {config.get('inference_batch_size', config['batch_size'])}\n")
                f.write(f"Validation DataLoader Workers Per Process: {config.get('inference_num_workers', 'training default')}\n")
                f.write(f"Max Epochs: {config['epochs']}\n")
                f.write(f"Max Steps: {max_steps if max_steps is not None else 'disabled'}\n")
                f.write(f"Steps Per Epoch: {steps_per_epoch}\n")
                if resolved_warmup_steps is not None:
                    f.write(f"Warmup Steps: {resolved_warmup_steps}\n")
                    f.write(f"Fade Steps: {resolved_fade_steps}\n")
                f.write(f"Patience: {config['patience']}\n")
                f.write(f"Mixed Precision: {config.get('mixed_precision', 'no')}\n")
                f.write(f"Allow TF32: {config.get('allow_tf32', False)}\n")
                f.write(f"Train Graphs: {config.get('train_size', 'unknown')}\n")
                f.write(f"Validation Graphs: {config.get('val_size', 'unknown')}\n")
                f.write(f"Final Validation Graphs: {config.get('final_val_size', 0)}\n")
                f.write(f"Number of Parameters: {num_params/1e6:.2f}M\n")
                f.write(f"Model GPU Memory: {model_mem_gb:.4f} GB\n")
                f.write("-" * 40 + "\n")
                f.write(f"{'Epoch':<8} {'Step':<10} {'Train Loss':<12} {'Val Loss':<12} {'T MSE':<12} {'V MSE':<12} {'T Grad MSE':<12} {'V Grad MSE':<12} {'T Lap MSE':<12} {'V Lap MSE':<12} {'T E0':<10} {'V E0':<10} {'LR':<10} {'GPU (GB)':<10} {'Time (m)':<10}\n")
                f.write("-" * 182 + "\n")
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
             
        train_loss, train_mse, train_grad, train_lap, train_e0, global_step, steps_ran = train_epoch(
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
        ) 
        if steps_ran == 0:
            break
        optimizer.zero_grad(set_to_none=True)
        val_loss, val_mse, val_grad, val_lap, val_e0 = validate(model, val_loader, criterion, device, energy_grid, accelerator)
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
            print(
                f"Epoch {epoch+1}/{total_epochs}{step_text} | "
                f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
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
                    "train_e0": train_e0,
                    "val_e0": val_e0,
                    "lambda_grad": criterion.lambda_grad,
                    "lambda_lap": criterion.lambda_lap,
                    "lr": current_lr,
                    "gpu_mem_gb": get_gpu_memory(),
                    "epoch_time_min": epoch_time_min
                })
                
            # Log to local text file
            if log_path:
                gpu_mem = get_gpu_memory()
                with open(log_path, 'a') as f:
                    f.write(
                        f"{epoch+1:<8} {global_step:<10} {train_loss:<12.4f} {val_loss:<12.4f} "
                        f"{train_mse:<12.4f} {val_mse:<12.4f} {train_grad:<12.4f} {val_grad:<12.4f} "
                        f"{train_lap:<12.4f} {val_lap:<12.4f} {train_e0:<10.4f} {val_e0:<10.4f} {current_lr:<10.2e} {gpu_mem:<10.2f} {epoch_time_min:<10.2f}\n"
                    )
            
        # Checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            if save_path and accelerator.is_main_process:
                # Use Accelerate's helper to get the unwrapped state dict cleanly
                state_dict = accelerator.get_state_dict(model)
                torch.save({
                    'epoch': epoch + 1,
                    'global_step': global_step,
                    'model_state_dict': state_dict,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_loss': best_val_loss,
                    'model_config': model_config,
                    'data_config': data_config,
                    'spectrum_normalization': (data_config or {}).get('spectrum_normalization', 'edge_step'),
                    'inference_config': inference_config,
                    'run_dir': config.get('run_dir'),
                }, save_path)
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
            accelerator.unwrap_model(model).load_state_dict(checkpoint["model_state_dict"])
            final_source = f"best checkpoint: {save_path}"
        accelerator.wait_for_everyone()
        optimizer.zero_grad(set_to_none=True)
        final_metrics = validate(
            model, final_val_loader, criterion, device, energy_grid, accelerator
        )
        if accelerator.is_main_process:
            line = format_metric_line("Final validation", final_metrics)
            print(f"{line} ({final_source})")
            if log_path:
                with open(log_path, "a") as f:
                    f.write("-" * 170 + "\n")
                    f.write(f"{line} | Source: {final_source}\n")


def main(cfg: DictConfig):
    mixed_precision = normalize_mixed_precision(cfg.training.get('mixed_precision', 'no'))
    allow_tf32 = configure_torch_backends(cfg.training.get('allow_tf32', True))
    accelerator = Accelerator(mixed_precision=mixed_precision)
    root_path = hydra.utils.to_absolute_path(cfg.data.root)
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
    db_path = hydra.utils.to_absolute_path(cfg.data.get('db_path')) if cfg.data.get('db_path') else None
    proc_path = hydra.utils.to_absolute_path(cfg.data.get('processed_path')) if cfg.data.get('processed_path') else None
    graph_cache_path = cfg.data.get('graph_cache_path')
    dataset_backend = cfg.data.get('dataset_backend', None)
    if dataset_backend is None:
        dataset_backend = 'on_disk' if graph_cache_path else ('in_memory' if proc_path else 'on_disk')
    if graph_cache_path:
        if dataset_backend != 'on_disk':
            raise ValueError("data.graph_cache_path is only supported with dataset_backend='on_disk'")
        root_path, db_path = resolve_on_disk_graph_cache_path(
            graph_cache_path, root_path, db_path, cfg
        )

    dataset = build_xanes_dataset(
        dataset_backend=dataset_backend,
        on_disk_backend=cfg.data.get('on_disk_backend', 'sqlite'),
        root=root_path,
        db_path=db_path,
        processed_path=proc_path,
        r_max=cfg.data.r_max,
        emin=cfg.model.emin,
        emax=cfg.model.emax,
        num_energy_points=cfg.model.num_energy_points,
        energy_grid_mode=cfg.data.get('energy_grid_mode', 'fixed'),
        preprocess=cfg.data.get('preprocess', False),
        filter_multiple_absorbers=cfg.data.get('filter_multiple_absorbers', False),
        e0_filter_range=cfg.data.get('e0_filter_range', None),
        require_e0_in_grid=cfg.data.get('require_e0_in_grid', True),
        spectrum_normalization=cfg.data.get('spectrum_normalization', 'edge_step'),
        normalize_e0=cfg.model.get('pred_E0', False),
    )
    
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

    inference_cfg = cfg.get('inference') or {}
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
        r_max=cfg.data.r_max,
        num_basis=cfg.model.num_basis,
        num_radial=cfg.model.num_radial,
        radial_basis_type=cfg.model.get('radial_basis_type', 'bessel'),
        basis_scales=cfg.model.basis_scales,
        emin=cfg.model.emin,
        emax=cfg.model.emax,
        dropout=cfg.model.get('dropout', 0.1),
        global_bg=cfg.model.get('global_bg', True),
        pred_E0=cfg.model.get('pred_E0', False)
    ).to(device)
    model.spectrum_normalization = cfg.data.get('spectrum_normalization', 'edge_step')
    
    if cfg.model.get('pred_E0', False) and hasattr(dataset, 'e0_mean'):
        model.e0_mean.fill_(dataset.e0_mean)
        model.e0_std.fill_(dataset.e0_std)

    
    # Optimization & Criterion parameters
    lambda_grad = cfg.training.get('lambda_grad', 0.5)
    lambda_lap = cfg.training.get('lambda_lap', 0.0)
    lambda_e0 = cfg.training.get('lambda_e0', 1.0)
    criterion = SpectrumLoss(lambda_grad=lambda_grad, lambda_lap=lambda_lap, lambda_e0=lambda_e0)
    energy_grid = torch.linspace(cfg.model.emin, cfg.model.emax, cfg.model.num_energy_points).to(device)
    
    config = {
        'lr': cfg.training.lr,
        'batch_size': cfg.training.batch_size,
        'inference_batch_size': inference_batch_size,
        'inference_num_workers': inference_num_workers,
        'epochs': cfg.training.epochs,
        'number_of_steps': cfg.training.get('number_of_steps'),
        'criterion': criterion,
        'energy_grid': energy_grid,
        'save_path': resolve_run_artifact_path(cfg.training.save_path, run_dir) if cfg.training.save_path else None,
        'load_path': hydra.utils.to_absolute_path(cfg.training.load_path) if cfg.training.get('load_path') else None,
        'log_path': resolve_run_artifact_path(cfg.training.log_path, run_dir) if cfg.training.get('log_path') else None,
        'run_dir': run_dir,
        'validation_plot_dir': os.path.join(run_dir, "validation_plots"),
        'patience': cfg.training.patience,
        'grad_clip': cfg.training.grad_clip,
        'weight_decay': cfg.training.get('weight_decay', 0.01),
        'device': device,
        'lambda_grad': cfg.training.get('lambda_grad', 0.0),
        'lambda_lap': cfg.training.get('lambda_lap', 0.0),
        'use_loss_annealing': cfg.training.get('use_loss_annealing', False),
        'warmup_epochs': cfg.training.get('warmup_epochs', 0),
        'fade_epochs': cfg.training.get('fade_epochs', 1),
        'warmup_steps': cfg.training.get('warmup_steps'),
        'fade_steps': cfg.training.get('fade_steps'),
        'mixed_precision': mixed_precision,
        'allow_tf32': allow_tf32,
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'final_val_size': len(final_val_dataset) if final_val_dataset is not None else 0,
    }
    
    # Run Training
    run_training(
        model, train_loader, val_loader, config, accelerator,
        final_val_loader=final_val_loader,
        model_config=OmegaConf.to_container(cfg.model, resolve=True),
        data_config=OmegaConf.to_container(cfg.data, resolve=True),
        inference_config=OmegaConf.to_container(cfg.get('inference', {}), resolve=True),
    )

    # Post-training evaluation plots
    num_samples = cfg.training.get('num_val_samples', 0)
    if accelerator.is_main_process and num_samples > 0 and config['save_path'] and os.path.exists(config['save_path']):
        print(f"\nTraining finished. Generating {num_samples} validation plots...")
        try:
            # Reload the best model to ensure we plot the best results
            checkpoint = torch.load(config['save_path'], map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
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
                inference_config=OmegaConf.to_container(cfg.get('inference', {}), resolve=True),
            )
        except Exception as e:
            print(f"Warning: Could not generate validation plots: {e}")

if __name__ == "__main__":
    import argparse
    from hydra import initialize_config_dir, compose
    
    parser = argparse.ArgumentParser(description="Train XANES E3GNN model.")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/config.yaml", 
        help="Path to the config.yaml file."
    )
    args = parser.parse_args()
    
    # Resolve paths
    config_path = os.path.abspath(args.config)
    config_dir = os.path.dirname(config_path)
    config_name = os.path.basename(config_path).replace(".yaml", "").replace(".yml", "")
    
    # Initialize Hydra from the directory of the provided config file
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=config_name)
        main(cfg)
