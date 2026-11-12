"""
Configuration dataclasses for model and training hyperparameters.
"""
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir


def load_training_config(path, overrides=None):
    """Compose inherited YAML configs and CLI overrides without running a job."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with initialize_config_dir(config_dir=str(path.parent), version_base=None):
        return compose(config_name=path.stem, overrides=list(overrides or []))

@dataclass
class ModelConfig:
    """Configuration for XANES_E3GNN architecture."""
    max_z: int = 100
    num_layers: int = 4
    lmax: int = 2
    mul_0: int = 64
    mul_1: int = 32
    mul_2: int = 16
    r_max: float = 5.0
    num_basis: int = 128
    num_radial: int = 10
    basis_scales: List[float] = field(default_factory=lambda: [0.1, 0.5, 1.0])
    emin: float = -10.0
    emax: float = 50.0
    num_energy_points: int = 150
    spectrum_readout: str = "gaussian"
    pred_E0: bool = False
    pred_E0_target: str = "energy_origin"
    readout_moe_num_experts: int = 1
    num_core_levels: int = 0
    core_level_emb_dim: int = 8
    equivariance_backend: str = "e3nn"


@dataclass
class TrainingConfig:
    """Configuration for the training loop."""
    lr: float = 1e-3
    batch_size: int = 4
    epochs: int = 100
    number_of_steps: Optional[int] = None
    lambda_grad: float = 11.0
    lambda_lap: float = 8.0
    lambda_e0: float = 1.0
    normalize_derivative_losses: bool = True
    derivative_reference_de: Optional[float] = (100.0 - (-30.0)) / (150 - 1)
    patience: int = 15
    grad_clip: float = 5.0
    warmup_steps: Optional[int] = None
    fade_steps: Optional[int] = None
    mixed_precision: str = "bf16"
    allow_tf32: bool = True
    run_dir: Optional[str] = None
    save_path: Optional[str] = "best_model.pt"
    device: Optional[str] = None  # auto-detect if None

    def get_device(self) -> torch.device:
        if self.device is not None:
            return torch.device(self.device)
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_from_configs(model_cfg: ModelConfig, train_cfg: TrainingConfig):
    """
    Convenience factory: build model, criterion, and legacy config dict
    from typed config objects.
    
    Returns:
        (model, criterion, config_dict)
    """
    from src.model import XANES_E3GNN
    from src.loss import SpectrumLoss

    model = XANES_E3GNN(
        max_z=model_cfg.max_z,
        num_layers=model_cfg.num_layers,
        lmax=model_cfg.lmax,
        mul_0=model_cfg.mul_0,
        mul_1=model_cfg.mul_1,
        mul_2=model_cfg.mul_2,
        r_max=model_cfg.r_max,
        num_basis=model_cfg.num_basis,
        num_radial=model_cfg.num_radial,
        basis_scales=model_cfg.basis_scales,
        emin=model_cfg.emin,
        emax=model_cfg.emax,
        num_energy_points=model_cfg.num_energy_points,
        spectrum_readout=model_cfg.spectrum_readout,
        pred_E0=model_cfg.pred_E0,
        pred_E0_target=model_cfg.pred_E0_target,
        readout_moe_num_experts=model_cfg.readout_moe_num_experts,
        num_core_levels=model_cfg.num_core_levels,
        core_level_emb_dim=model_cfg.core_level_emb_dim,
        equivariance_backend=model_cfg.equivariance_backend,
    )

    criterion = SpectrumLoss(
        lambda_grad=train_cfg.lambda_grad,
        lambda_lap=train_cfg.lambda_lap,
        lambda_e0=train_cfg.lambda_e0,
        normalize_derivative_losses=train_cfg.normalize_derivative_losses,
        derivative_reference_de=train_cfg.derivative_reference_de,
    )
    energy_grid = torch.linspace(model.emin, model.emax, model_cfg.num_energy_points)

    config = {
        'lr': train_cfg.lr,
        'batch_size': train_cfg.batch_size,
        'epochs': train_cfg.epochs,
        'number_of_steps': train_cfg.number_of_steps,
        'criterion': criterion,
        'energy_grid': energy_grid,
        'lambda_grad': train_cfg.lambda_grad,
        'lambda_lap': train_cfg.lambda_lap,
        'lambda_e0': train_cfg.lambda_e0,
        'normalize_derivative_losses': train_cfg.normalize_derivative_losses,
        'derivative_reference_de': train_cfg.derivative_reference_de,
        'run_dir': train_cfg.run_dir,
        'save_path': train_cfg.save_path,
        'device': train_cfg.get_device(),
        'patience': train_cfg.patience,
        'grad_clip': train_cfg.grad_clip,
        'warmup_steps': train_cfg.warmup_steps,
        'fade_steps': train_cfg.fade_steps,
        'mixed_precision': train_cfg.mixed_precision,
        'allow_tf32': train_cfg.allow_tf32,
    }

    return model, criterion, config
