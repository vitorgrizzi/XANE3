import torch
import torch.nn as nn

class SpectrumLoss(nn.Module):
    """
    Combined loss for XANES spectra:
    L = L_MSE + lambda_1 * L_Gradient + lambda_2 * L_Laplacian + lambda_e0 * L_E0
    
    Ensures both intensity values and spectral shape (derivatives) are matched.
    """
    def __init__(
        self,
        lambda_grad=20.0,
        lambda_lap=20.0,
        lambda_e0=1.0,
        normalize_derivative_losses=False,
        derivative_reference_de=None,
    ):
        super().__init__()
        self.lambda_grad = lambda_grad
        self.lambda_lap = lambda_lap
        self.lambda_e0 = lambda_e0
        self.normalize_derivative_losses = normalize_derivative_losses
        self.derivative_reference_de = derivative_reference_de
        self.mse = nn.MSELoss(reduction='mean')
        self.l1 = nn.L1Loss(reduction='mean')

        if self.normalize_derivative_losses:
            if self.derivative_reference_de is None or self.derivative_reference_de <= 0:
                raise ValueError(
                    "derivative_reference_de must be positive when "
                    "normalize_derivative_losses=True"
                )

    @staticmethod
    def _masked_mean(values, mask, label, allow_empty_rows=False):
        if mask is None:
            return torch.mean(values)
        mask = mask.to(device=values.device, dtype=torch.bool)
        if mask.shape != values.shape:
            raise ValueError(
                f"{label} mask shape {tuple(mask.shape)} does not match "
                f"values shape {tuple(values.shape)}"
            )
        if not torch.any(mask):
            raise ValueError(f"{label} mask has no valid entries")
        counts = mask.sum(dim=-1)
        has_values = counts > 0
        if not allow_empty_rows and not torch.all(has_values):
            raise ValueError(f"{label} mask has rows with no valid entries")
        row_sums = (values * mask.to(dtype=values.dtype)).sum(dim=-1)
        row_means = row_sums[has_values] / counts[has_values].to(dtype=values.dtype)
        return row_means.mean()

    def _derivative_mse(
        self,
        pred_y,
        true_y,
        energy_grid,
        target_mask=None,
        *,
        compute_grad=True,
        compute_lap=True,
    ):
        if energy_grid is None:
            raise ValueError("energy_grid is required for derivative losses")

        grad_mse = torch.zeros((), device=pred_y.device, dtype=pred_y.dtype)
        lap_mse = torch.zeros((), device=pred_y.device, dtype=pred_y.dtype)

        dE = energy_grid[..., 1:] - energy_grid[..., :-1]
        diff_pred = (pred_y[:, 1:] - pred_y[:, :-1]) / dE
        diff_true = (true_y[:, 1:] - true_y[:, :-1]) / dE
        grad_mask = None
        if target_mask is not None:
            grad_mask = target_mask[:, 1:] & target_mask[:, :-1]

        if compute_grad:
            grad_residual_sq = (diff_pred - diff_true) ** 2
            if self.normalize_derivative_losses:
                grad_scale = (dE / self.derivative_reference_de) ** 2
                grad_residual_sq = grad_residual_sq * grad_scale
            if grad_mask is None or torch.any(grad_mask):
                grad_mse = self._masked_mean(
                    grad_residual_sq,
                    grad_mask,
                    "gradient",
                    allow_empty_rows=True,
                )

        if compute_lap:
            dE_lap = 0.5 * (dE[..., 1:] + dE[..., :-1])
            lap_pred = (diff_pred[:, 1:] - diff_pred[:, :-1]) / dE_lap
            lap_true = (diff_true[:, 1:] - diff_true[:, :-1]) / dE_lap
            lap_residual_sq = (lap_pred - lap_true) ** 2
            lap_mask = None
            if target_mask is not None:
                lap_mask = target_mask[:, 2:] & target_mask[:, 1:-1] & target_mask[:, :-2]
            if self.normalize_derivative_losses:
                lap_scale = (dE_lap / self.derivative_reference_de) ** 4
                lap_residual_sq = lap_residual_sq * lap_scale
            if lap_mask is None or torch.any(lap_mask):
                lap_mse = self._masked_mean(
                    lap_residual_sq,
                    lap_mask,
                    "laplacian",
                    allow_empty_rows=True,
                )

        return grad_mse, lap_mse

    def derivative_metrics(self, pred_y, true_y, energy_grid, target_mask=None):
        """Return unweighted gradient and Laplacian MSE diagnostics."""
        return self._derivative_mse(
            pred_y,
            true_y,
            energy_grid,
            target_mask=target_mask,
            compute_grad=True,
            compute_lap=True,
        )
        
    def forward(self, pred_y, true_y, energy_grid=None, pred_e0=None, true_e0=None, target_mask=None):
        """
        Args:
            pred_y: [batch_size, N_E]
            true_y: [batch_size, N_E]
            target_mask: Optional bool mask [batch_size, N_E] marking real target support.
        """
        # Intensity MSE
        residual_sq = (pred_y - true_y) ** 2
        loss_0 = self._masked_mean(residual_sq, target_mask, "spectrum")
        
        # Initialize penalties
        loss_1 = torch.zeros_like(loss_0)
        loss_2 = torch.zeros_like(loss_0)

        # I check here to avoid computing derivatives during warmup 
        # or when they are not needed
        if self.lambda_grad > 0 or self.lambda_lap > 0:
            loss_1, loss_2 = self._derivative_mse(
                pred_y,
                true_y,
                energy_grid,
                target_mask=target_mask,
                compute_grad=self.lambda_grad > 0,
                compute_lap=self.lambda_lap > 0,
            )

        # Scalar absolute-energy loss (L1)
        loss_e0 = torch.zeros_like(loss_0)
        if pred_e0 is not None and true_e0 is not None:
            loss_e0 = self.l1(pred_e0, true_e0)
        
        total_loss = loss_0 + (self.lambda_grad * loss_1) + (self.lambda_lap * loss_2) + (self.lambda_e0 * loss_e0)
        return total_loss, loss_0, self.lambda_grad*loss_1, self.lambda_lap*loss_2, self.lambda_e0*loss_e0
