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
        
    def forward(self, pred_y, true_y, energy_grid=None, pred_e0=None, true_e0=None):
        """
        Args:
            pred_y: [batch_size, N_E]
            true_y: [batch_size, N_E]
        """
        # Intensity MSE
        loss_0 = self.mse(pred_y, true_y)
        
        # Initialize penalties
        loss_1 = torch.zeros_like(loss_0)
        loss_2 = torch.zeros_like(loss_0)

        # I check here to avoid computing derivatives during warmup 
        # or when they are not needed
        if self.lambda_grad > 0 or self.lambda_lap > 0:
            if energy_grid is None:
                raise ValueError("energy_grid is required for derivative losses")

            dE = energy_grid[..., 1:] - energy_grid[..., :-1]
            diff_pred = (pred_y[:, 1:] - pred_y[:, :-1]) / dE
            diff_true = (true_y[:, 1:] - true_y[:, :-1]) / dE
            
            # Compute Gradient loss if needed
            if self.lambda_grad > 0:
                grad_residual_sq = (diff_pred - diff_true) ** 2
                if self.normalize_derivative_losses:
                    grad_scale = (dE / self.derivative_reference_de) ** 2
                    grad_residual_sq = grad_residual_sq * grad_scale
                loss_1 = torch.mean(grad_residual_sq)

            # Compute Laplacian loss if needed
            if self.lambda_lap > 0:
                dE_lap = 0.5 * (dE[..., 1:] + dE[..., :-1]) # [..., N_E - 2]
                lap_pred = (diff_pred[:, 1:] - diff_pred[:, :-1]) / dE_lap
                lap_true = (diff_true[:, 1:] - diff_true[:, :-1]) / dE_lap
                lap_residual_sq = (lap_pred - lap_true) ** 2
                if self.normalize_derivative_losses:
                    lap_scale = (dE_lap / self.derivative_reference_de) ** 4
                    lap_residual_sq = lap_residual_sq * lap_scale
                loss_2 = torch.mean(lap_residual_sq)

        # E0 Loss (L1)
        loss_e0 = torch.zeros_like(loss_0)
        if pred_e0 is not None and true_e0 is not None:
            loss_e0 = self.l1(pred_e0, true_e0)
        
        total_loss = loss_0 + (self.lambda_grad * loss_1) + (self.lambda_lap * loss_2) + (self.lambda_e0 * loss_e0)
        return total_loss, loss_0, self.lambda_grad*loss_1, self.lambda_lap*loss_2, self.lambda_e0*loss_e0
