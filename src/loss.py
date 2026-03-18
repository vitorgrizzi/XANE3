import torch
import torch.nn as nn

class SpectrumLoss(nn.Module):
    """
    Combined loss for XANES spectra:
    L = L_MSE + lambda_1 * L_Gradient + lambda_2 * L_Laplacian + lambda_e0 * L_E0
    
    Ensures both intensity values and spectral shape (derivatives) are matched.
    """
    def __init__(self, lambda_grad=20.0, lambda_lap=20.0, lambda_e0=1.0):
        super().__init__()
        self.lambda_grad = lambda_grad
        self.lambda_lap = lambda_lap
        self.lambda_e0 = lambda_e0
        self.mse = nn.MSELoss(reduction='mean')
        self.l1 = nn.L1Loss(reduction='mean')
        
    def forward(self, pred_y, true_y, energy_grid=None, pred_e0=None, true_e0=None):
        """
        Args:
            pred_y: [batch_size, N_E]
            true_y: [batch_size, N_E]
        """
        # 1. Intensity MSE
        loss_0 = self.mse(pred_y, true_y)
        
        # Calculate energy spacing (delta E)
        de = energy_grid[1:] - energy_grid[:-1] # [N_E - 1]
        
        # 2. Gradient MSE (1st derivative: d_intensity / d_energy)
        diff_pred = (pred_y[:, 1:] - pred_y[:, :-1]) / de
        diff_true = (true_y[:, 1:] - true_y[:, :-1]) / de
        loss_1 = self.mse(diff_pred, diff_true) 

        # 3. Laplacian MSE (2nd derivative: d^2_intensity / d_energy^2)
        loss_2 = torch.tensor(0.0, device=pred_y.device)
        if self.lambda_lap > 0:
            de_lap = 0.5 * (de[1:] + de[:-1])
            lap_pred = (diff_pred[:, 1:] - diff_pred[:, :-1]) / de_lap
            lap_true = (diff_true[:, 1:] - diff_true[:, :-1]) / de_lap
            loss_2 = self.mse(lap_pred, lap_true)
            
        # 4. E0 Loss (L1)
        loss_e0 = torch.tensor(0.0, device=pred_y.device)
        if pred_e0 is not None and true_e0 is not None:
            loss_e0 = self.l1(pred_e0, true_e0)
        
        total_loss = loss_0 + (self.lambda_grad * loss_1) + (self.lambda_lap * loss_2) + (self.lambda_e0 * loss_e0)
        return total_loss, loss_0, self.lambda_grad*loss_1, self.lambda_lap*loss_2, self.lambda_e0*loss_e0
