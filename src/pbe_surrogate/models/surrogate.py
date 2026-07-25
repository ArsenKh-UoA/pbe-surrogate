"""
Neural surrogate: operating conditions -> crystal size distribution.

A deliberately small and readable MLP baseline. The aim is a clean demonstration
of the surrogate methodology rather than a tuned architecture.
"""
from __future__ import annotations
import torch
from torch import nn


class CSDSurrogate(nn.Module):
    """MLP mapping operating conditions to a (log-space) CSD vector.

    Design notes:
      * Targets are regressed as log(1 + f) rather than f. The CSD spans several
        orders of magnitude, and regressing raw values lets the largest bins
        dominate the loss.
      * Normalization statistics are stored as buffers, so they are saved with
        the model and inference applies exactly the transform used in training.
      * ``clamp_min(1e-2)`` on the standard deviations guards against constant
        or near-constant features: a smaller floor lets a zero-variance feature
        blow up to a magnitude that swamps the first layer.
    """

    def __init__(self, n_inputs: int, n_outputs: int, hidden: int = 256, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        d_in = n_inputs
        for _ in range(depth):
            layers += [nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU()]
            d_in = hidden
        layers += [nn.Linear(d_in, n_outputs)]
        self.net = nn.Sequential(*layers)

        # normalization buffers (filled by `fit_normalizers`); saved with the model
        self.register_buffer("x_mean", torch.zeros(n_inputs))
        self.register_buffer("x_std", torch.ones(n_inputs))
        self.register_buffer("y_mean", torch.zeros(n_outputs))
        self.register_buffer("y_std", torch.ones(n_outputs))

    # --- target transform: CSD spans orders of magnitude -> work in log space ---
    @staticmethod
    def encode_target(y: torch.Tensor) -> torch.Tensor:
        return torch.log1p(torch.clamp(y, min=0.0))

    @staticmethod
    def decode_target(z: torch.Tensor) -> torch.Tensor:
        return torch.expm1(z)

    def fit_normalizers(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        """Compute standardization stats from the training set (call once)."""
        Z = self.encode_target(Y)
        self.x_mean, self.x_std = X.mean(0), X.std(0).clamp_min(1e-2)
        self.y_mean, self.y_std = Z.mean(0), Z.std(0).clamp_min(1e-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the predicted CSD in *physical* units (already decoded)."""
        xn = (x - self.x_mean) / self.x_std
        zn = self.net(xn)
        z = zn * self.y_std + self.y_mean
        return self.decode_target(z)

    def loss(self, x: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """MSE in the normalized log-space the network actually predicts in."""
        xn = (x - self.x_mean) / self.x_std
        zn_pred = self.net(xn)
        z_true = (self.encode_target(y_true) - self.y_mean) / self.y_std
        return nn.functional.mse_loss(zn_pred, z_true)

    # Planned extension: add a soft mass-consistency penalty, so that the third
    # moment of the predicted CSD implies a yield consistent with the mass
    # balance, turning the plain regressor into a physics-informed surrogate:
    #     y_pred  = self.decode_target(zn_pred * self.y_std + self.y_mean)
    #     penalty = ((mass_from_csd(y_pred) - known_mass) ** 2).mean()
    #     return base + lambda_phys * penalty
