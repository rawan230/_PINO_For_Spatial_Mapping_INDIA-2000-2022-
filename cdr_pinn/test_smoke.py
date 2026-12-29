"""
Smoke test on synthetic data: shapes, positivity of the physics coefficients, gradient flow into every
parameter of the operator and of the three physics heads, for both operator types (Fourier and local).
No real data is read.

Usage (cdr_pinn_env):  python test_smoke.py
"""
import numpy as np
import torch

from model import CDRPINN

torch.manual_seed(0)

B, H, W = 2, 64, 64
N_INPUT = 16      # 9 monthly + 7 static channels (15 variables, aspect as sin/cos)
N_MONTHLY = 9
N_DRIVERS = 6     # dryness, NDVI, slope, distance to roads, railways, waterways

lat_deg = np.linspace(6.75, 37.09, H)
lon_deg = np.linspace(68.20, 97.40, W)
lat_rad = torch.tensor(np.radians(lat_deg), dtype=torch.float32)
dlat_rad = float(np.radians(lat_deg[1] - lat_deg[0]))
dlon_rad = float(np.radians(lon_deg[1] - lon_deg[0]))

for operator in ("fno", "local"):
    model = CDRPINN(n_input_channels=N_INPUT, width=16, modes_h=8, modes_w=8, n_layers=2, operator=operator)
    u_t = torch.randn(B, 1, H, W) * 0.1
    a_t = torch.randn(B, N_INPUT, H, W)

    u_next = model(u_t, a_t)
    assert u_next.shape == (B, 1, H, W), f"{operator}: operator output shape wrong: {u_next.shape}"

    covariates = {
        "monthly": torch.randn(B, N_MONTHLY, H, W),
        "ndvi_anomaly": torch.randn(B, H, W) * 0.05,
        "grad_e_x": torch.randn(B, H, W) * 0.01,
        "grad_e_y": torch.randn(B, H, W) * 0.01,
        "reaction_drivers": torch.randn(B, N_DRIVERS, H, W),
    }
    residual, terms = model.pde_residual(u_t, u_next, dt_months=1.0, covariates=covariates,
                                          lat_rad_1d=lat_rad, dlon_rad=dlon_rad, dlat_rad=dlat_rad)
    assert residual.shape == (B, H, W), f"{operator}: residual shape wrong: {residual.shape}"

    D, R_term = terms["D"], terms["reaction"]
    assert (D > 0).all(), "D must be strictly positive by softplus construction"
    assert (R_term >= 0).all(), "reaction term must be non-negative (rho >= 0, sigma(1-sigma) >= 0)"

    loss = residual.pow(2).mean() + u_next.pow(2).mean()
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum().item() == 0.0]
    assert not missing, f"{operator}: {len(missing)} parameters received no gradient: {missing[:10]}"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{operator}] OK: output {tuple(u_next.shape)}, residual {tuple(residual.shape)}, "
          f"D in [{D.min().item():.3e}, {D.max().item():.3e}], {n_params:,} parameters, all received gradient")

print("All smoke tests passed.")
