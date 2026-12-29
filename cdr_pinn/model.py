"""
CDR-PINO model: operator backbone (Fourier neural operator, or a local convolutional
operator for the exploratory variant) + three physics heads (D_net, advection, rho_net) + the
convection-diffusion-reaction PDE residual, per CDR_PINN_Final_Design_STEP_D.md. The operator
input holds all 15 predictor variables of the reference study; the physics heads read them by
group (biophysical/climatic -> diffusion, terrain -> advection, ignition/access -> reaction).

Architecture defaults (width=64, modes~12-20, L=4, GELU) follow the PINO paper's
own reported defaults (Li et al. 2023, Appendix A) as a starting point.
"""
import torch
import torch.nn as nn
import numpy as np

from spectral_ops import (
    fft_derivative_1d, spherical_gradient, spherical_laplacian,
    neumann_periodic_extend, neumann_periodic_crop, EARTH_RADIUS_KM,
)


# --------------------------------------------------------------------------- #
# FNO backbone
# --------------------------------------------------------------------------- #

class SpectralConv2d(nn.Module):
    """Fourier convolution layer (PINO paper Definition 3 / Li et al. 2023): a
    learned, truncated-mode linear operator applied in Fourier space."""

    def __init__(self, in_ch, out_ch, modes_h, modes_w):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.modes_h, self.modes_w = modes_h, modes_w
        scale = 1.0 / (in_ch * out_ch)
        self.weight = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes_h, modes_w, dtype=torch.cfloat)
        )

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(B, self.out_ch, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        mh, mw = min(self.modes_h, H), min(self.modes_w, W // 2 + 1)
        out_ft[:, :, :mh, :mw] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, :mh, :mw], self.weight[:, :, :mh, :mw]
        )
        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")


class FNOBlock(nn.Module):
    def __init__(self, width, modes_h, modes_w):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes_h, modes_w)
        self.skip = nn.Conv2d(width, width, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.spectral(x) + self.skip(x))


class FNO2d(nn.Module):
    """Lifting -> L Fourier blocks -> projection, the standard PINO/FNO pattern
    (PINO paper Definition 1). Operates on a grid-shaped input (B, C_in, H, W),
    outputs (B, C_out, H, W)."""

    def __init__(self, in_ch, out_ch=1, width=64, modes_h=16, modes_w=16, n_layers=4):
        super().__init__()
        self.lift = nn.Conv2d(in_ch, width, kernel_size=1)
        self.blocks = nn.ModuleList([FNOBlock(width, modes_h, modes_w) for _ in range(n_layers)])
        self.proj1 = nn.Conv2d(width, width, kernel_size=1)
        self.proj2 = nn.Conv2d(width, out_ch, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.lift(x)
        for block in self.blocks:
            x = block(x)
        x = self.act(self.proj1(x))
        return self.proj2(x)


class LocalOperator2d(nn.Module):
    """Exploratory local variant: the Fourier blocks are replaced by residual 3x3 convolution
    blocks, so each cell's output depends only on a bounded neighbourhood (receptive field
    2L+1 cells) rather than on the whole domain through a global Fourier representation."""

    def __init__(self, in_ch, out_ch=1, width=32, n_layers=4):
        super().__init__()
        self.lift = nn.Conv2d(in_ch, width, kernel_size=1)
        self.blocks = nn.ModuleList([nn.Conv2d(width, width, kernel_size=3, padding=1) for _ in range(n_layers)])
        self.skips = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.proj1 = nn.Conv2d(width, width, kernel_size=1)
        self.proj2 = nn.Conv2d(width, out_ch, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.lift(x)
        for conv, skip in zip(self.blocks, self.skips):
            x = self.act(conv(x) + skip(x))
        return self.proj2(self.act(self.proj1(x)))


# --------------------------------------------------------------------------- #
# Physics heads (CDR_PINN_Final_Design_STEP_D.md Section 1)
# --------------------------------------------------------------------------- #

class DiffusivityHead(nn.Module):
    """D(x,y,t) = softplus(D_net(z_t) - softplus(w_raw) * NDVI_anomaly), where z_t holds the 9
    standardised monthly biophysical/climatic variables (NDVI, LST day/night, air temperature,
    specific humidity, soil moisture, precipitation, wind, net longwave radiation)."""

    def __init__(self, n_in=9, hidden=12):
        super().__init__()
        self.d_net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.w_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, monthly, ndvi_anomaly):
        # monthly: (B, 9, H, W); ndvi_anomaly: (B, H, W)
        z_struct = self.d_net(monthly.permute(0, 2, 3, 1)).squeeze(-1)  # (B,H,W)
        z = z_struct - torch.nn.functional.softplus(self.w_raw) * ndvi_anomaly
        return torch.nn.functional.softplus(z)  # D(x,y,t), (B,H,W)


class AdvectionHead(nn.Module):
    """v(x,y) = softplus(c_raw) * grad(E)(x,y) -- terrain-driven, upslope by
    construction (CDR_PINN_Advection_Design.md Section 1)."""

    def __init__(self):
        super().__init__()
        self.c_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, grad_e_x, grad_e_y):
        c_adv = torch.nn.functional.softplus(self.c_raw)
        return c_adv * grad_e_x, c_adv * grad_e_y


class ReactionHead(nn.Module):
    """rho(x,y,t) = softplus(rho_net([dryness, NDVI, slope, d_roads, d_railways, d_waterways])),
    R = rho * sigmoid(u) * (1 - sigmoid(u)).

    R is added to du/dt where u is the LOGIT. For the probability s = sigmoid(u) the reaction alone
    gives ds/dt = rho * s^2 * (1-s)^2: a logistic-type growth law acting on the logit, not the
    Fisher-KPP term rho * s * (1-s). It is described as a logistic-type, Fisher-KPP-inspired
    reaction on the logit."""

    def __init__(self, n_in=6, hidden=12):
        super().__init__()
        self.rho_net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def rho(self, drivers):
        # drivers: (B, 6, H, W)
        z = self.rho_net(drivers.permute(0, 2, 3, 1)).squeeze(-1)
        return torch.nn.functional.softplus(z)

    def forward(self, u, drivers):
        rho = self.rho(drivers)
        s = torch.sigmoid(u)
        return rho * s * (1 - s)


# --------------------------------------------------------------------------- #
# Full CDR-PINN
# --------------------------------------------------------------------------- #

class CDRPINN(nn.Module):
    """One-step-ahead operator G_theta: (u_t, a_t) -> u_{t+1}, per
    CDR_PINN_Final_Design_STEP_D.md Section 3. `a_t` is the stacked static +
    monthly-varying covariate grid; `u_t` is appended as an extra input channel."""

    def __init__(self, n_input_channels, width=64, modes_h=16, modes_w=16, n_layers=4, operator="fno"):
        super().__init__()
        # +1 channel for u_t itself (the state being evolved)
        if operator == "fno":
            self.operator = FNO2d(in_ch=n_input_channels + 1, out_ch=1,
                                   width=width, modes_h=modes_h, modes_w=modes_w, n_layers=n_layers)
        elif operator == "local":
            self.operator = LocalOperator2d(in_ch=n_input_channels + 1, out_ch=1, width=width, n_layers=n_layers)
        else:
            raise ValueError(operator)
        self.D_head = DiffusivityHead()
        self.v_head = AdvectionHead()
        self.rho_head = ReactionHead()

    def forward(self, u_t, covariate_stack):
        """u_t: (B,1,H,W). covariate_stack: (B,C,H,W). Returns u_{t+1}: (B,1,H,W)."""
        x = torch.cat([u_t, covariate_stack], dim=1)
        return self.operator(x)

    def pde_residual(self, u_t, u_next, dt_months, covariates: dict, lat_rad_1d,
                      dlon_rad, dlat_rad, R=EARTH_RADIUS_KM,
                      use_diffusion=True, use_advection=True, use_reaction=True):
        """Assemble the single combined CDR residual:
        r = du/dt - D*lap(u) + v.grad(u) - rho*sigma(u)(1-sigma(u))
        with u the logit. Notes on what is implemented :
        diffusion is the NON-conservative D * lap(u), not div(D grad u); the
        reaction acts on the logit (see ReactionHead); du/dt is a one-month forward
        difference and all spatial terms use the midpoint state 0.5(u_t + u_{t+1}).
        Time derivative via simple forward difference between consecutive months
        (the per-month operator's own natural time discretization); spatial
        derivatives via the verified spherical spectral operators, evaluated with
        a Neumann whole-sample-symmetric extension on both spatial axes so the
        FFT sees an array that's actually periodic (spectral_ops.py Test 5).

        The use_* flags implement the term-ablation study
        (CDR_PINN_Final_Design_STEP_D.md Section 5 / Methodology Section 8):
        diffusion-only, diffusion+advection, and full-CDR configurations all call
        this same method, differing only in which terms contribute to the
        residual actually optimized -- the physics heads (D/v/rho) are still
        computed and returned either way, so a disabled term's own diagnostic
        output remains inspectable even when it isn't part of the loss."""
        u = u_t.squeeze(1)          # (B,H,W)
        u_np1 = u_next.squeeze(1)
        du_dt = (u_np1 - u) / dt_months

        def extend2d(field):
            f = neumann_periodic_extend(field, axis=-1)
            f = neumann_periodic_extend(f, axis=-2)
            return f

        def crop2d(field, H, W):
            f = neumann_periodic_crop(field, axis=-2, n_original=H)
            f = neumann_periodic_crop(f, axis=-1, n_original=W)
            return f

        H, W = u.shape[-2:]
        u_mid = 0.5 * (u + u_np1)  # evaluate spatial operators at the midpoint (Crank-Nicolson-style)
        u_ext = extend2d(u_mid)
        n_ext_h = u_ext.shape[-2]
        lat_ext = torch.cat([
            lat_rad_1d,
            lat_rad_1d.flip(0)[1:-1] if lat_rad_1d.numel() > 2 else lat_rad_1d.flip(0)
        ])[:n_ext_h].to(u.device)

        lap_ext = spherical_laplacian(u_ext, lat_ext, dlon_rad, dlat_rad, R=R)
        lap = crop2d(lap_ext, H, W)

        du_dx_ext, du_dy_ext = spherical_gradient(u_ext, lat_ext, dlon_rad, dlat_rad, R=R)
        du_dx = crop2d(du_dx_ext, H, W)
        du_dy = crop2d(du_dy_ext, H, W)

        D = self.D_head(covariates["monthly"], covariates["ndvi_anomaly"])
        vx, vy = self.v_head(covariates["grad_e_x"], covariates["grad_e_y"])
        R_term = self.rho_head(u_mid, covariates["reaction_drivers"])

        diffusion_term = D * lap if use_diffusion else torch.zeros_like(lap)
        advection_term = (vx * du_dx + vy * du_dy) if use_advection else torch.zeros_like(lap)
        reaction_term = R_term if use_reaction else torch.zeros_like(R_term)

        residual = du_dt - diffusion_term + advection_term - reaction_term
        return residual, {"D": D, "vx": vx, "vy": vy, "reaction": R_term, "laplacian": lap}
