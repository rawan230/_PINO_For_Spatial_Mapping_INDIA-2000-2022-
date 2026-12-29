"""Analytic check of the spherical Laplace-Beltrami operator on the ACTUAL 256x256 grid (rows run southward),
before (legacy_sign=True) and after the 2026-10-24 sign fix. Test fields are even-symmetric along both axes
(cosines of the array index), so the symmetric extension used by the model makes them exactly periodic and
the spectral derivatives are exact up to rounding. Run: python test_laplacian_sign.py"""
import numpy as np, torch
from build_monthly_stacks import LON_MIN, LON_MAX, LAT_MIN, LAT_MAX, TARGET_H, TARGET_W
from preprocessing import grid_metadata
from spectral_ops import (spherical_laplacian, neumann_periodic_extend, neumann_periodic_crop, EARTH_RADIUS_KM)

R = EARTH_RADIUS_KM
lat_rad, dlat, dlon = grid_metadata("cpu")
H, W = TARGET_H, TARGET_W
i = torch.arange(H, dtype=torch.float64).reshape(-1, 1); j = torch.arange(W, dtype=torch.float64).reshape(1, -1)
phi = lat_rad.double().reshape(-1, 1)
print("rows run", "southward" if phi[1] < phi[0] else "northward", "; dlat(deg)=%.4f dlon(deg)=%.4f" % (np.degrees(dlat), np.degrees(dlon)))
for (p, q) in ((2, 3), (5, 7), (10, 12), (20, 25)):
    a = np.pi * p / (H - 1); b = np.pi * q / (W - 1)
    u = torch.cos(a * i) * torch.cos(b * j)                         # (H,W) even in both axes
    # derivatives wrt latitude / longitude (radians); latitude decreases with i: dphi/di = -dlat, dlon/dj = +dlon
    u_phi = (-a / dlat) * (-torch.sin(a * i)) * torch.cos(b * j) * (-1.0) * (-1.0)
    u_phi = (1.0 / (-dlat)) * (-a * torch.sin(a * i)) * torch.cos(b * j)
    u_phiphi = (-(a ** 2) / dlat ** 2) * torch.cos(a * i) * torch.cos(b * j)
    u_lonlon = (-(b ** 2) / dlon ** 2) * torch.cos(a * i) * torch.cos(b * j)
    exact = (u_lonlon / torch.cos(phi) ** 2 + u_phiphi - torch.tan(phi) * u_phi) / R ** 2
    out = {}
    for name, leg in (("legacy", True), ("fixed", False)):
        f = neumann_periodic_extend(neumann_periodic_extend(u.float().unsqueeze(0), -1), -2)
        lat_ext = torch.cat([lat_rad, lat_rad.flip(0)[1:-1]])[: f.shape[-2]]
        lap = spherical_laplacian(f, lat_ext, dlon, dlat, R=R, legacy_sign=leg)
        lap = neumann_periodic_crop(neumann_periodic_crop(lap, -2, H), -1, W)[0].double()
        out[name] = float((lap - exact).abs().max() / exact.abs().max())
    print(f"mode (p,q)=({p},{q}): wavelength N-S ~{2*(H-1)*np.degrees(dlat)*111.2/p:6.0f} km  relative max error  legacy={out['legacy']:.3e}  fixed={out['fixed']:.3e}")
    assert out["fixed"] < 2e-3, "fixed Laplacian does not match the analytic Laplace-Beltrami operator"
print("PASS: fixed operator matches the analytic spherical Laplacian")
