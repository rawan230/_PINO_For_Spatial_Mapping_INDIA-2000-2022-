"""
CDR-PINO preprocessing: the single source of truth for how the monthly stack becomes model-ready
tensors and splits, shared by training, evaluation and diagnostics.

Inputs. All 15 predictor variables of the reference study (Biswas et al. 2025, Table 3):
  9 monthly : NDVI, LST day, LST night, air temperature, specific humidity, soil moisture,
              precipitation, wind speed, net longwave radiation
  6 static  : elevation, slope, aspect (as sin and cos), distance to roads / railways / waterways
Each channel is z-scored over valid cells (and months); NaNs are then set to 0 (the channel mean).
Standardisation uses unlabelled covariates only (no fire information); it is disclosed as a
transductive normalisation.

Population. Valid cells are the in-India cells of the 256x256 grid (those with a mean NDVI).
Forest fraction (2001 land cover) defines the forest evaluation population; it is not a model input.

Splits (65/15/20): pixel-level random split for Track A; block / region / year splits for the
generalisation tracks are built in run_unified_protocol.py.
"""
import os

import numpy as np
import torch

from build_monthly_stacks import LON_MIN, LON_MAX, LAT_MIN, LAT_MAX, TARGET_H, TARGET_W

# The stack every script trains on. Override with the environment variable
# CDR_PINN_STACK (e.g. to train on a stack written with build_monthly_stacks.py --out).
DATA_PATH = os.environ.get(
    "CDR_PINN_STACK",
    r"D:\FOREST FIRE MAPPING(INDIA)\Physics_Informed_FireRisk_Model\CDR_PINN_Data\cdr_pino_15var_stack.npz")
SEED = 42
VAL_FRAC = 0.15
TEST_FRAC = 0.20

MONTHLY_VARS = [("ndvi", "ndvi_stack"), ("lst_day", "lst_day"), ("lst_night", "lst_night"),
                ("tair", "fldas_tair_k"), ("qair", "fldas_qair"), ("soil_moisture", "fldas_soilm_surf"),
                ("precip", "fldas_precip_mm"), ("wind", "fldas_wind"), ("lwnet", "fldas_lwnet")]
STATIC_VARS = [("elevation", "elevation"), ("slope", "slope"), ("aspect_sin", "aspect_sin"),
               ("aspect_cos", "aspect_cos"), ("dist_roads", "dist_roads"),
               ("dist_railways", "dist_railways"), ("dist_waterways", "dist_waterways")]
N_MONTHLY, N_STATIC = len(MONTHLY_VARS), len(STATIC_VARS)
N_INPUT_CHANNELS = N_MONTHLY + N_STATIC   # 16 channels = 15 variables (aspect as sin/cos)


def build_masks_3way(ndvi_f1, seed=SEED, val_frac=VAL_FRAC, test_frac=TEST_FRAC):
    """Pixel-level 65/15/20 train/val/test split over valid (non-NaN) in-India pixels,
    plus a boundary mask (pixels touching a NaN neighbour, for the Neumann BC loss)."""
    valid = ~np.isnan(ndvi_f1)
    up = np.roll(valid, 1, axis=0); down = np.roll(valid, -1, axis=0)
    left = np.roll(valid, 1, axis=1); right = np.roll(valid, -1, axis=1)
    boundary = valid & (~up | ~down | ~left | ~right)

    rng = np.random.RandomState(seed)
    valid_idx = np.argwhere(valid)
    perm = rng.permutation(len(valid_idx))
    n_test = int(len(valid_idx) * test_frac)
    n_val = int(len(valid_idx) * val_frac)
    test_idx = valid_idx[perm[:n_test]]
    val_idx = valid_idx[perm[n_test:n_test + n_val]]
    train_idx = valid_idx[perm[n_test + n_val:]]

    train_mask = np.zeros_like(valid); train_mask[train_idx[:, 0], train_idx[:, 1]] = True
    val_mask = np.zeros_like(valid); val_mask[val_idx[:, 0], val_idx[:, 1]] = True
    test_mask = np.zeros_like(valid); test_mask[test_idx[:, 0], test_idx[:, 1]] = True
    return valid, boundary, train_mask, val_mask, test_mask


def load_tensors(device):
    """Loads the stack and returns every tensor a training/eval script needs, keyed by name.

    monthly  : (T, 9, H, W) standardised monthly variables
    static   : (7, H, W) standardised static variables
    NaN handling: after z-scoring, NaN -> 0 (the channel mean). Valid (in-India) cells are
    those with a mean NDVI."""
    d = np.load(DATA_PATH)
    valid = ~np.isnan(d["ndvi_f1"])

    def zs(a):
        a = a.astype(np.float32)
        m, s = np.nanmean(a[..., valid] if a.ndim == 3 else a[valid]), np.nanstd(a[..., valid] if a.ndim == 3 else a[valid])
        return np.nan_to_num((a - m) / (s + 1e-8), nan=0.0)

    def t(x):
        return torch.tensor(np.nan_to_num(x, nan=0.0), dtype=torch.float32, device=device)

    monthly = np.stack([zs(d[k]) for _, k in MONTHLY_VARS], axis=1)           # (T,9,H,W)
    static = np.stack([zs(d[k]) for _, k in STATIC_VARS], axis=0)             # (7,H,W)
    ndvi_idx = [n for n, _ in MONTHLY_VARS].index("ndvi")
    tensors = {
        "monthly": torch.tensor(monthly, device=device),
        "static": torch.tensor(static, device=device),
        "ndvi_anomaly": t(d["ndvi_anomaly"]),
        "dryness": t(d["dryness_proxy"]),
        "grad_e_x": t(d["grad_e_x"]),
        "grad_e_y": t(d["grad_e_y"]),
        "fire_indicator": t(d["fire_indicator"]),
        "fire_ever_frac": t(d["fire_ever_frac"]),
        "ndvi_idx": ndvi_idx,
    }
    fire_ever_binary_np = (d["fire_ever_frac"] > 0).astype(np.float32)
    n_months = len(d["months"])
    return tensors, fire_ever_binary_np, d["ndvi_f1"], n_months


def covariate_stack(tensors, ti):
    """Operator input for month ti: 9 monthly + 7 static channels, in fixed order."""
    return torch.cat([tensors["monthly"][ti], tensors["static"]], dim=0).unsqueeze(0)


def physics_covariates(tensors, ti):
    """Inputs of the physics heads: monthly variables (diffusion), elevation gradient (advection),
    dryness / NDVI / slope / accessibility distances (reaction)."""
    mo = tensors["monthly"][ti]; st = tensors["static"]
    names = [n for n, _ in STATIC_VARS]
    drivers = torch.stack([tensors["dryness"][ti], mo[tensors["ndvi_idx"]], st[names.index("slope")],
                           st[names.index("dist_roads")], st[names.index("dist_railways")],
                           st[names.index("dist_waterways")]], dim=0)
    return {
        "monthly": mo.unsqueeze(0), "ndvi_anomaly": tensors["ndvi_anomaly"][ti].unsqueeze(0),
        "grad_e_x": tensors["grad_e_x"].unsqueeze(0), "grad_e_y": tensors["grad_e_y"].unsqueeze(0),
        "reaction_drivers": drivers.unsqueeze(0),
    }


def grid_metadata(device):
    """Lat/lon spacing in radians, needed by the spherical differential operators."""
    lat_deg = np.linspace(LAT_MAX, LAT_MIN, TARGET_H)
    lat_rad = torch.tensor(np.radians(lat_deg), dtype=torch.float32, device=device)
    dlat_rad = float(np.radians(abs(lat_deg[1] - lat_deg[0])))
    dlon_rad = float(np.radians((LON_MAX - LON_MIN) / TARGET_W))
    return lat_rad, dlat_rad, dlon_rad


def compute_pos_weight(tensors, train_data_mask):
    """Inverse-frequency positive-class weight, measured directly from TRAIN pixels
    only (not global rate), so it reflects exactly what a given run trains on."""
    monthly_pos_rate = tensors["fire_indicator"][:, train_data_mask].mean().item()
    pos_weight = (1.0 - monthly_pos_rate) / max(monthly_pos_rate, 1e-6)
    return monthly_pos_rate, pos_weight


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tensors, fire_ever_binary_np, ndvi_f1_np, n_months = load_tensors(device)
    valid, boundary, train_m, val_m, test_m = build_masks_3way(ndvi_f1_np)
    print(f"Valid={valid.sum()}  train={train_m.sum()}  val={val_m.sum()}  test={test_m.sum()}  "
          f"(fractions: {train_m.sum()/valid.sum():.3f}/{val_m.sum()/valid.sum():.3f}/{test_m.sum()/valid.sum():.3f})")
    print("operator input channels:", N_INPUT_CHANNELS, "monthly", tuple(tensors["monthly"].shape))
