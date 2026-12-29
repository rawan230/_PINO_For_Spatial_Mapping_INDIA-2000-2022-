"""Forward-chronological track B4 (review items I07, I08): train on EARLIER months, validate on the next two years,
test on the LAST four years, with every learned preprocessing step fitted on the training months only.

Split (by the month that is predicted, i.e. the label month of a transition):
    fit : December 2000 - December 2016
    val : January 2017  - December 2018
    test: January 2019  - December 2022
Training-only preprocessing (nothing from validation or test months enters):
    * z-scoring of the nine monthly input variables (mean / SD over fit months and valid cells);
    * calendar-month climatologies of NDVI, air temperature, relative humidity, soil moisture and precipitation
      (fit months only) and the NDVI anomaly and dryness index built from them;
    * the whole-record label term, pooled and labelled over fit months only;
    * persistence baselines (see step7_forward.py).
The operator is still rolled out through validation and test months (its state carries on), but it receives no
label from those months. Static fields (terrain, OSM distances 2022) are time-invariant and are listed as a limitation.

Usage (cdr_pinn_env):  python run_forward_track.py --configs nophys,full,bconly,smooth --seeds 42,43,44
Output: <out>/track_B4.json, pred_B4_<cfg>_s<seed>.npz, ckpt_B4_*.pt, partitions_B4.npz
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

CDR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CDR_DIR)
import run_unified_protocol as R  # noqa: E402
from preprocessing import MONTHLY_VARS, STATIC_VARS  # noqa: E402

FIT_END, VAL_END = "2016-12", "2018-12"


def forward_masks(ctx):
    """Masks over the T-1 transitions, by the label month (month ti+1)."""
    lab = np.array([str(m)[:7] for m in ctx.months[1:]])
    fit = lab <= FIT_END
    val = (lab > FIT_END) & (lab <= VAL_END)
    test = lab > VAL_END
    return fit, val, test, lab


def rebuild_tensors(ctx, dev):
    """Replace the monthly inputs, NDVI anomaly and dryness by versions that use fit months only."""
    d = np.load(R.DATA_PATH)
    valid = ctx.valid
    mon_lab = np.array([str(m)[:7] for m in ctx.months])
    fit_months = mon_lab <= FIT_END                       # months (not transitions) whose values may be used
    cal = np.array([int(m[5:7]) for m in mon_lab])

    def zs_fit(a):
        a = a.astype(np.float32)
        ref = a[fit_months][:, valid]
        m, s = np.nanmean(ref), np.nanstd(ref)
        return np.nan_to_num((a - m) / (s + 1e-8), nan=0.0)

    def clim_anom(a):
        a = a.astype(np.float32)
        clim = np.stack([np.nanmean(a[fit_months & (cal == k)], axis=0) for k in range(1, 13)])
        return a - clim[cal - 1]

    monthly = np.stack([zs_fit(d[k]) for _, k in MONTHLY_VARS], axis=1)
    ndvi_anom = np.nan_to_num(clim_anom(d["ndvi_stack"]), nan=0.0)

    def z_anom(key):
        an = clim_anom(d[key])
        ref = an[fit_months][:, valid]
        return (an - np.nanmean(ref)) / (np.nanstd(ref) + 1e-8)

    dryness = np.nan_to_num((z_anom("fldas_tair_k") - z_anom("fldas_rh") - z_anom("fldas_soilm_surf") - z_anom("fldas_precip_mm")) / 4.0, nan=0.0)
    t = ctx.tensors
    t["monthly"] = torch.tensor(monthly, dtype=torch.float32, device=dev)
    t["ndvi_anomaly"] = torch.tensor(ndvi_anom, dtype=torch.float32, device=dev)
    t["dryness"] = torch.tensor(dryness, dtype=torch.float32, device=dev)
    return dict(fit_months=int(fit_months.sum()), valid_cells=int(valid.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="nophys,full")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=R.N_EPOCHS)
    ap.add_argument("--out", default=R.OUT)
    ap.add_argument("--pde_mult", type=float, default=1.0)
    a = ap.parse_args()
    R.N_EPOCHS, R.OUT, R.PDE_MULT = a.epochs, a.out, a.pde_mult
    os.makedirs(R.OUT, exist_ok=True)
    ctx = R.Ctx(a.device)
    info = rebuild_tensors(ctx, a.device)
    fit, val, test, lab = forward_masks(ctx)
    print(f"B4 transitions: fit {fit.sum()}  val {val.sum()}  test {test.sum()}  | preprocessing from {info['fit_months']} fit months", flush=True)
    np.savez_compressed(os.path.join(R.OUT, "partitions_B4.npz"), b4_fit_months=fit, b4_val_months=val, b4_test_months=test, label_month=lab)
    allp = np.ones_like(ctx.valid)
    results = []
    for c in a.configs.split(","):
        for s in [int(x) for x in a.seeds.split(",")]:
            r = R.train_eval(ctx, c, s, allp, allp, allp, fit, val, test, terminal_label_from_fit_months=True, tag=f"B4_{c}_s{s}", train_transitions=int(fit.sum()))
            r.update(fit_end=FIT_END, val_end=VAL_END, n_test_months=int(test.sum()), preprocessing="fit months only")
            results.append(r)
            R.save("track_B4", dict(meta=dict(script=os.path.abspath(__file__), pool_mode=R.POOL_MODE, pde_mult=R.PDE_MULT, split=dict(fit=FIT_END, val=VAL_END)), results=results))


if __name__ == "__main__":
    main()
