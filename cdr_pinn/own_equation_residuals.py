"""Physical-consistency diagnostic against each checkpoint's OWN trained equation (review items I05, I06, I24).

For every checkpoint the field is rolled out over all 265 transitions and, over valid cells,
  * rate of change   |du/dt|  (mean and median),
  * the three right-hand-side terms of the equation (all three are always computed),
  * the residual of the configuration's OWN equation (only the terms that were part of its training residual),
  * the residual of the FULL equation (a cross-equation diagnostic, labelled as such),
  * residual statistics: RMS, 95th percentile of |r|, RMS on the boundary ring and in the interior,
  * the ratio RMS(residual) / mean|du/dt| for both,
  * the mean susceptibility, the spatial SD of u and the trained reaction rate (flagged as inactive when the
    reaction was not part of the configuration).
Configurations without an equation (nophys, bconly) have no own residual; 'smooth' has the rate of change itself.

Usage (cdr_pinn_env): python own_equation_residuals.py --unified_dir <dir> --tracks A,B3 --seeds 42,43,44
                      python own_equation_residuals.py --unified_dir <dir> --tracks B4 --forward
Output: <unified_dir>/analysis/OWN_EQUATION_RESIDUALS.csv
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

CDR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CDR_DIR)
import run_unified_protocol as R  # noqa: E402
from model import CDRPINN  # noqa: E402
from preprocessing import load_tensors, covariate_stack, physics_covariates, grid_metadata, N_INPUT_CHANNELS  # noqa: E402


def one(ckpt, tag, cfg_name, tensors, valid, boundary, T, dev):
    cfg = R.CONFIGS[cfg_name]
    fl = cfg["flags"]
    own = cfg["use_physics"] and cfg.get("use_pde", True)
    lat, dlat, dlon = grid_metadata(dev)
    m = CDRPINN(n_input_channels=N_INPUT_CHANNELS, width=R.WIDTH, modes_h=R.MODES, modes_w=R.MODES,
                n_layers=R.N_LAYERS, operator=cfg.get("operator", "fno")).to(dev)
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    m.load_state_dict(ck["model_state"]); m.eval()
    V = torch.tensor(valid, device=dev); B = torch.tensor(boundary & valid, device=dev); I = V & ~B
    acc = {k: [] for k in ("du_mean", "du_med", "diff", "adv", "react", "own_sq", "full_sq", "own_sq_b", "own_sq_i", "own_abs95",
                           "s_mean", "u_std", "rho_mean", "full_abs95")}
    own_all = []
    with torch.no_grad():
        u = torch.zeros(1, 1, *valid.shape, device=dev)
        for ti in range(T - 1):
            un = m(u, covariate_stack(tensors, ti))
            r_full, parts = m.pde_residual(u, un, 1.0, physics_covariates(tensors, ti), lat, dlon, dlat)
            du = (un - u)[0, 0]
            D, lap, Rt = parts["D"][0], parts["laplacian"][0], parts["reaction"][0]
            diff = D * lap
            adv = r_full[0] - du + diff + Rt
            r_own = du - (diff if fl["use_diffusion"] else 0) + (adv if fl["use_advection"] else 0) - (Rt if fl["use_reaction"] else 0)
            if cfg["use_physics"] and not cfg.get("use_pde", True):
                r_own = None
            acc["du_mean"].append(float(du[V].abs().mean())); acc["du_med"].append(float(du[V].abs().median()))
            acc["diff"].append(float(diff[V].abs().mean())); acc["adv"].append(float(adv[V].abs().mean())); acc["react"].append(float(Rt[V].abs().mean()))
            acc["full_sq"].append(float(r_full[0][V].pow(2).mean()))
            acc["full_abs95"].append(float(torch.quantile(r_full[0][V].abs().float().flatten()[::7], 0.95)))
            if own and r_own is not None:
                acc["own_sq"].append(float(r_own[V].pow(2).mean())); acc["own_sq_b"].append(float(r_own[B].pow(2).mean()))
                acc["own_sq_i"].append(float(r_own[I].pow(2).mean()))
                acc["own_abs95"].append(float(torch.quantile(r_own[V].abs().float().flatten()[::7], 0.95)))
            acc["s_mean"].append(float(torch.sigmoid(un[0, 0])[V].mean())); acc["u_std"].append(float(un[0, 0][V].std()))
            s_mid = torch.sigmoid(0.5 * (u + un))[0, 0]
            acc["rho_mean"].append(float((Rt / (s_mid * (1 - s_mid)).clamp_min(1e-12))[V].mean()))
            u = un
    mean = lambda k: float(np.mean(acc[k])) if acc[k] else float("nan")
    rms = lambda k: float(np.sqrt(np.mean(acc[k]))) if acc[k] else float("nan")
    dm = mean("du_mean")
    tot = mean("diff") + mean("adv") + mean("react")
    return dict(tag=tag, config=cfg_name, equation_in_training=("none" if not own else ("rate of change only" if not any(fl.values()) else
                "+".join(n for n, f in (("diffusion", fl["use_diffusion"]), ("advection", fl["use_advection"]), ("reaction", fl["use_reaction"])) if f))),
                mean_abs_dudt=dm, median_abs_dudt=float(np.median(acc["du_med"])),
                rms_own_residual=rms("own_sq"), own_ratio=rms("own_sq") / max(dm, 1e-30) if own else float("nan"),
                own_p95_abs=mean("own_abs95"), own_rms_boundary_ring=rms("own_sq_b"), own_rms_interior=rms("own_sq_i"),
                rms_full_residual=rms("full_sq"), full_ratio=rms("full_sq") / max(dm, 1e-30), full_p95_abs=mean("full_abs95"),
                share_diffusion=mean("diff") / tot, share_advection=mean("adv") / tot, share_reaction=mean("react") / tot,
                mean_s=mean("s_mean"), sd_u=mean("u_std"), rho_mean=mean("rho_mean"),
                reaction_head_trained=bool(cfg["use_physics"] and cfg.get("use_pde", True) and fl["use_reaction"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified_dir", default=R.OUT)
    ap.add_argument("--tracks", default="A,B3")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--forward", action="store_true", help="use fit-month-only preprocessing (track B4)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    tensors, _, ndvi_f1, T = load_tensors(dev)
    valid = ~np.isnan(ndvi_f1)
    boundary = valid & (~np.roll(valid, 1, 0) | ~np.roll(valid, -1, 0) | ~np.roll(valid, 1, 1) | ~np.roll(valid, -1, 1))
    if a.forward:
        import run_forward_track as F
        class _C: pass
        ctx = _C(); ctx.tensors = tensors; ctx.valid = valid
        d = np.load(R.DATA_PATH); ctx.months = d["months"]
        F.rebuild_tensors(ctx, dev)
    rows = []
    for tr in a.tracks.split(","):
        for ck in sorted(glob.glob(os.path.join(a.unified_dir, f"ckpt_{tr}_*.pt"))):
            tag = os.path.basename(ck)[5:-3]
            parts = tag.split("_")
            seed = int(parts[-1][1:])
            if str(seed) not in a.seeds.split(","):
                continue
            cfg = parts[-2]
            if cfg not in R.CONFIGS:
                continue
            if tr in ("B1", "B2") and not (parts[1] in ("f0", "r0")):   # one fold / region as a representative
                continue
            r = one(ck, tag, cfg, tensors, valid, boundary, T, dev)
            r.update(track=tr, seed=seed)
            rows.append(r)
            print(tag, {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items() if k in ("own_ratio", "full_ratio", "median_abs_dudt", "mean_s")}, flush=True)
    out = os.path.join(a.unified_dir, "analysis"); os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "OWN_EQUATION_RESIDUALS.csv"), index=False)


if __name__ == "__main__":
    main()
