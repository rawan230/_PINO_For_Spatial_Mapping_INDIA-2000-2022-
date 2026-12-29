"""
CDR-PINO training and evaluation under ONE protocol for every track.

Protocol (identical for every configuration, track and seed):
  * Optimiser AdamW (lr 1e-3, weight decay 0 -- validation-selected), ReduceLROnPlateau on
    validation BCE (factor 0.5, patience 2 checks), up to 80 epochs, early stopping on validation
    AUC (check every 5 epochs, patience 4 checks), best-checkpoint restore, windows of 24 months
    with truncated back-propagation through time.
  * Track A: random 65/15/20 cell split. B1: 2-degree spatial blocks, 3 folds. B2: leave-one-region-
    out (6 k-means regions). Validation for B1/B2 is carved as whole 2-degree blocks from the
    training region. B3: held-out years (2000, 2008, 2009, 2015), validation years carved from the
    remaining years; the terminal (pooled) label is rebuilt from the training months only.
  * Seeds 42/43/44; the fold / region / year / pixel assignment is fixed (SPLIT_SEED = 42), so the
    seeds vary only initialisation and training noise.
  * Every run saves its test-cell (or test-cell-month) predictions and its checkpoint.

Loss: pos-weighted BCE over all training cells + 0.5/0.5 mix with an LSE-pooled terminal BCE in
the last window; boundary loss = mean |grad u|^2 on the boundary ring; initial-condition loss is
identically 0 (u_0 = 0); loss weights w_i <- 0.9 w_i + 0.1 mean_norm/norm_i every 5 windows.

Configurations:
  nophys     : same operator, data + IC losses only (no PDE, no boundary loss)
  diff       : + PDE residual with the diffusion term only (+ BC)
  diffadv    : + diffusion + advection
  full       : + diffusion + advection + reaction   (full CDR)
  full_local : full CDR physics on a local convolutional operator (exploratory variant)

Outputs (default Physics_Informed_FireRisk_Model/CDR_PINN_Data/unified/):
  meta.json, partitions.npz, track_<T>.json, pred_<tag>.npz, ckpt_<tag>.pt

Usage (GPU, cdr_pinn_env):
  python run_unified_protocol.py --tracks A,B1,B2,B3 --configs nophys,full --seeds 42,43,44
  python run_unified_protocol.py --device cpu --epochs 1 --tracks A --configs nophys --seeds 42 --out <tmp>
"""
import argparse
import hashlib
import math
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, average_precision_score

CDR_DIR = os.path.dirname(os.path.abspath(__file__))
STEP8_DIR = os.path.dirname(CDR_DIR)
sys.path.insert(0, CDR_DIR)

from model import CDRPINN  # noqa: E402
from losses import (data_loss_monthly, data_loss_terminal, pde_loss, bc_loss,  # noqa: E402
                    ic_loss, AdaptiveLossBalancer, lse_pool)
from build_monthly_stacks import LON_MIN, LON_MAX, LAT_MIN, LAT_MAX, TARGET_H, TARGET_W  # noqa: E402
from preprocessing import (DATA_PATH, load_tensors, covariate_stack, physics_covariates,  # noqa: E402
                           grid_metadata, build_masks_3way, N_INPUT_CHANNELS)

OUT = os.path.join(STEP8_DIR, "CDR_PINN_Data", "unified_corrected")
# --- corrections of 2026-10-24 (peer-review items I01, I04, I10, I11, I19) -----------------------------
# POOL_MODE "cumulative": the whole-record term is applied in EVERY training window to the log-sum-exp of all
#   fit-month susceptibilities seen so far in the pass (earlier windows enter as detached constants, the
#   current window carries the gradient), against the cumulative any-occurrence label up to the window end.
#   "legacy" reproduces the earlier behaviour (final window only, T' = 2, fractional whole-record label).
POOL_MODE = "cumulative"
TAU = 5.0
PDE_MULT = 1.0              # fixed multiplier of the equation-loss weight after gradient balancing

# Track A's validated protocol, applied to every track
WINDOW, N_EPOCHS, WIDTH, N_LAYERS, MODES, LR = 24, 80, 32, 4, 16, 1e-3
WEIGHT_DECAY = 0.0          # validated winner, CDR_PINN_Data/cdr_pinn_weight_decay_search.json
VAL_EVERY, PATIENCE = 5, 4  # early stopping on validation AUC: 4 checks x 5 epochs without improvement
SPLIT_SEED = 42             # fold / region / year / pixel assignment -- fixed across seeds and configs
VAL_FRAC = 0.1875           # of the training portion -> ~65/15/20 overall
CONFIGS = {
    "nophys":  dict(use_physics=False, flags=dict(use_diffusion=False, use_advection=False, use_reaction=False)),
    "diff":    dict(use_physics=True,  flags=dict(use_diffusion=True,  use_advection=False, use_reaction=False)),
    "diffadv": dict(use_physics=True,  flags=dict(use_diffusion=True,  use_advection=True,  use_reaction=False)),
    "full":    dict(use_physics=True,  flags=dict(use_diffusion=True,  use_advection=True,  use_reaction=True)),
    "full_local": dict(use_physics=True, operator="local",
                       flags=dict(use_diffusion=True, use_advection=True, use_reaction=True)),
    # controls added after review (I11): same network, data and budget, but no equation content
    "bconly":  dict(use_physics=True,  use_pde=False, use_bc=True,
                    flags=dict(use_diffusion=False, use_advection=False, use_reaction=False)),   # boundary penalty only
    "smooth":  dict(use_physics=True,  use_pde=True,  use_bc=True,
                    flags=dict(use_diffusion=False, use_advection=False, use_reaction=False)),   # residual = du/dt only (temporal smoothing) + boundary
}


def git_commit(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def sha256(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(n), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Data / splits
# --------------------------------------------------------------------------- #
class Ctx:
    def __init__(self, device):
        self.device = device
        self.tensors, self.fire_ever_np, ndvi_f1_np, self.n_months = load_tensors(device)
        self.H, self.W = TARGET_H, TARGET_W
        self.valid = ~np.isnan(ndvi_f1_np)
        up = np.roll(self.valid, 1, 0); dn = np.roll(self.valid, -1, 0)
        lf = np.roll(self.valid, 1, 1); rt = np.roll(self.valid, -1, 1)
        self.boundary = self.valid & (~up | ~dn | ~lf | ~rt)
        self.lat_rad, self.dlat_rad, self.dlon_rad = grid_metadata(device)
        d = np.load(DATA_PATH)
        self.ndvi_f1_np = ndvi_f1_np
        self.months = d["months"]
        self.years = np.array([int(m[:4]) for m in self.months])
        self.fire_ind_np = d["fire_indicator"]              # (T,H,W) binary per month
        self.forest_frac_np = d["forest_frac"]
        lat_deg = np.linspace(LAT_MAX, LAT_MIN, self.H)
        lon_deg = np.linspace(LON_MIN, LON_MAX, self.W)
        self.lon_grid, self.lat_grid = np.meshgrid(lon_deg, lat_deg)
        self.block_id = (np.floor((self.lon_grid - LON_MIN) / 2.0).astype(int) * 1000
                         + np.floor((self.lat_grid - LAT_MIN) / 2.0).astype(int))


def random_pixel_split(ctx):
    """Track A: identical to preprocessing.build_masks_3way (65/15/20, seed 42)."""
    _, _, tr, va, te = build_masks_3way(ctx.ndvi_f1_np)
    return tr, va, te


def carve_block_validation(ctx, train_mask, frac=VAL_FRAC, seed=SPLIT_SEED):
    """Spatially blocked validation: whole 2-degree blocks from the training region."""
    blocks = np.unique(ctx.block_id[train_mask])
    rng = np.random.RandomState(seed + 1000)
    n_val = max(1, int(round(len(blocks) * frac)))
    val_blocks = rng.choice(blocks, size=n_val, replace=False)
    val = train_mask & np.isin(ctx.block_id, val_blocks)
    return train_mask & ~val, val


def b1_folds(ctx, n_folds=3):
    """IDENTICAL fold assignment to run_validation_tracks.run_track_b1."""
    valid_blocks = np.unique(ctx.block_id[ctx.valid])
    perm = np.random.RandomState(SPLIT_SEED).permutation(valid_blocks)
    return [set(f.tolist()) for f in np.array_split(perm, n_folds)]


def b2_regions(ctx, n_regions=6):
    """IDENTICAL region assignment to run_validation_tracks.run_track_b2."""
    coords = np.stack([ctx.lon_grid[ctx.valid], ctx.lat_grid[ctx.valid]], axis=1)
    km = KMeans(n_clusters=n_regions, random_state=SPLIT_SEED, n_init=10).fit(coords)
    region = np.full(ctx.lon_grid.shape, -1, dtype=int)
    region[ctx.valid] = km.labels_
    return region, km


def b3_years(ctx, test_frac=0.2):
    """IDENTICAL held-out years to run_validation_tracks.run_track_b3; validation years
    are carved from the remaining training years."""
    # a transition ti predicts the label of month ti+1, so it belongs to the year of the PREDICTED month
    # (review item I19; the earlier code used the year of the input month, giving 38 instead of 37 test months)
    years = ctx.years[1:]
    uy = np.unique(years)
    rng = np.random.RandomState(SPLIT_SEED)
    test_years = set(rng.choice(uy, size=max(1, int(len(uy) * test_frac)), replace=False).tolist())
    train_years = sorted(set(uy.tolist()) - test_years)
    rng_v = np.random.RandomState(SPLIT_SEED + 1000)
    n_val = max(1, int(round(len(train_years) * VAL_FRAC)))
    val_years = set(rng_v.choice(train_years, size=n_val, replace=False).tolist())
    fit = np.array([y not in test_years and y not in val_years for y in years])
    val = np.array([y in val_years for y in years])
    test = np.array([y in test_years for y in years])
    return fit, val, test, sorted(test_years), sorted(val_years)


# --------------------------------------------------------------------------- #
# Training (one protocol for every track)
# --------------------------------------------------------------------------- #
def train_eval(ctx, cfg_name, seed, fit_pix, val_pix, test_pix,
               fit_months=None, val_months=None, test_months=None,
               terminal_label_from_fit_months=False, tag="", train_transitions=None):
    dev = ctx.device
    cfg = CONFIGS[cfg_name]
    torch.manual_seed(seed)
    np.random.seed(seed)
    H, W, T = ctx.H, ctx.W, ctx.n_months
    t_ = ctx.tensors
    temporal = fit_months is not None
    if not temporal:
        fit_months = val_months = test_months = np.ones(T - 1, dtype=bool)

    valid_t = torch.tensor(ctx.valid, dtype=torch.bool, device=dev)
    bnd_t = torch.tensor(ctx.boundary, dtype=torch.bool, device=dev)
    fit_t = torch.tensor(ctx.valid & fit_pix, dtype=torch.bool, device=dev)

    # terminal label: pooled over ALL months (spatial tracks) or over
    # FIT months only (B3). Prediction index ti -> label month ti+1.
    if terminal_label_from_fit_months:
        idx = np.where(fit_months)[0] + 1
        term_np = (ctx.fire_ind_np[idx].max(axis=0) > 0).astype(np.float32)
        term_label = torch.tensor(term_np, device=dev)
    else:
        term_label = t_["fire_ever_frac"]

    fi = t_["fire_indicator"]
    pos_rate = fi[1:][torch.tensor(fit_months, device=dev)][:, fit_t].mean().item()
    pos_weight = (1 - pos_rate) / max(pos_rate, 1e-6)

    model = CDRPINN(n_input_channels=N_INPUT_CHANNELS, width=WIDTH, modes_h=MODES, modes_w=MODES,
                    n_layers=N_LAYERS, operator=cfg.get("operator", "fno")).to(dev)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    use_pde = cfg.get("use_pde", True); use_bc = cfg.get("use_bc", True)
    names = (["data"] + (["pde"] if use_pde else []) + (["bc"] if use_bc else []) + ["ic"]) if cfg["use_physics"] else ["data", "ic"]
    bal = AdaptiveLossBalancer(names, update_every=5)
    if use_pde and PDE_MULT != 1.0:
        bal.mult["pde"] = PDE_MULT
    # cumulative any-occurrence label over FIT months only (the label of transition ti is month ti+1)
    fire_lbl = (ctx.fire_ind_np[1:] > 0).astype(np.float32) * fit_months[:, None, None].astype(np.float32)
    cum_label = torch.tensor(np.maximum.accumulate(fire_lbl, axis=0), device=dev)

    def rollout():
        model.eval()
        with torch.no_grad():
            u = torch.zeros(1, 1, H, W, device=dev)
            out = []
            for ti in range(T - 1):
                u = model(u, covariate_stack(t_, ti))
                out.append(torch.sigmoid(u[0, 0]))
            s = torch.stack(out, 0)
        model.train()
        return s  # (T-1,H,W) probabilities

    def score(s, pix, months):
        """Spatial tracks: LSE-pooled score vs fire_ever.
        Temporal track: per-cell-month score vs the monthly indicator over `months`."""
        m = ctx.valid & pix
        if not temporal:
            pooled = lse_pool(s, dim=0, tau=5.0).cpu().numpy()
            y, p = ctx.fire_ever_np[m], pooled[m]
        else:
            sm = s[torch.tensor(months, device=dev)].cpu().numpy()
            lab = ctx.fire_ind_np[1:][months]
            y, p = lab[:, m].ravel(), sm[:, m].ravel()
        if len(np.unique(y)) < 2:
            return float("nan"), float("nan"), y, p
        return roc_auc_score(y, p), average_precision_score(y, p), y, p

    best_auc, best_state, best_ep, bad = -1.0, None, 0, 0
    hist = []
    t0 = time.time()
    ep = -1
    for ep in range(N_EPOCHS):
        u = torch.zeros(1, 1, H, W, device=dev)
        acc_exp = torch.zeros(H, W, device=dev); n_acc = 0
        tot_ep, nw = 0.0, 0
        T_train = T - 1 if train_transitions is None else int(train_transitions)   # forward track: no training windows after the fit period
        for start in range(0, T_train, WINDOW):
            end = min(start + WINDOW, T_train)
            L_ic = ic_loss(u) if start == 0 else torch.zeros((), device=dev)  # identically 0 (u_0 = 0)
            traj, flags = [u.detach()], [True]
            L_pde = L_bc = L_data = 0.0
            nd = 0
            win_states = []
            for ti in range(start, end):
                un = model(u, covariate_stack(t_, ti))
                if cfg["use_physics"]:
                    if use_pde:
                        r, _ = model.pde_residual(u, un, dt_months=1.0, covariates=physics_covariates(t_, ti),
                                                  lat_rad_1d=ctx.lat_rad, dlon_rad=ctx.dlon_rad,
                                                  dlat_rad=ctx.dlat_rad, **cfg["flags"])
                        L_pde = L_pde + pde_loss(r.squeeze(0), valid_t)
                    if use_bc:
                        mid = 0.5 * (u[0, 0] + un[0, 0])
                        L_bc = L_bc + bc_loss(mid, ctx.lat_rad, ctx.dlon_rad, ctx.dlat_rad, bnd_t)
                if fit_months[ti]:
                    L_data = L_data + data_loss_monthly(un[0, 0], fi[ti + 1], fit_t, pos_weight=pos_weight)
                    nd += 1
                    win_states.append(torch.sigmoid(un[0, 0]))
                traj.append(un); flags.append(bool(fit_months[ti]))
                u = un
            n = end - start
            L_data = L_data / nd if nd else torch.zeros((), device=dev)
            if POOL_MODE == "cumulative":
                if win_states:
                    S = torch.stack(win_states, 0)
                    cur = torch.exp(TAU * S).sum(0)
                    n_cur = len(win_states)
                    pooled = (torch.log(acc_exp + cur) - math.log(n_acc + n_cur)) / TAU
                    L_term = F.binary_cross_entropy(pooled[fit_t].clamp(1e-6, 1 - 1e-6), cum_label[end - 1][fit_t])
                    L_data = 0.5 * L_data + 0.5 * L_term
                    acc_exp = acc_exp + cur.detach(); n_acc += n_cur
            elif end >= T - 1:                                    # legacy behaviour
                ts = torch.cat(traj, 0).squeeze(1)
                sel = np.where(np.array(flags))[0]
                if len(sel) > 1:
                    L_term = data_loss_terminal(ts[sel], term_label, fit_t, tau=5.0)
                    L_data = 0.5 * L_data + 0.5 * L_term
            losses = {"data": L_data, "ic": L_ic}
            if cfg["use_physics"]:
                if use_pde:
                    losses["pde"] = L_pde / n
                if use_bc:
                    losses["bc"] = L_bc / n
            total, _ = bal.combine(losses, list(model.parameters()))
            opt.zero_grad(); total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            u = u.detach()
            tot_ep += float(total.detach()); nw += 1
        if not np.isfinite(tot_ep):
            print(f"[{tag}] NaN loss at epoch {ep+1}, stopping"); break
        if (ep + 1) % VAL_EVERY == 0 or ep == N_EPOCHS - 1:
            s = rollout()
            va_auc, va_ap, yv, pv = score(s, val_pix, val_months)
            tr_auc, _, _, _ = score(s, fit_pix, fit_months)
            pv_c = np.clip(pv, 1e-6, 1 - 1e-6)
            va_loss = float(-(yv * np.log(pv_c) + (1 - yv) * np.log(1 - pv_c)).mean())
            sched.step(va_loss)
            hist.append(dict(epoch=ep + 1, train_loss=tot_ep / nw, train_auc=tr_auc, val_auc=va_auc,
                             val_loss=va_loss, lr=opt.param_groups[0]["lr"]))
            print(f"  [{tag}] ep{ep+1} train_auc={tr_auc:.4f} val_auc={va_auc:.4f} val_loss={va_loss:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            if va_auc > best_auc + 1e-4:
                best_auc, best_ep, bad = va_auc, ep + 1, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    s = rollout()
    te_auc, te_ap, yt, pt = score(s, test_pix, test_months)
    va_auc, va_ap, _, _ = score(s, val_pix, val_months)
    peak = torch.cuda.max_memory_allocated() / 1e6 if dev == "cuda" else 0.0
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # physical coefficient diagnostics at the selected checkpoint
    with torch.no_grad():
        c_adv = float(torch.nn.functional.softplus(model.v_head.c_raw))
        w_d = float(torch.nn.functional.softplus(model.D_head.w_raw))
    res = dict(tag=tag, config=cfg_name, seed=seed, test_auc=float(te_auc), test_ap=float(te_ap),
               val_auc=float(va_auc), val_ap=float(va_ap), best_epoch=best_ep, epochs_run=ep + 1,
               train_time_sec=train_time, peak_gpu_mem_mb=peak, pos_weight=pos_weight,
               n_test=int(len(yt)), test_prevalence=float(np.mean(yt)),
               c_adv=c_adv, w_ndvi_anom=w_d, history=hist)
    # save predictions + state for paired tests / checkpoint manifest
    np.savez_compressed(os.path.join(OUT, f"pred_{tag}.npz"), y=yt.astype(np.int8), p=pt.astype(np.float32))
    ck = os.path.join(OUT, f"ckpt_{tag}.pt")
    torch.save({"model_state": model.state_dict(), "result": {k: v for k, v in res.items() if k != "history"}}, ck)
    res["checkpoint"] = ck
    res["checkpoint_sha256"] = sha256(ck)
    print(f"[{tag}] TEST AUC={te_auc:.4f} AP={te_ap:.4f} (val {va_auc:.4f}, best ep {best_ep}, {train_time:.0f}s)", flush=True)
    return res


def save(name, payload):
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(payload, f, indent=1, default=float)


def main():
    global N_EPOCHS, OUT, POOL_MODE, PDE_MULT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default="A,B1,B2,B3")
    ap.add_argument("--configs", default="nophys,diff,diffadv,full")
    ap.add_argument("--b2_configs", default="nophys,full")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=N_EPOCHS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--pool_mode", default=POOL_MODE, choices=["cumulative", "legacy"])
    ap.add_argument("--pde_mult", type=float, default=PDE_MULT)
    args = ap.parse_args()
    N_EPOCHS, OUT = args.epochs, args.out
    POOL_MODE, PDE_MULT = args.pool_mode, args.pde_mult
    os.makedirs(OUT, exist_ok=True)
    dev = args.device
    ctx = Ctx(dev)
    seeds = [int(s) for s in args.seeds.split(",")]
    configs = args.configs.split(",")
    meta = dict(protocol="unified, 15-variable inputs",
                script=os.path.abspath(__file__), code_commit=git_commit(STEP8_DIR),
                data=DATA_PATH, data_sha256=sha256(DATA_PATH), torch=torch.__version__,
                python=sys.version.split()[0],
                gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
                protocol_params=dict(window=WINDOW, epochs=N_EPOCHS, width=WIDTH, layers=N_LAYERS, modes=MODES, lr=LR,
                              weight_decay=WEIGHT_DECAY, optimizer="AdamW",
                              scheduler="ReduceLROnPlateau(val BCE, factor .5, patience 2 checks)",
                              early_stop="val AUC, check every 5 ep, patience 4 checks", split_seed=SPLIT_SEED,
                              spatial_validation="whole 2deg blocks carved from the training region",
                              b3_terminal_label="fit months only", pool_mode=POOL_MODE, pde_mult=PDE_MULT,
                              laplacian_sign="corrected 2026-10-24", b3_year_definition="year of the predicted (label) month"))
    save("meta", meta)
    # export the exact partitions so the classical models can reuse them
    folds = b1_folds(ctx)
    region, km = b2_regions(ctx)
    fit_m, val_m, test_m, ty, vy = b3_years(ctx)
    tr, va, te = random_pixel_split(ctx)
    np.savez_compressed(os.path.join(OUT, "partitions.npz"), valid=ctx.valid, block_id=ctx.block_id,
                        b1_fold_of_block=np.array([[b, k] for k, f in enumerate(folds) for b in f]),
                        b2_region=region, b2_centroids=km.cluster_centers_, lon_grid=ctx.lon_grid,
                        lat_grid=ctx.lat_grid, trackA_train=tr, trackA_val=va, trackA_test=te,
                        b3_test_years=np.array(ty), b3_val_years=np.array(vy),
                        b3_fit_months=fit_m, b3_val_months=val_m, b3_test_months=test_m)

    for track in args.tracks.split(","):
        results = []
        if track == "A":
            tr, va, te = random_pixel_split(ctx)
            for c in configs:
                for s in seeds:
                    results.append(train_eval(ctx, c, s, tr, va, te, tag=f"A_{c}_s{s}"))
                    save("track_A", dict(meta=meta, results=results))
        elif track == "B3":
            fit_m, val_m, test_m, ty, vy = b3_years(ctx)
            allp = np.ones_like(ctx.valid)
            leakfree = True
            cfgs = configs
            for c in cfgs:
                for s in seeds:
                    r = train_eval(ctx, c, s, allp, allp, allp, fit_m, val_m, test_m,
                                   terminal_label_from_fit_months=leakfree, tag=f"{track}_{c}_s{s}")
                    r.update(test_years=ty, val_years=vy)
                    results.append(r)
                    save(f"track_{track}", dict(meta=meta, results=results))
        elif track == "B1":
            folds = b1_folds(ctx)
            for c in configs:
                for s in seeds:
                    for k, fb in enumerate(folds):
                        te = ctx.valid & np.isin(ctx.block_id, list(fb))
                        tr_all = ctx.valid & ~te
                        tr, va = carve_block_validation(ctx, tr_all)
                        r = train_eval(ctx, c, s, tr, va, te, tag=f"B1_f{k}_{c}_s{s}")
                        r.update(fold=k, n_test_blocks=len(fb))
                        results.append(r)
                        save("track_B1", dict(meta=meta, results=results))
        elif track == "B2":
            region, km = b2_regions(ctx)
            for c in args.b2_configs.split(","):
                for s in seeds:
                    for rid in range(6):
                        te = region == rid
                        tr_all = ctx.valid & ~te
                        tr, va = carve_block_validation(ctx, tr_all)
                        r = train_eval(ctx, c, s, tr, va, te, tag=f"B2_r{rid}_{c}_s{s}")
                        r.update(region=rid, centroid=km.cluster_centers_[rid].tolist())
                        results.append(r)
                        save("track_B2", dict(meta=meta, results=results))
        else:
            raise ValueError(f"unknown track {track}")


if __name__ == "__main__":
    main()
