#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pressure-level ensemble perturbation with TabGAN (z, t, u, v, q, r at the requested levels)  -  epsilon-band version.

Method (document "Controlling Spread in tabgan Synthetic Data", adapted to a grid, see tabgan_fix_spread.ipynb)
  1. wide TabGAN candidate pool (pregeneration_frac, loose filters, weak adversarial filter)
  2. hard epsilon band eps_j = k_tol * sigma_j (Chebyshev) around the real rows: reject (A) or project (B)
  3. farthest-point sampling mixed with random sampling
  4. every grid point picks randomly among its --knn nearest selected rows; the FINAL field is clipped to
     ERA5 +/- eps, so |member - ERA5| <= eps = eps_k * sigma holds at every grid point
Randomised version: per member AND per variable (reproducible from seed + 1000*i + j) a random k in
member = ERA5 + k(x) * (picked - ERA5), random eps_k, quantile filters, knn, random_frac, a bagged GAN training set
and a spatially varying k(x) = k * w(x). Use --no_random_params for the old fixed behaviour (--alpha, --k_tol, ...).
Protections against zero spread: tabgan's internal seed_everything() is redirected to the member seed; an existing
member is skipped only if it was made with the SAME settings; an empty pool stops the run; every GRIB is read back
to check that the target fields really changed.

Run  python <this script> --seed_test  first (1-2 minutes, synthetic data, no GRIB needed).

Example
  python tabgan_level.py --root /path/to/root --year 2026 --month 01 --day 17 --mode pressure --target_variables z --level 850
Input  : <root>/datasets/datain_YYYY_MM_DD/pressure_YYYY_MM_DD.grib
Output : <root>/datasets/sim_YYYY_MM_DD_<mode>/ens0<i>/pressure_YYYY_MM_DD.grib  (+ da_level.nc, metrics_level.csv, plots,
         ens_summary_level.csv)
"""

import argparse
import glob
import hashlib
import inspect
import json
import os
import random
import time
import types
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import cfgrib
import pygrib
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingRegressor
from tabgan.sampler import GANGenerator
import warnings
warnings.filterwarnings("ignore")
try:
    import torch
except ImportError:          # tabgan needs torch, so this should not happen
    torch = None


PRESSURE_BOUNDS = {"q": (0.0, None), "r": (0.0, 100.0)}     # physical limits applied after the perturbation

# ---- helpers begin (identical in tabgan_code.py and tabgan_level.py; same code as the notebook) --------------------
def set_seed(s):
    s = int(s) % (2**31 - 1)
    random.seed(s)
    np.random.seed(s)
    if torch is not None:
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)


_ACTIVE_SEED = [0]


def patch_tabgan_seed():
    """Redirect every `seed_everything` used inside tabgan to the CURRENT member seed."""
    import importlib, sys
    for name in ("tabgan.utils", "tabgan.abc_sampler", "tabgan.sampler"):
        try:
            importlib.import_module(name)
        except ImportError:
            pass

    def member_seed(*args, **kwargs):
        set_seed(_ACTIVE_SEED[0])

    patched = []
    for name, mod in list(sys.modules.items()):
        if name.startswith("tabgan") and hasattr(mod, "seed_everything"):
            if not hasattr(mod, "_original_seed_everything"):
                mod._original_seed_everything = mod.seed_everything
            mod.seed_everything = member_seed
            patched.append(name)
    return patched


# ---------- Step 1 : candidate pool ----------
def make_pool(var, df_train, df_test, cfg, seed):
    """Wide TabGAN candidate pool. Returns full rows (predictors + `var`), same columns as df_train."""
    _ACTIVE_SEED[0] = int(seed) % (2**31 - 1)
    patch_tabgan_seed()
    set_seed(seed)
    gen = GANGenerator(
        gen_x_times=cfg.gen_x_times, cat_cols=None, pregeneration_frac=cfg.pregeneration_frac,
        bot_filter_quantile=cfg.q_low, top_filter_quantile=cfg.q_high, is_post_process=cfg.is_post_process,
        adversarial_model_params=dict(cfg.adv_params, random_state=_ACTIVE_SEED[0]),
        only_generated_data=True,
        gen_params={"batch_size": cfg.batch_size, "patience": cfg.patience, "epochs": cfg.epochs})
    kw = dict(deep_copy=True, only_adversarial=False, use_adversarial=cfg.adversarial)
    if "only_generated_data" in inspect.signature(gen.generate_data_pipe).parameters:
        kw["only_generated_data"] = True     # newer versions: otherwise real rows can be mixed into the pool
    X, y = gen.generate_data_pipe(df_train.drop(columns=[var]), df_train[[var]].copy(),
                                  df_test.drop(columns=[var]), **kw)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y, dtype=float).reshape(-1)
    m = min(len(X), len(y))
    pool = X.iloc[:m].copy()
    pool[var] = y[:m]
    pool = pool[list(df_train.columns)].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    cols = list(df_train.columns)                                 # guard: a pool row must never be a copy of an ERA5 row
    is_copy = np.isin(pd.util.hash_pandas_object(pool[cols].round(6), index=False).to_numpy(),
                      pd.util.hash_pandas_object(df_train[cols].round(6), index=False).to_numpy())
    if is_copy.any():
        print(f"  WARNING {var}: {int(is_copy.sum())} of {len(pool)} pool rows were exact copies of ERA5 rows -> removed")
        pool = pool[~is_copy]
    if len(pool) == 0:
        raise RuntimeError(f"{var}: TabGAN returned an empty pool. Loosen the filters or set ADVERSARIAL = False.")
    return pool.reset_index(drop=True)


def scaler(real):
    return real.mean(), real.std().replace(0, 1).fillna(1)


# ---------- Step 2 : epsilon band ----------
def epsilon_band(pool, real, cfg, k=None):
    """Keep (A) or project (B) pool rows so every feature is within k*sigma of its nearest real row (Chebyshev)."""
    k = cfg.k_tol if k is None else k
    mu, sd = scaler(real)
    Zr = ((real - mu) / sd).to_numpy()
    Zg = ((pool[real.columns] - mu) / sd).to_numpy()
    d, idx = cKDTree(Zr).query(Zg, k=1, p=np.inf)
    inside = d <= k
    frac = float(inside.mean())
    option = cfg.eps_option
    if option == "auto":
        option = "A" if frac >= cfg.min_keep_frac else "B"
    if option == "A" and inside.sum() == 0:
        print("  WARNING: option A rejected every row -> using option B")
        option = "B"
    if option == "A":
        out = pool.loc[inside, real.columns]
    else:
        Zp = Zr[idx] + np.clip(Zg - Zr[idx], -k, k)
        out = pd.DataFrame(Zp * sd.to_numpy() + mu.to_numpy(), columns=real.columns)
    return out.reset_index(drop=True), frac, option


# ---------- Step 3 : farthest-point sampling ----------
def farthest_point(Z, n, start=0):
    sel = [int(start)]
    dist = np.sum((Z - Z[start]) ** 2, axis=1)
    dist[start] = -1.0                                  # a selected row can never be selected again
    for _ in range(min(n, len(Z)) - 1):
        i = int(dist.argmax())
        sel.append(i)
        dist = np.minimum(dist, np.sum((Z - Z[i]) ** 2, axis=1))
        dist[i] = -1.0
    return np.array(sel)


def select_diverse(kept, real, cfg, rng):
    n = min(len(kept), int(round(cfg.final_x * len(real))))
    if n >= len(kept):
        print(f"  note: only {len(kept)} rows passed the band (<= requested size), all are used")
        return kept
    mu, sd = scaler(real)
    Z = ((kept - mu) / sd).to_numpy()
    n_fps = int(round(n * (1.0 - cfg.random_frac)))
    chosen = np.zeros(len(kept), dtype=bool)
    if n_fps > 0:
        blocks = np.array_split(rng.permutation(len(kept)), int(np.ceil(len(kept) / cfg.fps_chunk)))
        for b in blocks:
            take = min(len(b), int(np.ceil(n_fps * len(b) / len(kept))))
            if take > 0:
                chosen[b[farthest_point(Z[b], take, rng.integers(len(b)))]] = True
    rest = np.flatnonzero(~chosen)
    extra = min(max(n - int(chosen.sum()), 0), len(rest))
    chosen[rng.choice(rest, size=extra, replace=False)] = True
    return kept.loc[chosen].reset_index(drop=True)


# ---------- section 8 : metrics on the selected rows ----------
def pool_metrics(var, final, real, real_test, cfg, seed, tstr=True):
    rng = np.random.default_rng(int(seed))
    mu, sd = scaler(real)
    Zr = ((real - mu) / sd).to_numpy()
    Zs = ((final[real.columns] - mu) / sd).to_numpy()
    tree = cKDTree(Zr)
    cheb = tree.query(Zs, k=1, p=np.inf)[0]
    dcr = tree.query(Zs, k=1)[0]

    def pairwise(Z):
        i, j = rng.integers(len(Z), size=(2, 20000))
        return float(np.linalg.norm(Z[i] - Z[j], axis=1).mean())

    ratio = (final[real.columns].std() / sd)
    m = {"std_ratio_mean": float(ratio.mean()), "std_ratio_target": float(ratio[var]),
         "pairwise_dist_ratio": pairwise(Zs) / (pairwise(Zr) + 1e-12),
         "cheb_p95": float(np.quantile(cheb, 0.95)), "cheb_max": float(cheb.max()),
         "dcr_min": float(dcr.min()), "dcr_p05": float(np.quantile(dcr, 0.05)),
         "frac_dcr_below_0.05": float((dcr < 0.05).mean()),
         "ks_mean": float(np.mean([ks_2samp(real[c], final[c]).statistic for c in real.columns])),
         "corr_diff_mean": float(np.nanmean(np.abs(real.corr().to_numpy() - final[real.columns].corr().to_numpy())))}
    if tstr and real.shape[1] > 1:
        X = [c for c in real.columns if c != var]

        def sample(d):
            return d.iloc[rng.choice(len(d), size=min(len(d), 20000), replace=False)]

        test = sample(real_test[real.columns])          # next day: held-out real data
        for label, data in (("trtr", real), ("tstr", final)):
            tr = sample(data)
            model = HistGradientBoostingRegressor(max_iter=150, random_state=0).fit(tr[X], tr[var])
            m[f"{label}_rmse"] = float(np.sqrt(np.mean((model.predict(test[X]) - test[var]) ** 2)) / sd[var])
    return m


# ---------- transforms (section 9 : skewed variables) ----------
def transform(df, cfg):
    out = df.astype(float).copy()
    for c in cfg.log_vars:
        if c in out.columns:
            out[c] = np.log1p(np.clip(out[c], 0, None) / cfg.log_scale)
    return out


def inverse(var, x, cfg):
    return np.expm1(x) * cfg.log_scale if var in cfg.log_vars else x


def drop_flat_columns(var, real, real_test, cfg):
    """Remove predictors that are (almost) constant, e.g. snow depth `sd`: their quantile range is [x, x]."""
    flat = [c for c in real.columns if c != var and any(
        d[c].quantile(cfg.q_low) == d[c].quantile(cfg.q_high) for d in (real, real_test))]
    if flat:
        print(f"  {var}: almost-constant predictors left out: {flat}")
    return real.drop(columns=flat), real_test.drop(columns=flat)


# ---------- Step 4 : selected rows -> one value per grid point ----------
def rows_to_values(var, final, real, cfg, rng):
    """For every grid point pick randomly among the KNN selected rows with the closest predictors."""
    X = [c for c in real.columns if c != var]
    mu, sd = scaler(real[X])
    k = int(max(1, min(cfg.knn, len(final))))
    idx = cKDTree(((final[X] - mu) / sd).to_numpy()).query(((real[X] - mu) / sd).to_numpy(), k=k)[1]
    idx = np.asarray(idx).reshape(len(real), -1)
    return final[var].to_numpy()[idx[np.arange(len(real)), rng.integers(0, idx.shape[1], size=len(real))]]


def draw_member_params(cfg, seed):
    """Random parameters of ONE member and ONE variable (reproducible from `seed`).
    k_mult : k in  member = ERA5 + k * (picked - ERA5)
    eps_k  : eps = eps_k * sigma (band of step 2 and final clip)"""
    if not cfg.random_params:
        return dict(k_mult=cfg.alpha, eps_k=cfg.k_tol, q_low=cfg.q_low, q_high=cfg.q_high,
                    knn=cfg.knn, random_frac=cfg.random_frac)
    r = np.random.default_rng(int(seed) + 7919)
    u = lambda lo_hi: float(r.uniform(*lo_hi))
    return dict(k_mult=u(cfg.k_mult_range), eps_k=u(cfg.eps_range), q_low=u(cfg.q_low_range),
                q_high=u(cfg.q_high_range), knn=int(r.integers(cfg.knn_range[0], cfg.knn_range[1] + 1)),
                random_frac=u(cfg.random_frac_range))


def grid_to_flat(arr, index, lat, lon):
    """2-D array (lat, lon) -> flat array in the row order of `index` (inverse of to_grid_array)."""
    return pd.DataFrame(arr, index=pd.Index(lat, name="latitude"), columns=pd.Index(lon, name="longitude")) \
             .stack().reindex(index).to_numpy()


def spread_field(index, lat, lon, amp, corr, rng):
    """w(x) > 0, mean 1: random (spatially correlated) multiplier so the spread is NOT the same everywhere."""
    if amp <= 0:
        return np.ones(len(index))
    z = rng.standard_normal((len(lat), len(lon)))
    if corr > 0:
        z = gaussian_filter(z, sigma=corr, mode="nearest")
    z = (z - z.mean()) / (z.std() + 1e-12)
    w = np.exp(amp * z - 0.5 * amp ** 2)                       # lognormal, E[w] = 1
    w = np.nan_to_num(grid_to_flat(w, index, lat, lon), nan=1.0)
    return w


def generate_variable(var, df_train, df_test, cfg, seed, index, lat, lon, bounds):
    """One perturbed field for `var` + its metrics.
    member = ERA5 + k(x) * (picked - ERA5), k(x) = k * w(x), k random per member/variable, w(x) random field.
    Guarantee: |member - ERA5| <= eps = eps_k * sigma (in log units for the variables of LOG_VARS)."""
    real, real_test = drop_flat_columns(var, transform(df_train, cfg), transform(df_test, cfg), cfg)
    truth = real[var].to_numpy()
    sigma = float(truth.std())
    P = draw_member_params(cfg, seed)
    c = types.SimpleNamespace(**dict(vars(cfg), k_tol=P["eps_k"], q_low=P["q_low"], q_high=P["q_high"],
                                     knn=P["knn"], random_frac=P["random_frac"]))
    eps = c.k_tol * sigma
    rng = np.random.default_rng(int(seed))
    w = spread_field(index, lat, lon, c.spread_amp if c.random_params else 0.0, c.spread_corr, rng)
    kfield = P["k_mult"] * w                                    # k(x): non-constant, random
    info = {"var": var, "method": c.method, "k": c.k_tol, "k_mult": P["k_mult"], "q_low": c.q_low,
            "q_high": c.q_high, "knn": c.knn, "random_frac": c.random_frac}

    if c.method == "noise":                                     # section 10
        pert = kfield * rng.uniform(-eps, eps, size=len(truth))
    else:
        if c.bagging:                                           # bagging: bootstrap rows for THIS member's GAN
            bag = rng.integers(0, len(real), size=max(10, int(round(c.bag_frac * len(real)))))
            real_fit = real.iloc[bag].reset_index(drop=True)
            info["bag_rows"] = len(real_fit)
        else:
            real_fit = real
        pool = make_pool(var, real_fit, real_test, c, seed)
        kept, frac, option = epsilon_band(pool, real, c)
        final = select_diverse(kept, real, c, rng)
        info.update(pool_rows=len(pool), kept_frac=frac, eps_option=option, final_rows=len(final))
        info.update(pool_metrics(var, final, real, real_test, c, seed, tstr=c.tstr))
        pert = kfield * (rows_to_values(var, final, real, c, rng) - truth)

    info["grid_frac_clipped"] = float((np.abs(pert) > eps).mean())
    field = truth + np.clip(pert, -eps, eps)
    field = smooth_perturbation(truth, field, index, lat, lon, c.smooth)
    field = truth + np.clip(field - truth, -eps, eps)           # smoothing rescales: enforce the band again
    original = df_train[var].to_numpy(dtype=float)
    out = apply_bounds(var, inverse(var, field, c), bounds)
    if sigma == 0:
        out = original.copy()
    info["grid_max_pert_over_eps"] = float(np.max(np.abs(transform(pd.DataFrame({var: out}), c)[var] - truth))
                                           / (eps + 1e-30))
    return out, info


def sweep_k(var, df_train, df_test, cfg, ks=(0.25, 0.5, 0.75, 1.0)):
    """Section 8: train ONE pool, then compare several k (steps 2-3) without retraining."""
    real, real_test = drop_flat_columns(var, transform(df_train, cfg), transform(df_test, cfg), cfg)
    pool = make_pool(var, real, real_test, cfg, cfg.seed)
    rows = []
    for k in ks:
        kept, frac, option = epsilon_band(pool, real, cfg, k=k)
        final = select_diverse(kept, real, cfg, np.random.default_rng(cfg.seed))
        rows.append({"k": k, "kept_frac": frac, "option": option,
                     **pool_metrics(var, final, real, real_test, cfg, cfg.seed, tstr=cfg.tstr)})
    return pd.DataFrame(rows)


# ---------- skip / GRIB safety ----------
def signature(cfg, extra):
    d = {k: v for k, v in vars(cfg).items() if k not in ("overwrite", "members", "tstr")}
    return hashlib.md5(json.dumps([d, extra], sort_keys=True, default=str).encode()).hexdigest()


def is_done(output, sig_file, sig, cfg):
    return (not cfg.overwrite and os.path.isfile(output) and os.path.isfile(sig_file)
            and open(sig_file).read() == sig)


def check_grib(input_grib, output):
    """Read the written GRIB back and count the messages that differ from the input."""
    a, b = pygrib.open(input_grib), pygrib.open(output)
    changed = [f"{x.shortName}@{x.level} {x.validDate}" for x, y in zip(a, b)
               if not np.ma.allclose(x.values, y.values, rtol=0, atol=0)]
    a.close(); b.close()
    return changed


def to_grid_array(values, index, lat, lon):
    """flat array (row order of `index`, a MultiIndex latitude/longitude) -> 2-D array (lat, lon) in GRIB order."""
    s = pd.Series(np.asarray(values, dtype=float), index=index)
    return s.unstack("longitude").reindex(index=lat, columns=lon).to_numpy()


def to_dataset(fields, index, lat, lon):
    return xr.Dataset({v: (("latitude", "longitude"), to_grid_array(f, index, lat, lon)) for v, f in fields.items()},
                      coords={"latitude": lat, "longitude": lon})


def smooth_perturbation(truth, field, index, lat, lon, sigma):
    """Optional: give the perturbation a spatial correlation length of `sigma` grid points (std is preserved)."""
    if sigma <= 0:
        return field
    pert = to_grid_array(field - truth, index, lat, lon)
    pert = np.nan_to_num(pert)
    if pert.std() == 0:
        return field
    sm = gaussian_filter(pert, sigma=sigma, mode="nearest")
    sm *= pert.std() / (sm.std() + 1e-12)
    flat = pd.DataFrame(sm, index=pd.Index(lat, name="latitude"), columns=pd.Index(lon, name="longitude")) \
             .stack().reindex(index).to_numpy()
    return truth + flat


def apply_bounds(var, field, bounds):
    lo, hi = bounds.get(var, (None, None))
    return field if (lo is None and hi is None) else np.clip(field, lo, hi)


def ensemble_report(nc_files, ref, variables, out_csv):
    """Normalised (by ERA5 std) spread / member error of all members found on disk."""
    if len(nc_files) < 2:
        print("ensemble report: need >= 2 members"); return
    dsets = [xr.open_dataset(f) for f in nc_files]
    rows = []
    for v in variables:
        M = np.stack([d[v].values for d in dsets])
        truth = ref[v].values
        s = float(truth.std()) + 1e-12
        spread = float(M.std(axis=0, ddof=1).mean() / s)
        err = float(np.mean([np.sqrt(np.mean((m - truth) ** 2)) for m in M]) / s)
        ssr = spread / (float(np.sqrt(np.mean((M.mean(0) - truth) ** 2))) / s + 1e-12)
        min_diff = float(min(np.abs(M[a] - M[b]).max() for a in range(len(M)) for b in range(a)) / s)
        if min_diff == 0:
            print(f"  WARNING {v}: at least two members are EXACTLY identical -> run the seed test")
        rows.append({"var": v, "members": len(M), "spread": spread, "err": err, "ssr": ssr,
                     "closest_pair_maxdiff": min_diff})
        if spread < 1e-3:
            print(f"  WARNING {v}: normalised spread {spread:.2e} -> members are (almost) identical")
    rep = pd.DataFrame(rows)
    rep.to_csv(out_csv, index=False)
    print("\nEnsemble report (spread/err are fractions of the ERA5 std):")
    print(rep.round(4).to_string(index=False))
    for d in dsets:
        d.close()


def save_plots(ens_dir, tag, ref, da, tv, title):
    import cartopy.crs as ccrs
    fig, axs = plt.subplots(1, len(tv), figsize=(5 * len(tv), 4), squeeze=False)
    for ax, v in zip(axs[0], tv):
        sns.kdeplot(da[v].values.ravel(), ax=ax, fill=True, color="blue", alpha=0.5, label=f"Generated {v}")
        sns.kdeplot(ref[v].values.ravel(), ax=ax, color="red", linestyle="dashed", label=f"Observed {v}")
        ax.set_xlabel(v); ax.set_ylabel("Density"); ax.set_title(f"KDE {v}"); ax.legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(f"{ens_dir}/kde{tag}.png", dpi=100); plt.close(fig)

    fig, axs = plt.subplots(3, len(tv), figsize=(5 * len(tv), 11), squeeze=False,
                            subplot_kw={"projection": ccrs.PlateCarree()})
    lon, lat = ref.longitude.values, ref.latitude.values
    for j, v in enumerate(tv):
        panels = [(f"{v} ERA5", ref[v].values), (f"{v} member", da[v].values),
                  (f"{v} member - ERA5", da[v].values - ref[v].values)]
        for r, (t, arr) in enumerate(panels):
            ax = axs[r, j]
            im = ax.contourf(lon, lat, arr, 20, transform=ccrs.PlateCarree())
            ax.coastlines(); ax.set_title(t); fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(f"{ens_dir}/compare{tag}.png", dpi=100); plt.close(fig)


def plot_ensemble(nc_files, ref, variables, out_dir, tag):
    """Overview of ALL members + ERA5: one KDE figure, and one map figure per variable
    (ERA5, every member on a common colour scale, ensemble mean, ensemble spread)."""
    if not nc_files:
        return
    dsets = [xr.open_dataset(f) for f in nc_files]
    n = len(dsets)

    # 1) KDE of every member vs ERA5 (a failure here must not prevent the maps)
    try:
        fig, axs = plt.subplots(1, len(variables), figsize=(5 * len(variables), 4), squeeze=False)
        for ax, v in zip(axs[0], variables):
            for k, d in enumerate(dsets):
                sns.kdeplot(d[v].values.ravel(), ax=ax, color="tab:blue", alpha=0.35, linewidth=1,
                            label="members" if k == 0 else None)
            sns.kdeplot(ref[v].values.ravel(), ax=ax, color="red", linestyle="dashed", linewidth=2, label="ERA5")
            ax.set_xlabel(v); ax.set_ylabel("Density"); ax.set_title(f"{v}: {n} members vs ERA5"); ax.legend()
        fig.tight_layout(); fig.savefig(f"{out_dir}/ensemble_kde{tag}.png", dpi=110); plt.close(fig)
    except Exception as e:
        plt.close("all"); print(f"  ensemble KDE skipped: {e}")

    # 2) maps: ERA5, all members, ensemble mean, ensemble spread
    import cartopy.crs as ccrs
    lon, lat = ref.longitude.values, ref.latitude.values
    for v in variables:
        M = np.stack([d[v].values for d in dsets])
        truth = ref[v].values
        vmin, vmax = float(min(truth.min(), M.min())), float(max(truth.max(), M.max()))
        if vmax <= vmin:
            vmax = vmin + 1e-9
        levels = np.linspace(vmin, vmax, 21)
        spread = M.std(axis=0, ddof=1) if n > 1 else np.zeros_like(truth)
        panels = [("ERA5", truth, levels)] + [(f"member {k+1}", M[k], levels) for k in range(n)] \
                 + [("ensemble mean", M.mean(0), levels), ("ensemble spread (std)", spread, 20)]
        ncols = 4
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.6 * nrows), squeeze=False,
                                subplot_kw={"projection": ccrs.PlateCarree()})
        for ax in axs.ravel():
            ax.set_visible(False)
        for ax, (t, arr, lv) in zip(axs.ravel(), panels):
            ax.set_visible(True)
            im = ax.contourf(lon, lat, arr, lv, transform=ccrs.PlateCarree(), extend="both")
            ax.coastlines(); ax.set_title(f"{v} - {t}", fontsize=10); fig.colorbar(im, ax=ax, shrink=0.7)
        fig.tight_layout(); fig.savefig(f"{out_dir}/ensemble_maps_{v}{tag}.png", dpi=90); plt.close(fig)
    for d in dsets:
        d.close()
# ---- helpers end ----------------------------------------------------------------------------------------------

def collect_metrics(nc_files, name, out_csv):
    paths = [os.path.join(os.path.dirname(f), name) for f in nc_files]
    tables = [pd.read_csv(p) for p in paths if os.path.isfile(p)]
    if not tables:
        return
    mean = pd.concat(tables).groupby("var").mean(numeric_only=True)
    mean.to_csv(out_csv)
    print("\nDocument metrics (mean over members; targets: std_ratio 0.9-1.1, cheb_p95 <= k, tstr close to trtr):")
    print(mean.T.round(4).to_string())

import importlib.metadata
import tabgan.abc_sampler as _abs


def tabgan_info():
    print("tabgan version:", importlib.metadata.version("tabgan"))
    _fn = getattr(_abs, "_original_seed_everything", getattr(_abs, "seed_everything", None))
    print(inspect.getsource(_fn) if _fn else "no seed_everything in tabgan.abc_sampler")


def seed_test(cfg, n_rows=2000, epochs=5):
    rng = np.random.default_rng(0)
    base = rng.normal(size=(n_rows, 4))
    base[:, 1] += 0.7 * base[:, 0]
    df = pd.DataFrame(base, columns=["a", "b", "c", "d"])          # synthetic demo table
    c = types.SimpleNamespace(**dict(vars(cfg), epochs=epochs, adversarial=False))
    target = df.columns[0]
    global patch_tabgan_seed
    fixed_patch = patch_tabgan_seed
    for label in ("untouched", "fixed"):
        if label == "untouched":
            import sys
            for name, mod in list(sys.modules.items()):
                if name.startswith("tabgan") and hasattr(mod, "_original_seed_everything"):
                    mod.seed_everything = mod._original_seed_everything
            patch_tabgan_seed = lambda: []
        else:
            patch_tabgan_seed = fixed_patch
        try:
            a, b = make_pool(target, df, df, c, 1), make_pool(target, df, df, c, 2)
        finally:
            patch_tabgan_seed = fixed_patch
        same = a.shape == b.shape and np.allclose(a.to_numpy(), b.to_numpy())
        copies = len(a.merge(df.drop_duplicates(), how="inner"))
        print(f"{label:9s} | pool rows {len(a)} / {len(b)} | identical = {same} | exact_copies = {copies}")


def add_common_args(p):
    """Settings shared by tabgan_code.py and tabgan_level.py (defaults = the notebook tabgan_fix_spread.ipynb)."""
    p.add_argument("--method", default="tabgan", choices=["tabgan", "noise"],
                   help="tabgan (document sections 5-7) | noise (section 10 baseline, no GAN)")
    p.add_argument("--members", type=int, default=10, help="number of ensemble members")
    p.add_argument("--seed", type=int, default=42, help="base seed (member i / variable j uses seed + 1000*i + j)")
    # step 1: candidate pool
    p.add_argument("--gen_x_times", type=float, default=3.0)
    p.add_argument("--pregeneration_frac", type=int, default=10, help="size of the candidate pool, integer (lower it if RAM is short)")
    p.add_argument("--q_low", type=float, default=0.01, help="bottom filter quantile")
    p.add_argument("--q_high", type=float, default=0.99, help="top filter quantile")
    p.add_argument("--is_post_process", action="store_true", help="tabgan quantile post-processing (can reject every row)")
    p.add_argument("--no_adversarial", action="store_true", help="switch the LightGBM adversarial filter off")
    p.add_argument("--adv_max_depth", type=int, default=2)
    p.add_argument("--adv_max_bin", type=int, default=50)
    p.add_argument("--adv_lr", type=float, default=0.02)
    p.add_argument("--adv_n_estimators", type=int, default=50)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=500)
    p.add_argument("--patience", type=int, default=20)
    # step 2: epsilon band
    p.add_argument("--k_tol", type=float, default=0.75, help="eps_j = k_tol * sigma_j (typical 0.25 ... 1.0): main spread / error knob")
    p.add_argument("--eps_option", default="auto", choices=["A", "B", "auto"], help="A reject | B project | auto")
    p.add_argument("--min_keep_frac", type=float, default=0.20, help="auto: use A if the kept fraction is at least this")
    p.add_argument("--log_vars", nargs="*", default=["tp"], help="skewed variables handled on log1p(x / log_scale)")
    p.add_argument("--log_scale", type=float, default=1e-4)
    # step 3: farthest-point sampling
    p.add_argument("--final_x", type=float, default=2.0, help="rows kept = final_x * number of grid points")
    p.add_argument("--random_frac", type=float, default=0.5, help="0 = pure farthest-point, 0.5 = half farthest-point / half random")
    p.add_argument("--fps_chunk", type=int, default=20000)
    # step 4: rows -> grid field
    p.add_argument("--alpha", type=float, default=1.0, help="member = ERA5 + clip(alpha * (picked - ERA5), -eps, +eps)")
    p.add_argument("--knn", type=int, default=50, help="each grid point picks randomly among its K nearest selected rows")
    p.add_argument("--smooth", type=float, default=0.0, help="optional spatial smoothing (grid points) of the perturbation, 0 = off")
    # randomisation (per member and per variable)
    p.add_argument("--no_random_params", action="store_true", help="old behaviour: fixed --alpha, --k_tol, --q_low/--q_high, --knn, --random_frac")
    p.add_argument("--k_mult_range", type=float, nargs=2, default=[0.2, 1.0], help="k in member = ERA5 + k * (picked - ERA5)")
    p.add_argument("--eps_range", type=float, nargs=2, default=[0.25, 1.0], help="k_eps in eps = k_eps * sigma (hard band and final clip)")
    p.add_argument("--q_low_range", type=float, nargs=2, default=[0.005, 0.05], help="random lower quantile filter")
    p.add_argument("--q_high_range", type=float, nargs=2, default=[0.95, 0.995], help="random upper quantile filter")
    p.add_argument("--knn_range", type=int, nargs=2, default=[10, 100], help="random number of neighbours (integer)")
    p.add_argument("--random_frac_range", type=float, nargs=2, default=[0.2, 0.8], help="random share of random vs farthest-point sampling")
    p.add_argument("--no_bagging", action="store_true", help="train every GAN on all grid rows instead of a bootstrap resample")
    p.add_argument("--bag_frac", type=float, default=0.8, help="bootstrap sample size = bag_frac * rows (drawn WITH replacement)")
    p.add_argument("--spread_amp", type=float, default=0.5, help="spatially varying k(x) = k * w(x), w lognormal with mean 1; 0 = k constant in space")
    p.add_argument("--spread_corr", type=float, default=5.0, help="correlation length (grid points) of w(x); 0 = independent point by point")
    p.add_argument("--no_tstr", action="store_true", help="skip the train-on-synthetic / test-on-real check (faster)")
    p.add_argument("--overwrite", action="store_true", help="regenerate members even if they exist with the same settings")
    p.add_argument("--seed_test", action="store_true", help="run the 1-2 minute seed test on synthetic data and exit")


def make_cfg(a, parser):
    cfg = types.SimpleNamespace(
        method=a.method, members=a.members, seed=a.seed, gen_x_times=a.gen_x_times,
        pregeneration_frac=a.pregeneration_frac, q_low=a.q_low, q_high=a.q_high, is_post_process=a.is_post_process,
        adversarial=not a.no_adversarial,
        adv_params={"metrics": "AUC", "max_depth": a.adv_max_depth, "max_bin": a.adv_max_bin,
                    "learning_rate": a.adv_lr, "n_estimators": a.adv_n_estimators},
        epochs=a.epochs, batch_size=a.batch_size, patience=a.patience, k_tol=a.k_tol, eps_option=a.eps_option,
        min_keep_frac=a.min_keep_frac, log_vars=list(a.log_vars), log_scale=a.log_scale, final_x=a.final_x,
        random_frac=a.random_frac, fps_chunk=a.fps_chunk, alpha=a.alpha, knn=a.knn, smooth=a.smooth,
        tstr=not a.no_tstr, overwrite=a.overwrite, random_params=not a.no_random_params,
        k_mult_range=tuple(a.k_mult_range), eps_range=tuple(a.eps_range), q_low_range=tuple(a.q_low_range),
        q_high_range=tuple(a.q_high_range), knn_range=tuple(a.knn_range), random_frac_range=tuple(a.random_frac_range),
        bagging=not a.no_bagging, bag_frac=a.bag_frac, spread_amp=a.spread_amp, spread_corr=a.spread_corr)
    if not (0 < cfg.bag_frac <= 1 and cfg.spread_amp >= 0 and cfg.knn_range[0] >= 1):
        parser.error("--bag_frac must be in (0, 1], --spread_amp >= 0 and --knn_range >= 1")
    if not (cfg.k_tol > 0 and cfg.alpha > 0 and cfg.members >= 2):
        parser.error("--k_tol and --alpha must be > 0 and --members >= 2")
    return cfg


def require(parser, a, names):
    missing = [n for n in names if getattr(a, n) in (None, [])]
    if missing:
        parser.error("the following arguments are required: " + ", ".join("--" + n for n in missing))



def run_pressure(args, cfg):
    Y, M, D, MODE = args.year, args.month, args.day, args.mode
    tv, levels = args.target_variables, [int(x) for x in args.level]
    assert len(levels) == len(tv), "give one --level per --target_variables"
    print(tv)
    datain_dir = f"{args.root}/datasets/datain_{Y}_{M}_{D}"
    sim_dir = f"{args.root}/datasets/sim_{Y}_{M}_{D}_{MODE}"
    os.makedirs(sim_dir, exist_ok=True)

    train_date = pd.Timestamp((datetime(int(Y), int(M), int(D)) - timedelta(days=1)).replace(hour=0))
    test_date = train_date + pd.Timedelta(days=1)
    input_grib = f"{datain_dir}/pressure_{Y}_{M}_{D}.grib"

    dss = cfgrib.open_dataset(input_grib, backend_kwargs={"indexpath": ""})       # opened ONCE
    LAT, LON = dss.latitude.values, dss.longitude.values          # grid order of the GRIB file
    df = dss.to_dataframe().loc[:, "z":]
    LEVEL_DATA = {}
    for lev in sorted(set(levels)):
        d = df.xs(lev, level="isobaricInhPa")
        LEVEL_DATA[lev] = (d.loc[train_date], d.loc[test_date])
    REFD = {}
    for var, lev in zip(tv, levels):
        assert var in LEVEL_DATA[lev][0].columns, f"{var} not found (available: {list(LEVEL_DATA[lev][0].columns)})"
        REFD[var] = LEVEL_DATA[lev][0][var].to_numpy(dtype=float)
    INDEX = LEVEL_DATA[levels[0]][0].index
    REF = to_dataset(REFD, INDEX, LAT, LON)
    dic_names = {"z": "Geopotential", "r": "Relative humidity", "q": "Specific humidity", "t": "Temperature",
                 "u": "U component of wind", "v": "V component of wind"}
    target_date = str(train_date)

    done_files = []
    for i in range(cfg.members):
        ens_dir = f"{sim_dir}/ens{i+1}"
        os.makedirs(ens_dir, exist_ok=True)
        output = f"{ens_dir}/pressure_{Y}_{M}_{D}.grib"
        sig_file, sig = f"{ens_dir}/config_level.sig", signature(cfg, [tv, levels])
        done_files.append(f"{ens_dir}/da_level.nc")
        if is_done(output, sig_file, sig, cfg) and os.path.isfile(done_files[-1]):
            print(f"{output} exists with the same settings -> skipped"); continue
        if os.path.isfile(output):
            print(f"{output} exists but was made with other (or unknown) settings -> regenerated")
        if os.path.isfile(sig_file):
            os.remove(sig_file)
        t0 = time.time()
        fields, infos = {}, []
        for j, (var, lev) in enumerate(zip(tv, levels)):
            df_train, df_test = LEVEL_DATA[lev]
            seed = cfg.seed + 1000 * i + j
            fields[var], info = generate_variable(var, df_train, df_test, cfg, seed, df_train.index, LAT, LON,
                                                  PRESSURE_BOUNDS)
            infos.append(dict(info, level=lev))
        pd.DataFrame(infos).to_csv(f"{ens_dir}/metrics_level.csv", index=False)
        da = to_dataset(fields, INDEX, LAT, LON)
        da.to_netcdf(f"{ens_dir}/da_level.nc")
        print(f"member {i+1} ({time.time()-t0:.0f}s): " + " | ".join(
            f"{v}@{l} rmse/std {np.sqrt(np.mean((da[v].values - REF[v].values) ** 2)) / (REF[v].values.std() + 1e-12):.3f}"
            for v, l in zip(tv, levels)))
        try:
            save_plots(ens_dir, "_level", REF, da, tv, f"member {i+1} | k {cfg.k_tol} | alpha {cfg.alpha} | knn {cfg.knn}")
        except Exception as e:                       # plots must never stop the ensemble generation
            print(f"  plots skipped: {e}")

        ### Pygrib
        grbs = pygrib.open(input_grib)
        modified_messages = []
        for grb in grbs:
            for var, level in zip(tv, levels):
                if dic_names[var] in grb.name and str(grb.validDate) == target_date and grb.level == level:
                    print(f"Modifying {grb.name} for {grb.validDate}")
                    grb.values = da[var].values
            modified_messages.append(grb.tostring())
        grbs.close()
        with open(output, "wb") as out_file:
            for grb_str in modified_messages:
                out_file.write(grb_str)
        changed = check_grib(input_grib, output)
        print(f"Modified GRIB file saved as {output}\n  GRIB messages changed: {changed}")
        if len(changed) < len(tv):
            print(f"  WARNING: expected {len(tv)} changed messages, got {len(changed)} -> check names / dates / levels")
        else:
            with open(sig_file, "w") as fh:
                fh.write(sig)

    collect_metrics(done_files, "metrics_level.csv", f"{sim_dir}/metrics_summary_level.csv")
    ensemble_report(done_files, REF, tv, f"{sim_dir}/ens_summary_level.csv")
    try:
        plot_ensemble(done_files, REF, tv, sim_dir, "_level")   # -> ensemble_kde_level.png, ensemble_maps_<var>_level.png
    except Exception as e:
        print(f"ensemble plots skipped: {e}")


def main():
    parser = argparse.ArgumentParser(description="TabGAN ensemble perturbation of ERA5 pressure-level fields (epsilon band)")
    parser.add_argument("--root", help="Your root directory")
    parser.add_argument("--year", help="Year (e.g., 2025)")
    parser.add_argument("--month", help="Month (e.g., 03)")
    parser.add_argument("--day", help="Day (e.g., 01)")
    parser.add_argument("--target_variables", nargs="+", default=["z"],
                        help="List of target variables to process (e.g., z t u v q r)")
    parser.add_argument("--level", nargs="+", help="level to perturb (one per target variable)")
    parser.add_argument("--mode", help="surface | pressure | both")
    add_common_args(parser)
    args = parser.parse_args()
    cfg = make_cfg(args, parser)
    if args.seed_test:
        tabgan_info(); seed_test(cfg); return
    require(parser, args, ["root", "year", "month", "day", "mode", "level"])
    run_pressure(args, cfg)


if __name__ == "__main__":
    main()

