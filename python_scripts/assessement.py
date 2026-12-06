import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
import matplotlib.pyplot as plt

# ------------------------- CONFIG -------------------------
ROOT  = Path.home() / "workdir/datasets"
OUT   = ROOT / "GLOBAL_WRFGEN_EVALUATION" / "notebook_eval"
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

CTRL    = "ens0"
MEMBERS = [f"ens{i}" for i in range(1, 11)]
ALL     = [CTRL] + MEMBERS
N       = len(MEMBERS)

SPINUP_H = 0      # drop lead times shorter than this (hours since first wrfout)
STRIDE   = 3      # spatial subsampling for rank histogram / reliability (speed)
PCTL     = 90     # percentile of ERA5 used as the event threshold for Brier/reliability
N_BOOT   = 2000
SHP      = Path.home() / "workdir" / "shapefile" / "maroc-world.shp"   # your shapefile

ACC_H   = 6      # precipitation accumulation window in hours (6, 12 or 24); windows end at lead = ACC_H, 2*ACC_H, ...
ACC_MIN = 0.1    # mm per window: totals below this are set to 0 (WRF and ERA5)

VARS = {
    "T2":   dict(label="2 m temperature",  unit="°C"),
    "WS10": dict(label="10 m wind speed",  unit="m/s"),
    "PSFC": dict(label="Surface pressure", unit="hPa"),   # NB: WRF vs ERA5 terrain mismatch -> bias expected
    # precipitation: WRF RAINNC+RAINC vs ERA5 tp. thr_min = floor for the p90 event threshold
    "PRECIP_ACC": dict(label=f"Precipitation ({ACC_H} h total)", unit="mm",   thr_min=1.0),   # main metric
    "PRECIP":     dict(label="Precipitation (hourly rate)",      unit="mm/h", thr_min=0.1),   # secondary: intensity / timing
}
# variables read from WRF/ERA5 (PRECIP_ACC is derived from the hourly PRECIP rate, so it needs no new cache)
STORED = [v for v in VARS if v != "PRECIP_ACC"] + (["PRECIP"] if "PRECIP_ACC" in VARS and "PRECIP" not in VARS else [])
PRECIP_MIN = 0.1   # mm/h: rates below this are set to 0 in WRF and in ERA5 (a wet-hour definition; kills ERA5 drizzle)

DAYS = sorted(p.name[4:14] for p in ROOT.glob("sim_*_surface"))
print(len(DAYS), "simulation days:", DAYS)

## 1. Load WRF outputs (cached as .npz per day)

def wrf_precip(ds):
    """Accumulated precipitation since the start of the run (mm): RAINNC + RAINC (+ bucket counters if used)."""
    tot, found = np.zeros(ds["XLAT"].isel(Time=0).shape, "float32"), False
    bucket = float(ds.attrs.get("BUCKET_MM", -1))
    for acc, cnt in [("RAINNC", "I_RAINNC"), ("RAINC", "I_RAINC")]:
        if acc in ds:
            found = True
            tot += ds[acc].isel(Time=0).values.astype("float32")
            if cnt in ds and bucket > 0:
                tot += ds[cnt].isel(Time=0).values.astype("float32") * bucket
    if not found:
        raise KeyError("RAINNC / RAINC not found in wrfout")
    return tot

def precip_rate(acc, hours, axis):
    """Accumulated precipitation (mm) -> mean rate (mm/h) over each output interval. First step = NaN."""
    a = np.moveaxis(acc, axis, 0)
    out = np.full(a.shape, np.nan, "float32")
    dt = np.diff(hours).reshape((-1,) + (1,) * (a.ndim - 1))
    out[1:] = np.maximum(np.diff(a, axis=0), 0) / dt          # max(.,0): guards against bucket resets / restarts
    return np.moveaxis(out, 0, axis)

def dry_cut(x, thr=None):
    """Set values below thr (default PRECIP_MIN) to exactly 0 (NaN is kept)."""
    return np.where(x < (PRECIP_MIN if thr is None else thr), 0.0, x).astype("float32")

def precip_window(rate, hours, axis, win):
    """Hourly-interval rates (mm/h) -> totals (mm) over non-overlapping windows of `win` h.
    Only the times hours = win, 2*win, ... carry a value (sum over (h-win, h]); all other times are NaN."""
    r = np.moveaxis(rate, axis, 0)
    amt = r * np.r_[np.nan, np.diff(hours)].reshape((-1,) + (1,) * (r.ndim - 1))     # mm per output interval
    out = np.full(r.shape, np.nan, "float32")
    idx = {int(round(h)): k for k, h in enumerate(hours)}
    for k, h in enumerate(hours):
        h = int(round(h))
        if h >= win and h % win == 0 and (h - win) in idx:
            out[k] = amt[idx[h - win] + 1:k + 1].sum(0)
    return np.moveaxis(out, 0, axis)

def wrf_fields(ds):
    g = lambda n: ds[n].isel(Time=0).values.astype("float32")
    out = {"T2": g("T2") - 273.15,
           "WS10": np.hypot(g("U10"), g("V10")),
           "PSFC": g("PSFC") / 100.0}
    if "PRECIP" in STORED:
        out["PRECIP"] = wrf_precip(ds)      # accumulated mm here; turned into a rate in load_day
    return out

def read_member(day, ens):
    d = ROOT / f"sim_{day}_surface" / ens / "wrf_out"
    out = {}
    for f in sorted(d.glob("wrfout_d01_*")):
        t = pd.to_datetime(f.name.replace("wrfout_d01_", ""), format="%Y-%m-%d_%H:%M:%S")
        with xr.open_dataset(f, decode_times=False) as ds:
            out[t] = wrf_fields(ds)
            if "lat" not in out:
                out["lat"] = ds["XLAT"].isel(Time=0).values
                out["lon"] = ds["XLONG"].isel(Time=0).values
    return out

def load_day(day):
    cf = CACHE / f"wrf_{day}.npz"
    if cf.exists():
        z = np.load(cf)
        if all(f"fc_{v}" in z.files for v in STORED):
            return dict(times=pd.to_datetime(z["times"]), lat=z["lat"], lon=z["lon"],
                        fc={v: z[f"fc_{v}"] for v in STORED})
        z.close()
        print(day, "cache has no data for every variable in VARS -> rebuilding")
    raw = {e: read_member(day, e) for e in ALL}
    times = sorted(k for k in raw[CTRL] if isinstance(k, pd.Timestamp))
    lat, lon = raw[CTRL]["lat"], raw[CTRL]["lon"]
    fc = {}
    for v in STORED:
        arr = np.full((len(ALL), len(times)) + lat.shape, np.nan, "float32")
        for i, e in enumerate(ALL):
            for j, t in enumerate(times):
                if t in raw[e]:
                    arr[i, j] = raw[e][t][v]
        fc[v] = arr
    if "PRECIP" in fc:      # accumulated mm -> mean rate (mm/h) per output interval
        hrs = ((pd.DatetimeIndex(times) - times[0]) / pd.Timedelta("1h")).values
        fc["PRECIP"] = precip_rate(fc["PRECIP"], hrs, axis=1)
    np.savez_compressed(cf, times=np.array(times, dtype="datetime64[ns]"), lat=lat, lon=lon,
                        **{f"fc_{v}": fc[v] for v in STORED})
    return dict(times=pd.DatetimeIndex(times), lat=lat, lon=lon, fc=fc)

D = {}
for day in DAYS:
    try:
        D[day] = load_day(day)
        fc, hrs = D[day]["fc"], ((D[day]["times"] - D[day]["times"][0]) / pd.Timedelta("1h")).values
        if "PRECIP_ACC" in VARS:
            fc["PRECIP_ACC"] = dry_cut(precip_window(fc["PRECIP"], hrs, 1, ACC_H), ACC_MIN)
        if "PRECIP" in VARS:
            fc["PRECIP"] = dry_cut(fc["PRECIP"])
        print(day, D[day]["fc"]["T2"].shape)
    except Exception as e:
        print("SKIP", day, "->", repr(e))
LAT, LON = next(iter(D.values()))["lat"], next(iter(D.values()))["lon"]

## 2. ERA5 truth, interpolated to the WRF grid
#All `datain_*/single_*.grib` files are concatenated so that every WRF valid time has a match (the WRF runs start the day before the folder date).

def open_era_var(path, short, bbox):
    ds = xr.open_dataset(path, engine="cfgrib",
                         backend_kwargs=dict(filter_by_keys={"shortName": short}, indexpath=""))
    da = ds[list(ds.data_vars)[0]]
    if "valid_time" in da.coords and da["valid_time"].ndim == 1:
        da = da.drop_vars("time", errors="ignore")
        da = da.swap_dims({da["valid_time"].dims[0]: "valid_time"}).rename(valid_time="time")
    elif "valid_time" in da.coords and da["valid_time"].ndim == 2:
        # accumulated fields (tp): forecast time x step -> one flat valid-time axis
        tdim, sdim = da["valid_time"].dims
        rest = [d for d in da.dims if d not in (tdim, sdim)]
        vt = da["valid_time"].transpose(tdim, sdim).values.reshape(-1)
        vals = da.transpose(tdim, sdim, *rest).values.reshape((-1,) + tuple(da.sizes[d] for d in rest))
        da = xr.DataArray(vals, dims=("time",) + tuple(rest), name=da.name,
                          coords={"time": vt, **{d: da[d].values for d in rest}})
        da = da.dropna("time", how="all")          # (time, step) combinations that are not in the file
    da = da.reset_coords(drop=True).sortby("latitude")
    if da.longitude.max() > 180 and bbox["lon0"] < 0:
        da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(latitude=slice(bbox["lat0"], bbox["lat1"]), longitude=slice(bbox["lon0"], bbox["lon1"]))

def build_era(days, lat2d, lon2d, pad=1.5):
    bbox = dict(lat0=lat2d.min()-pad, lat1=lat2d.max()+pad, lon0=lon2d.min()-pad, lon1=lon2d.max()+pad)
    parts = {k: [] for k in ["2t", "10u", "10v", "sp"] + (["tp"] if "PRECIP" in STORED else [])}
    for d in days:
        p = ROOT / f"datain_{d}" / f"single_{d}.grib"
        if not p.exists():
            continue
        for k in parts:
            parts[k].append(open_era_var(p, k, bbox))
    cat = {}
    for k, lst in parts.items():
        a = xr.concat(lst, dim="time").sortby("time")
        a = a.isel(time=~a.indexes["time"].duplicated())
        cat[k] = a.load()
    data = {"T2": cat["2t"] - 273.15,
            "WS10": np.hypot(cat["10u"], cat["10v"]),
            "PSFC": cat["sp"] / 100.0}
    if "tp" in cat:
        data["TP"] = cat["tp"] * 1000.0      # m -> mm, accumulated over the hour ending at each time
    return xr.Dataset(data)

def era_precip_rate(tp, times):
    """ERA5 hourly accumulations (mm) -> mean rate (mm/h) over each WRF output interval (t_prev, t]. First step = NaN."""
    t = pd.DatetimeIndex(times)
    cum = tp.sel(time=slice(t[0], t[-1])).cumsum("time", skipna=False).reindex(time=t)
    dt = xr.DataArray(np.r_[np.nan, np.diff(t.values) / np.timedelta64(1, "h")], dims="time", coords={"time": t})
    return cum.diff("time", label="upper").reindex(time=t) / dt

def era_on_wrf(era, times, lat2d, lon2d):
    lon = lon2d if float(era.longitude.min()) < 0 else lon2d % 360
    e = era.drop_vars("TP", errors="ignore").reindex(time=times)
    if "PRECIP" in STORED:
        e["PRECIP"] = era_precip_rate(era["TP"], times)
    e = e.interp(latitude=xr.DataArray(lat2d, dims=("y", "x")),
                 longitude=xr.DataArray(lon, dims=("y", "x")), method="linear")
    return {v: e[v].values.astype("float32") for v in STORED}

ERA = build_era(DAYS, LAT, LON)
if "TP" in ERA:
    print("ERA5 tp [mm per hour]: mean %.3f, max %.1f  (hourly accumulations: max should be ~10-50, not hundreds)"
          % (float(ERA["TP"].mean()), float(ERA["TP"].max())))
for day in D:
    D[day]["obs"] = era_on_wrf(ERA, D[day]["times"], D[day]["lat"], D[day]["lon"])
    D[day]["lead"] = ((D[day]["times"] - D[day]["times"][0]) / pd.Timedelta("1h")).values
    ob = D[day]["obs"]
    if "PRECIP_ACC" in VARS:
        ob["PRECIP_ACC"] = dry_cut(precip_window(ob["PRECIP"], D[day]["lead"], 0, ACC_H), ACC_MIN)
    if "PRECIP" in VARS:
        ob["PRECIP"] = dry_cut(ob["PRECIP"])
    miss = int(np.isnan(ob["T2"][:, 0, 0]).sum())
    print(day, "valid times without ERA5 match:", miss)

## 3. Metrics

def crps_fair(ens, y):
    """Fair CRPS (Ferro 2014) for an ensemble ens (N,...) against y (...)."""
    n = ens.shape[0]
    a = np.abs(ens - y).mean(0)
    b = np.zeros_like(a)
    for i in range(n):
        for j in range(i + 1, n):
            b += np.abs(ens[i] - ens[j])
    return a - b / (n * (n - 1))

LEAD_BINS = [(0, 24), (24, 48), (48, 1e9)]
LEAD_LAB  = ["<24 h", "24–48 h", ">48 h"]
def lead_bin(h):
    for k, (a, b) in enumerate(LEAD_BINS):
        if a <= h < b: return k

# event thresholds from the ERA5 distribution
THR = {v: max(float(np.nanpercentile(np.concatenate([D[d]["obs"][v][:, ::STRIDE, ::STRIDE].ravel() for d in D]), PCTL)),
              VARS[v].get("thr_min", -np.inf))          # thr_min: floor for zero-inflated variables (precipitation)
       for v in VARS}
print("event thresholds (p%d):" % PCTL, {k: round(float(x), 2) for k, x in THR.items()})

RNG_RANK = np.random.default_rng(42)     # random rank among tied values (dry points) in the rank histogram
rows = []
rank_cnt = {(v, k): np.zeros(N + 1) for v in VARS for k in range(len(LEAD_BINS))}
rel_n    = {v: np.zeros(N + 1) for v in VARS}
rel_o    = {v: np.zeros(N + 1) for v in VARS}
shape2d  = LAT.shape
MAP = {v: {k: np.zeros(shape2d) for k in ["cnt", "bias_c", "bias_m", "se_c", "se_m", "var"]} for v in VARS}

for day, d in D.items():
    for j, h in enumerate(d["lead"]):
        if h < SPINUP_H:
            continue
        for v in VARS:
            y = d["obs"][v][j]
            if np.all(np.isnan(y)):
                continue
            ens  = d["fc"][v][1:, j]
            ctrl = d["fc"][v][0, j]
            ok   = np.isfinite(y) & np.isfinite(ctrl) & np.all(np.isfinite(ens), axis=0)
            if ok.sum() == 0:
                continue
            mean = ens.mean(0)
            var  = ens.var(0, ddof=1)
            e_c, e_m = ctrl - y, mean - y
            crps = crps_fair(ens, y)
            # event (Brier)
            o  = (y > THR[v]).astype(float)
            k  = (ens > THR[v]).sum(0)
            p  = k / N
            pc = (ctrl > THR[v]).astype(float)
            m  = lambda a: float(np.mean(a[ok]))
            rows.append(dict(day=day, lead=h, var=v,
                             bias_c=m(e_c), bias_m=m(e_m),
                             mse_c=m(e_c**2), mse_m=m(e_m**2), mae_c=m(np.abs(e_c)),
                             var_ens=m(var), crps=m(crps),
                             bs_ens=m((p - o)**2), bs_ctrl=m((pc - o)**2), o_rate=m(o)))
            # rank histogram (subsampled)
            sl = (slice(None, None, STRIDE), slice(None, None, STRIDE))
            okk = ok[sl]
            es, ys = ens[(slice(None),) + sl], y[sl]
            r = ((es < ys).sum(0) + np.floor(RNG_RANK.random(ys.shape) * ((es == ys).sum(0) + 1)).astype(int))[okk]
            rank_cnt[(v, lead_bin(h))] += np.bincount(r, minlength=N + 1)
            # reliability
            kk = k[sl][okk]; oo = o[sl][okk]
            rel_n[v] += np.bincount(kk, minlength=N + 1)
            rel_o[v] += np.bincount(kk, weights=oo, minlength=N + 1)
            # maps
            M = MAP[v]
            M["cnt"] += ok
            M["bias_c"] += np.where(ok, e_c, 0); M["bias_m"] += np.where(ok, e_m, 0)
            M["se_c"] += np.where(ok, e_c**2, 0); M["se_m"] += np.where(ok, e_m**2, 0)
            M["var"] += np.where(ok, var, 0)

R = pd.DataFrame(rows)
print(R.shape, "rows;", R["day"].nunique(), "days")
R.head()

def summarize(g):
    s = pd.Series(dtype=float)
    s["n"]          = len(g)
    s["bias_ctrl"]  = g.bias_c.mean()
    s["bias_mean"]  = g.bias_m.mean()
    s["rmse_ctrl"]  = np.sqrt(g.mse_c.mean())
    s["rmse_mean"]  = np.sqrt(g.mse_m.mean())
    s["mae_ctrl"]   = g.mae_c.mean()
    s["spread"]     = np.sqrt(g.var_ens.mean())
    s["crps_ens"]   = g.crps.mean()
    s["SSR"]        = np.sqrt((N + 1) / N) * s["spread"] / s["rmse_mean"]      # ideal = 1
    s["RMSE_gain_%"] = 100 * (1 - s["rmse_mean"] / s["rmse_ctrl"])
    s["CRPSS_vs_ctrl"] = 1 - s["crps_ens"] / s["mae_ctrl"]                      # >0: ensemble beats control
    ob = g.o_rate.mean()
    s["BSS_ens"]  = 1 - g.bs_ens.mean()  / (ob * (1 - ob))
    s["BSS_ctrl"] = 1 - g.bs_ctrl.mean() / (ob * (1 - ob))
    return s

SUMMARY = R.groupby("var").apply(summarize).loc[list(VARS)]
SUMMARY.to_csv(OUT / "summary_by_variable.csv")
LEADTAB = R.groupby(["var", "lead"]).apply(summarize)
LEADTAB.to_csv(OUT / "summary_by_lead.csv")
DAYTAB = R.groupby(["var", "day"]).apply(summarize)
DAYTAB.to_csv(OUT / "summary_by_day.csv")
SUMMARY.round(3)

### How to read the headline table
#| Column | Meaning | Good |
#|---|---|---|
#| `RMSE_gain_%` | ensemble-mean RMSE vs control RMSE | > 0 |
#| `CRPSS_vs_ctrl` | fair CRPS of the ensemble vs MAE of the control (its CRPS) | > 0 |
#| `SSR` | spread-skill ratio (finite-size corrected) | ≈ 1 (< 1 under-dispersive, > 1 over-dispersive) |
#| `BSS_ens` | Brier skill score for the p90 event vs climatology | > 0, and > `BSS_ctrl` |

# Bootstrap confidence intervals over simulation days
rng = np.random.default_rng(0)
daily = R.groupby(["var", "day"]).agg(crps=("crps", "mean"), mae=("mae_c", "mean"),
                                      mse_c=("mse_c", "mean"), mse_m=("mse_m", "mean")).reset_index()
ci = []
for v in VARS:
    g = daily[daily["var"] == v].reset_index(drop=True)
    nd = len(g)
    crpss, gain = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, nd, nd)
        s = g.iloc[idx]
        crpss.append(1 - s.crps.mean() / s.mae.mean())
        gain.append(100 * (1 - np.sqrt(s.mse_m.mean() / s.mse_c.mean())))
    ci.append(dict(var=v, n_days=nd,
                   CRPSS_mean=np.mean(crpss), CRPSS_lo=np.percentile(crpss, 2.5), CRPSS_hi=np.percentile(crpss, 97.5),
                   RMSEgain_mean=np.mean(gain), RMSEgain_lo=np.percentile(gain, 2.5), RMSEgain_hi=np.percentile(gain, 97.5)))
CI = pd.DataFrame(ci).set_index("var")
CI.to_csv(OUT / "bootstrap_ci.csv")
CI.round(3)

## 4. Plots

# Publication style (applies to all figures below)
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 110, "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
})
def save_fig(fig, name):
    """Save vector PDF (for the journal) + high-res PNG."""
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png")

# Helpers for the automatic written analysis that follows each figure
from IPython.display import Markdown, display
NL = chr(10)
def show(lines):
    display(Markdown(NL.join(lines)))

def disp_verdict(ssr):
    if ssr < 0.85: return "**under-dispersive** (spread too small for the error: over-confident)"
    if ssr > 1.15: return "**over-dispersive** (spread larger than the error warrants)"
    return "**close to calibrated**"

# Lead-time curves: error, spread, CRPS
fig, axes = plt.subplots(len(VARS), 3, figsize=(15, 3.6 * len(VARS)), squeeze=False)
for i, v in enumerate(VARS):
    t = LEADTAB.loc[v]
    ax = axes[i, 0]
    ax.plot(t.index, t.rmse_ctrl, "k-o", ms=3, label="ens0 (ERA5)")
    ax.plot(t.index, t.rmse_mean, "r-o", ms=3, label="ens mean (EraGAN)")
    ax.plot(t.index, t.spread, "b--o", ms=3, label="ens spread")
    ax.set_title(f"{VARS[v]['label']} – RMSE / spread"); ax.set_ylabel(VARS[v]["unit"]); ax.legend(fontsize=8)
    ax = axes[i, 1]
    ax.plot(t.index, t.mae_ctrl, "k-o", ms=3, label="ens0 MAE (=CRPS)")
    ax.plot(t.index, t.crps_ens, "r-o", ms=3, label="ensemble CRPS")
    ax.set_title("CRPS"); ax.legend(fontsize=8)
    ax = axes[i, 2]
    ax.plot(t.index, t.SSR, "g-o", ms=3); ax.axhline(1, color="gray", ls="--")
    ax.set_title("Spread-skill ratio (ideal = 1)")
    for a in axes[i]: a.set_xlabel("lead time (h)"); a.grid(alpha=.3)
plt.tight_layout(); save_fig(plt.gcf(), "lead_time_scores"); plt.show()

L = ["### Analysis: lead-time scores", ""]
for v in VARS:
    t = LEADTAB.loc[v]; u = VARS[v]["unit"]
    h0, h1 = t.index[0], t.index[-1]
    g0, g1 = t["RMSE_gain_%"].iloc[0], t["RMSE_gain_%"].iloc[-1]
    s0, s1 = t.spread.iloc[0], t.spread.iloc[-1]
    e0, e1 = t.rmse_mean.iloc[0], t.rmse_mean.iloc[-1]
    frac = (t.CRPSS_vs_ctrl > 0).mean()
    L.append(f"- **{VARS[v]['label']}**: the ensemble-mean RMSE differs from `ens0` by {g0:+.1f}% at +{h0:.0f} h and {g1:+.1f}% at +{h1:.0f} h (positive = ensemble better). The fair CRPSS is positive at {frac*100:.0f}% of lead times (mean {t.CRPSS_vs_ctrl.mean():+.3f}).")
    if s0 > 0 and e0 > 0:
        gs, ge = s1 / s0, e1 / e0
        if gs < 0.7 * ge: trend = "spread grows more slowly than the error, so under-dispersion worsens with lead time"
        elif gs > 1.3 * ge: trend = "spread grows faster than the error, so over-dispersion increases with lead time"
        else: trend = "spread and error grow at a similar rate"
        L.append(f"  - Spread goes from {s0:.2f} to {s1:.2f} {u} (x{gs:.1f}) while the ensemble-mean error goes from {e0:.2f} to {e1:.2f} {u} (x{ge:.1f}): {trend}. Mean SSR = {t.SSR.mean():.2f}, i.e. {disp_verdict(t.SSR.mean())}.")
    else:
        L.append(f"  - Spread at the first lead is ~0 (members start almost identical); mean SSR = {t.SSR.mean():.2f}, i.e. {disp_verdict(t.SSR.mean())}.")
    if t.crps_ens.iloc[-1] > t.mae_ctrl.iloc[-1]:
        L.append("  - At the longest lead the ensemble CRPS is worse than the control MAE: the benefit of the ensemble is lost late in the forecast.")
show(L)

# Rank histograms (flat = reliable; U-shape = under-dispersive; dome = over-dispersive)
fig, axes = plt.subplots(len(VARS), len(LEAD_BINS), figsize=(4.2 * len(LEAD_BINS), 3 * len(VARS)), squeeze=False)
for i, v in enumerate(VARS):
    for k in range(len(LEAD_BINS)):
        c = rank_cnt[(v, k)]
        f = c / max(c.sum(), 1)
        axes[i, k].bar(range(N + 1), f, color="steelblue")
        axes[i, k].axhline(1 / (N + 1), color="r", ls="--")
        axes[i, k].set_title(f"{v}  {LEAD_LAB[k]}"); axes[i, k].set_xlabel("rank of ERA5 among members")
plt.tight_layout(); save_fig(plt.gcf(), "rank_histograms"); plt.show()

L = ["### Analysis: rank histograms", "", "Rank = number of members below ERA5. Flat = reliable, U = under-dispersive, dome = over-dispersive, left-heavy = members too high, right-heavy = members too low.", ""]
for v in VARS:
    for k in range(len(LEAD_BINS)):
        c = rank_cnt[(v, k)]
        if c.sum() == 0: continue
        f = c / c.sum()
        ratio = (f[0] + f[-1]) / (2 / (N + 1))
        skew = f[N // 2 + 1:].sum() - f[:N // 2].sum()
        shape = "U-shaped (under-dispersive)" if ratio > 1.4 else ("dome-shaped (over-dispersive)" if ratio < 0.7 else "approximately flat")
        if abs(skew) > 0.08:
            bias = "members systematically too low (ERA5 above most members)" if skew > 0 else "members systematically too high (ERA5 below most members)"
        else:
            bias = "no marked asymmetry"
        L.append(f"- **{v}, {LEAD_LAB[k]}**: {shape}; the two extreme ranks hold {100*(f[0]+f[-1]):.1f}% of cases ({ratio:.1f}x the {200/(N+1):.1f}% expected for a reliable ensemble); {bias} (asymmetry {skew:+.2f}).")
show(L)

# Reliability diagrams for the p90 exceedance event
fig, axes = plt.subplots(1, len(VARS), figsize=(5 * len(VARS), 4.5), squeeze=False)
for i, v in enumerate(VARS):
    ax = axes[0, i]
    p = np.arange(N + 1) / N
    with np.errstate(invalid="ignore", divide="ignore"):
        freq = rel_o[v] / rel_n[v]
    ax.plot([0, 1], [0, 1], "k--"); ax.plot(p, freq, "r-o")
    ax.set_title(f"{v} > p{PCTL} ({THR[v]:.1f} {VARS[v]['unit']})")
    ax.set_xlabel("forecast probability"); ax.set_ylabel("observed frequency"); ax.grid(alpha=.3)
    ins = ax.inset_axes([0.15, 0.62, 0.3, 0.25]); ins.bar(p, rel_n[v] / rel_n[v].sum(), width=0.07); ins.set_yscale("log")
    ins.tick_params(labelsize=6)
plt.tight_layout(); save_fig(plt.gcf(), "reliability"); plt.show()

L = ["### Analysis: reliability (event = value above ERA5 p%d)" % PCTL, ""]
for v in VARS:
    n = rel_n[v]; o = rel_o[v]; p = np.arange(N + 1) / N
    if n.sum() == 0: continue
    freq = np.divide(o, n, out=np.full_like(o, np.nan), where=n > 0)
    ok = n >= 30
    slope = np.polyfit(p[ok], freq[ok], 1, w=np.sqrt(n[ok]))[0] if ok.sum() >= 3 else np.nan
    pm, of = (n * p).sum() / n.sum(), o.sum() / n.sum()
    sharp = (n[0] + n[-1]) / n.sum()
    if np.isnan(slope): rl = "too few populated probability bins to judge"
    elif slope < 0.8: rl = f"slope {slope:.2f} < 1: **over-confident** (high probabilities verify less often than forecast)"
    elif slope > 1.2: rl = f"slope {slope:.2f} > 1: **under-confident**"
    else: rl = f"slope {slope:.2f}: **reasonably reliable**"
    if pm > 1.15 * of: fb = f"the event is over-forecast (mean probability {pm:.3f} vs observed frequency {of:.3f})"
    elif pm < 0.85 * of: fb = f"the event is under-forecast (mean probability {pm:.3f} vs observed frequency {of:.3f})"
    else: fb = f"event frequency is well captured (forecast {pm:.3f} vs observed {of:.3f})"
    sm = SUMMARY.loc[v]
    better = "the ensemble beats the control" if sm.BSS_ens > sm.BSS_ctrl else "the control is better than the ensemble"
    L.append(f"- **{v}**: {rl}; {fb}. {100*sharp:.0f}% of forecasts are at probability 0 or 1 (sharpness). BSS = {sm.BSS_ens:+.2f} (ensemble) vs {sm.BSS_ctrl:+.2f} (ens0): {better} for extremes.")
show(L)

# Publication-quality spatial maps (cartopy if installed, plain axes otherwise)
try:
    import cartopy.crs as ccrs
    from cartopy.io import shapereader
    from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print("cartopy not found -> plain lon/lat axes, shapefile not drawn (pip install cartopy)")

PROJ = ccrs.PlateCarree() if HAS_CARTOPY else None
EXTENT = [float(LON.min()), float(LON.max()), float(LAT.min()), float(LAT.max())]

def _lines(g):
    t = g.geom_type
    if t == "Polygon":
        yield np.asarray(g.exterior.coords)[:, :2]
        for r in g.interiors:
            yield np.asarray(r.coords)[:, :2]
    elif t in ("LineString", "LinearRing"):
        yield np.asarray(g.coords)[:, :2]
    elif hasattr(g, "geoms"):
        for sub in g.geoms:
            yield from _lines(sub)

SHP_LINES = []   # only the parts of your shapefile that touch the WRF domain
if HAS_CARTOPY and SHP.exists():
    pad = 1.0
    for g in shapereader.Reader(str(SHP)).geometries():
        bx = g.bounds
        if bx[2] >= EXTENT[0] - pad and bx[0] <= EXTENT[1] + pad and bx[3] >= EXTENT[2] - pad and bx[1] <= EXTENT[3] + pad:
            SHP_LINES += list(_lines(g))
    print(len(SHP_LINES), "boundary segments loaded from", SHP.name)
elif HAS_CARTOPY:
    print("Shapefile not found:", SHP)

def map_panel(fig, ax, f, cmap, vmin, vmax, tag, title, mean_txt=None, show_left=True, show_bottom=True):
    kw = dict(transform=PROJ) if HAS_CARTOPY else {}
    im = ax.pcolormesh(LON, LAT, f, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True, **kw)
    if HAS_CARTOPY:
        ax.set_extent(EXTENT, crs=PROJ)
        for xy in SHP_LINES:
            ax.plot(xy[:, 0], xy[:, 1], transform=PROJ, color="k", lw=0.7, zorder=5)
        ax.set_extent(EXTENT, crs=PROJ)
        gl = ax.gridlines(draw_labels=True, lw=0.3, color="0.4", alpha=0.5, ls=":")
        gl.top_labels = gl.right_labels = False
        gl.left_labels, gl.bottom_labels = show_left, show_bottom
        gl.xlabel_style = gl.ylabel_style = {"size": 7}
        gl.xformatter, gl.yformatter = LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    else:
        ax.set_xlim(EXTENT[:2]); ax.set_ylim(EXTENT[2:]); ax.set_aspect("equal")
        ax.spines[["top", "right"]].set_visible(True)
        if not show_left: ax.set_yticklabels([])
        if not show_bottom: ax.set_xticklabels([])
    ax.set_title(title, loc="left", pad=3)
    ax.text(0.02, 0.97, tag, transform=ax.transAxes, va="top", ha="left", fontsize=9, fontweight="bold",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    if mean_txt:
        ax.text(0.98, 0.03, mean_txt, transform=ax.transAxes, va="bottom", ha="right", fontsize=6.5,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    return im

for v in VARS:
    M = MAP[v]; c = np.maximum(M["cnt"], 1); u = VARS[v]["unit"]
    b_c, b_m = M["bias_c"] / c, M["bias_m"] / c
    r_c, r_m = np.sqrt(M["se_c"] / c), np.sqrt(M["se_m"] / c)
    spr = np.sqrt(M["var"] / c)
    dr  = r_c - r_m                                   # >0 : ensemble mean closer to ERA5 than ens0
    bl  = np.nanpercentile(np.abs(np.r_[b_c.ravel(), b_m.ravel()]), 98)
    rh  = np.nanpercentile(np.r_[r_c.ravel(), r_m.ravel()], 98)
    sh  = np.nanpercentile(spr, 98)
    dl  = np.nanpercentile(np.abs(dr), 98)

    kw = dict(subplot_kw=dict(projection=PROJ)) if HAS_CARTOPY else {}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4), constrained_layout=True, **kw)
    ims = [
        map_panel(fig, axes[0, 0], b_c, "RdBu_r", -bl, bl, "(a)", "Bias, ens0 (ERA5)",           f"mean {np.nanmean(b_c):+.2f}", True, False),
        map_panel(fig, axes[0, 1], b_m, "RdBu_r", -bl, bl, "(b)", "Bias, ensemble mean (EraGAN)", f"mean {np.nanmean(b_m):+.2f}", False, False),
        map_panel(fig, axes[0, 2], spr, "YlGnBu", 0, sh, "(c)", "Ensemble spread",               f"mean {np.nanmean(spr):.2f}", False, False),
        map_panel(fig, axes[1, 0], r_c, "magma_r", 0, rh, "(d)", "RMSE, ens0 (ERA5)",             f"mean {np.nanmean(r_c):.2f}", True, True),
        map_panel(fig, axes[1, 1], r_m, "magma_r", 0, rh, "(e)", "RMSE, ensemble mean (EraGAN)",  f"mean {np.nanmean(r_m):.2f}", False, True),
        map_panel(fig, axes[1, 2], dr,  "PuOr_r",  -dl, dl, "(f)", "RMSE(ens0) $-$ RMSE(ens mean)", f"mean {np.nanmean(dr):+.2f}", False, True),
    ]
    # colorbars: bias pair shared, RMSE pair shared, spread & difference own
    for im, ax_set, lab in [(ims[0], [axes[0, 0], axes[0, 1]], f"Bias ({u})"),
                            (ims[2], [axes[0, 2]],             f"Spread ({u})"),
                            (ims[3], [axes[1, 0], axes[1, 1]], f"RMSE ({u})"),
                            (ims[5], [axes[1, 2]],             rf"$\Delta$RMSE ({u})")]:
        cb = fig.colorbar(im, ax=ax_set, orientation="horizontal", shrink=0.9 if len(ax_set) > 1 else 0.85,
                          pad=0.03, aspect=35 if len(ax_set) > 1 else 18)
        cb.set_label(lab); cb.ax.tick_params(width=0.5, length=2.5); cb.outline.set_linewidth(0.5)
    fig.suptitle(f"{VARS[v]['label']} verification against ERA5 ({len(D)} simulations)", fontsize=9.5, fontweight="bold")
    save_fig(fig, f"maps_{v}"); plt.show()

L = ["### Analysis: spatial maps", ""]
for v in VARS:
    M = MAP[v]; ok = M["cnt"] > 0; c = np.maximum(M["cnt"], 1); u = VARS[v]["unit"]
    b_c, b_m = (M["bias_c"] / c)[ok], (M["bias_m"] / c)[ok]
    r_c, r_m = np.sqrt(M["se_c"] / c)[ok], np.sqrt(M["se_m"] / c)[ok]
    spr = np.sqrt(M["var"] / c)[ok]
    better = np.mean(r_m < r_c) * 100
    cc = np.corrcoef(spr, r_m)[0, 1] if spr.std() > 0 and r_m.std() > 0 else np.nan
    la, lo = LAT[ok], LON[ok]; i = np.argmax(r_m)
    sp = "the spread is spatially informative: it is large where the error is large" if cc > 0.5 else ("the spread is only weakly related to where the errors are" if cc > 0.2 else "the spread carries almost no spatial information about the error")
    L.append(f"- **{VARS[v]['label']}**: domain-mean bias {b_c.mean():+.2f} {u} for `ens0` vs {b_m.mean():+.2f} {u} for the ensemble mean (mean absolute grid-point bias {np.abs(b_c).mean():.2f} vs {np.abs(b_m).mean():.2f}). Mean RMSE {r_c.mean():.2f} (`ens0`) vs {r_m.mean():.2f} (ensemble mean) {u}; the ensemble mean has the lower RMSE at {better:.0f}% of grid points. Largest ensemble-mean RMSE ({r_m[i]:.2f} {u}) is near {la[i]:.2f}N, {lo[i]:.2f}E. Spatial correlation spread vs error = {cc:.2f}: {sp}.")
L.append("")
L.append("Panel (f) is positive (orange) where the EraGAN ensemble mean is closer to ERA5 than the control; a mostly negative panel means the ERA5-driven run is better there.")
show(L)

# Day-by-day scores: is the benefit consistent or driven by a few days?
fig, axes = plt.subplots(1, len(VARS), figsize=(5.5 * len(VARS), 4), squeeze=False)
for i, v in enumerate(VARS):
    t = DAYTAB.loc[v]
    x = np.arange(len(t))
    axes[0, i].bar(x - .2, t.rmse_ctrl, .4, color="k", label="ens0 RMSE")
    axes[0, i].bar(x + .2, t.rmse_mean, .4, color="r", label="ens-mean RMSE")
    axes[0, i].plot(x, t.spread, "b-o", label="spread")
    axes[0, i].set_xticks(x); axes[0, i].set_xticklabels([s[5:] for s in t.index], rotation=70, fontsize=7)
    axes[0, i].set_title(v); axes[0, i].legend(fontsize=8)
plt.tight_layout(); save_fig(plt.gcf(), "per_day"); plt.show()

L = ["### Analysis: day-by-day consistency and significance", ""]
for v in VARS:
    t = DAYTAB.loc[v]; nd = len(t)
    bd = int((t.rmse_mean < t.rmse_ctrl).sum())
    best, worst = t["RMSE_gain_%"].idxmax(), t["RMSE_gain_%"].idxmin()
    r = CI.loc[v]
    if r.CRPSS_lo > 0: sig = "**significantly positive**"
    elif r.CRPSS_hi < 0: sig = "**significantly negative**"
    else: sig = "**not distinguishable from zero**"
    note = f" (only {nd} days, treat the interval as indicative)" if nd < 6 else ""
    L.append(f"- **{v}**: the ensemble mean beats `ens0` (RMSE) on {bd}/{nd} days. Best day {best} ({t.loc[best, 'RMSE_gain_%']:+.1f}%), worst day {worst} ({t.loc[worst, 'RMSE_gain_%']:+.1f}%). Bootstrap CRPSS = {r.CRPSS_mean:+.3f} [{r.CRPSS_lo:+.3f}, {r.CRPSS_hi:+.3f}]: {sig}{note}.")
show(L)

# Distribution check: do EraGAN-driven members reproduce the ERA5 distribution at the surface?
fig, axes = plt.subplots(1, len(VARS), figsize=(5 * len(VARS), 3.8), squeeze=False)
for i, v in enumerate(VARS):
    ax = axes[0, i]
    sl = (slice(None), slice(None), slice(None, None, STRIDE), slice(None, None, STRIDE))
    obs = np.concatenate([D[d]["obs"][v][:, ::STRIDE, ::STRIDE].ravel() for d in D]); obs = obs[np.isfinite(obs)]
    lo, hi = np.percentile(obs, [0.0, 99.9] if v.startswith("PRECIP") else [0.5, 99.5])
    if hi <= lo: hi = lo + 1.0
    bins = np.linspace(lo, hi, 60)
    for m in range(1, N + 1):
        x = np.concatenate([D[d]["fc"][v][m, :, ::STRIDE, ::STRIDE].ravel() for d in D]); x = x[np.isfinite(x)]
        ax.hist(x, bins, density=True, histtype="step", color="tab:red", alpha=.35)
    x0 = np.concatenate([D[d]["fc"][v][0, :, ::STRIDE, ::STRIDE].ravel() for d in D]); x0 = x0[np.isfinite(x0)]
    ax.hist(x0, bins, density=True, histtype="step", color="k", lw=1.5, label="ens0")
    ax.hist(obs, bins, density=True, histtype="step", color="tab:blue", lw=2, label="ERA5")
    ax.plot([], [], color="tab:red", label="ens1–10"); ax.set_title(v); ax.legend(fontsize=8)
    if v.startswith("PRECIP"): ax.set_yscale("log")
plt.tight_layout(); save_fig(plt.gcf(), "distributions"); plt.show()

from scipy.stats import ks_2samp
rs = np.random.default_rng(1)
def pool(get, m=None, n=20000):
    x = np.concatenate([get(d) for d in D.values()]); x = x[np.isfinite(x)]
    return rs.choice(x, min(n, x.size), replace=False)
L = ["### Analysis: distributions", ""]
for v in VARS:
    u = VARS[v]["unit"]
    ob = pool(lambda d: d["obs"][v][:, ::STRIDE, ::STRIDE].ravel())
    c0 = pool(lambda d: d["fc"][v][0, :, ::STRIDE, ::STRIDE].ravel())
    en = pool(lambda d: d["fc"][v][1:, :, ::STRIDE, ::STRIDE].ravel())
    k0, ke = ks_2samp(c0, ob).statistic, ks_2samp(en, ob).statistic
    sr = en.std() / ob.std()
    if sr < 0.9: vv = "the EraGAN-driven members **underestimate variability** (smoothed fields)"
    elif sr > 1.1: vv = "the EraGAN-driven members **exaggerate variability**"
    else: vv = "variability is well reproduced"
    cmp_ = "as well as" if abs(ke - k0) < 0.01 else ("better than" if ke < k0 else "worse than")
    L.append(f"- **{v}**: ERA5 mean/std {ob.mean():.2f}/{ob.std():.2f} {u}; `ens0` {c0.mean():.2f}/{c0.std():.2f}; EraGAN members {en.mean():.2f}/{en.std():.2f} (std ratio {sr:.2f}): {vv}. 5th-95th percentiles: ERA5 [{np.percentile(ob,5):.1f}, {np.percentile(ob,95):.1f}], members [{np.percentile(en,5):.1f}, {np.percentile(en,95):.1f}]. KS distance to ERA5 = {ke:.3f} (members) vs {k0:.3f} (`ens0`): the members reproduce the ERA5 distribution {cmp_} the control.")
show(L)

# Member-vs-member: is any EraGAN member an outlier? (RMSE of each member vs ERA5, averaged over everything)
mem_rmse = {v: [] for v in VARS}
for v in VARS:
    for m in range(len(ALL)):
        se, n = 0.0, 0
        for d in D.values():
            e = d["fc"][v][m] - d["obs"][v]
            e = e[np.isfinite(e)]; se += (e**2).sum(); n += e.size
        mem_rmse[v].append(np.sqrt(se / max(n, 1)))
MR = pd.DataFrame(mem_rmse, index=ALL).round(3)
MR.to_csv(OUT / "rmse_per_member.csv")
MR.T

L = ["### Analysis: member-by-member RMSE", ""]
for v in VARS:
    r = MR[v]; mem = r.drop(CTRL)
    med = mem.median(); mad = (mem - med).abs().median()
    bad = [k for k, x in mem.items() if x > 1.15 * med or (mad > 0 and x > med + 3 * 1.4826 * mad)]
    rk = int((r < r[CTRL]).sum()) + 1
    msg = ("outlier member(s): " + ", ".join(bad) + " (check these EraGAN samples)") if bad else "no outlier member"
    L.append(f"- **{v}**: members range {mem.min():.3f} ({mem.idxmin()}) to {mem.max():.3f} ({mem.idxmax()}) with median {med:.3f}, a {100*(mem.max()/mem.min()-1):.0f}% spread between best and worst; {msg}. `ens0` RMSE = {r[CTRL]:.3f} (rank {rk} of {len(r)}; expected to be favourable because it is driven by the verifying data).")
show(L)

## 5. Overall assessment (auto-generated)

L = ["### Overall assessment", ""]
for v in VARS:
    sm, r = SUMMARY.loc[v], CI.loc[v]
    if r.CRPSS_lo > 0: sk = f"the EraGAN ensemble **adds significant probabilistic skill** over the single ERA5-driven run (CRPSS {r.CRPSS_mean:+.3f}, 95% CI [{r.CRPSS_lo:+.3f}, {r.CRPSS_hi:+.3f}])"
    elif r.CRPSS_hi < 0: sk = f"the ERA5-driven control is **significantly better** than the EraGAN ensemble (CRPSS {r.CRPSS_mean:+.3f}, CI [{r.CRPSS_lo:+.3f}, {r.CRPSS_hi:+.3f}])"
    else: sk = f"no significant CRPS difference from the control (CRPSS {r.CRPSS_mean:+.3f}, CI [{r.CRPSS_lo:+.3f}, {r.CRPSS_hi:+.3f}])"
    if sm.SSR < 0.85: adv = "increase the EraGAN sampling diversity or the number of members"
    elif sm.SSR > 1.15: adv = "reduce the EraGAN perturbation amplitude"
    else: adv = "keep the current spread"
    L.append(f"- **{VARS[v]['label']}**: {sk}. Ensemble-mean RMSE is {sm['RMSE_gain_%']:+.1f}% vs `ens0`. SSR = {sm.SSR:.2f} ({disp_verdict(sm.SSR)}); suggestion: {adv}. Extreme-event BSS: {sm.BSS_ens:+.2f} vs {sm.BSS_ctrl:+.2f} for `ens0`.")
L.append("")
L.append("*These statements are generated automatically from the numbers above. Verification is against ERA5, which also drives `ens0`, so the control is favoured: a positive result is robust, a negative one should be re-checked against station observations.*")
show(L)
