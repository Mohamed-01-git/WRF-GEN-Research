#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WRF-GEN : visualisation of the WRF outputs (Docker version, no scoring, no Colab / IPython).

Setup   : ens0 = WRF driven by ERA5 (control), ens1..ens10 = WRF driven by the TabGAN members.
Layout  : /app                       root of the Docker image
          /app/python_scripts        this script
          /app/datasets/sim_YYYY_MM_DD_both/ens<i>/wrf_out/wrfout_d01_*      WRF outputs
          /app/datasets/datain_YYYY_MM_DD/single_YYYY_MM_DD.grib            ERA5 (optional, for comparison)
          /app/datasets/shapefile/maroc-world.shp                           Morocco boundary (optional)
Output  : /app/outputs/visualisation/<day>/*.png   (+ a per-day cache of the WRF fields, reused on the next run)

Run     : python /app/python_scripts/visualise_wrfgen.py        (edit CONFIG below, nothing to pass on the command line)

Figures per simulation day
  domain       evaluation domain / land mask                         (once)
  maps         ERA5 | ens0 | ens mean | spread | ens mean-ens0 | ens mean-ERA5, one figure per variable and lead time
  member_diff  every member minus ens0 (one panel per member), per variable and lead time
  timeseries   land-mean time series: all members, ens0, ensemble mean, ERA5
  points       plumes at chosen cities (POINTS)
  spread       ensemble spread and member-to-ens0 distance versus lead time (land mean)
  hist         distributions of the members vs ens0 vs ERA5
"""
import os
import time
import types
import calendar
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # headless (Docker)
import matplotlib.pyplot as plt
import matplotlib as mpl
import warnings
warnings.filterwarnings("ignore")

# =====================================================================================================
#  CONFIG : edit here
# =====================================================================================================
CONFIG = dict(
    # ---- paths (Docker image) ----
    ROOT="/app",
    DATASETS="/app/datasets",                  # sim_*_both/ and datain_*/ live here
    OUT="/app/outputs/visualisation",          # figures + cache are written here
    SHAPEFILE=None,                            # None = search <DATASETS>/shapefile/maroc-world.shp, <ROOT>/shapefile/...
    # ---- what to draw ----
    DAYS=None,                                 # None = every sim_*_both folder, or a list like ["2026_01_17", "2026_01_18"]
    MAX_DAYS=None,                             # e.g. 2 to test on the first 2 days
    VARS=["T2", "U10", "V10", "WS10"],         # any of: T2 U10 V10 WS10 D2M PSFC RAIN
    LEADS_H=[0, 24, 48],                       # lead times (hours since the first wrfout) for the maps
    POINTS={"Rabat": (34.02, -6.84), "Casablanca": (33.57, -7.59),
            "Marrakech": (31.63, -8.01), "Agadir": (30.42, -9.60)},     # name: (lat, lon) for the plume plots
    FIGURES=dict(domain=True, maps=True, member_diff=True, timeseries=True, points=True, spread=True, hist=True),
    # ---- experiment ----
    CTRL="ens0",
    N_MEMBERS=10,                              # ens1 .. ens<N_MEMBERS>
    USE_ERA5=True,                             # also draw ERA5 (needs datain_*/single_*.grib, cfgrib and eccodes)
    LAND_ONLY=True,                            # mask everything outside Morocco (needs the shapefile)
    MASK_NAMES=["morocco", "maroc", "mar", "ma", "المغرب"],
    # ---- performance / output ----
    NWORK=4,                                   # parallel processes reading the WRF files (one per member)
    USE_CACHE=True,                            # keep one .npz per day in OUT/cache
    DPI=200,
    SAVE_PDF=False,
)
C = types.SimpleNamespace(**CONFIG)

# =====================================================================================================
#  variables
# =====================================================================================================
VAR_INFO = {
    "T2":   dict(label="2 m temperature",          unit="°C",  cmap="RdYlBu_r", div=False, zero=False),
    "U10":  dict(label="10 m eastward wind",       unit="m/s", cmap="RdBu_r",   div=True,  zero=False),
    "V10":  dict(label="10 m northward wind",      unit="m/s", cmap="RdBu_r",   div=True,  zero=False),
    "WS10": dict(label="10 m wind speed",          unit="m/s", cmap="viridis",  div=False, zero=True),
    "D2M":  dict(label="2 m dewpoint temperature", unit="°C",  cmap="YlGnBu",   div=False, zero=False),
    "PSFC": dict(label="Surface pressure",         unit="hPa", cmap="viridis",  div=False, zero=False),
    "RAIN": dict(label="Accumulated precipitation", unit="mm", cmap="Blues",    div=False, zero=True),
}
RAW_OF = {"T2": ["T2"], "U10": ["U10"], "V10": ["V10"], "WS10": ["U10", "V10"], "D2M": ["D2M"],
          "PSFC": ["PSFC"], "RAIN": ["RAIN"]}
for _v in C.VARS:
    assert _v in VAR_INFO, f"unknown variable {_v}: choose among {list(VAR_INFO)}"
RAW = sorted({r for v in C.VARS for r in RAW_OF[v]})          # fields physically read from WRF / ERA5

CTRL = C.CTRL
MEMBERS = [f"ens{i}" for i in range(1, C.N_MEMBERS + 1)]
ALL = [CTRL] + MEMBERS
N = len(MEMBERS)
DATASETS = Path(C.DATASETS)
OUT = Path(C.OUT)
CACHE = OUT / "cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 100, "savefig.bbox": "tight",
})


def save_fig(fig, outdir, name):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.png", dpi=C.DPI)
    if C.SAVE_PDF:
        fig.savefig(outdir / f"{name}.pdf")
    plt.close(fig)
    print("   saved", outdir / f"{name}.png")


# =====================================================================================================
#  1. reading the WRF outputs (parallel over members, cached per day)
# =====================================================================================================
def _wrf_path(day, ens, t):
    return DATASETS / f"sim_{day}_both" / ens / "wrf_out" / f"wrfout_d01_{t:%Y-%m-%d_%H:%M:%S}"


def _read_one(p):
    """Read the needed fields of one wrfout file (WRF U10/V10 are rotated to east/north)."""
    import netCDF4 as nc
    out = {}
    with nc.Dataset(str(p)) as ds:
        ds.set_auto_maskandscale(False)
        V = ds.variables
        g = lambda n: np.asarray(V[n][0], dtype="float32")
        if "T2" in RAW or "D2M" in RAW:
            out["T2"] = g("T2") - np.float32(273.15)
        if "PSFC" in RAW or "D2M" in RAW:
            ps = g("PSFC")
            out["PSFC"] = ps / np.float32(100.0)
        if "U10" in RAW or "V10" in RAW:
            ug, vg, ca, sa = g("U10"), g("V10"), g("COSALPHA"), g("SINALPHA")
            out["U10"] = ug * ca - vg * sa
            out["V10"] = vg * ca + ug * sa
        if "D2M" in RAW:                                   # dewpoint from Q2 and PSFC
            q2, eps = g("Q2"), np.float32(0.622)
            e2 = q2 * ps / (eps + q2)
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.log(e2 / np.float32(611.2))
                td = np.float32(243.5) * lr / (np.float32(17.67) - lr)
            out["D2M"] = np.where(e2 > 0, td, np.nan).astype("float32")
        if "RAIN" in RAW:                                  # RAINNC + RAINC (+ buckets), accumulated since the start
            bucket = float(getattr(ds, "BUCKET_MM", -1))
            tot = None
            for acc, cnt in (("RAINNC", "I_RAINNC"), ("RAINC", "I_RAINC")):
                if acc in V:
                    a = g(acc)
                    if cnt in V and bucket > 0:
                        a = a + g(cnt) * np.float32(bucket)
                    tot = a if tot is None else tot + a
            if tot is None:
                raise KeyError("RAINNC / RAINC not found in wrfout")
            out["RAIN"] = tot
    return out


def _read_member(args):
    day, ens, times = args
    arrs, nread, bad = {}, 0, []
    for j, t in enumerate(times):
        p = _wrf_path(day, ens, t)
        if not p.exists():
            continue
        try:
            f = _read_one(p)
        except Exception as e:
            bad.append((p.name, repr(e)[:80])); continue
        for v in RAW:
            if v not in arrs:
                arrs[v] = np.full((len(times),) + f[v].shape, np.nan, "float32")
            arrs[v][j] = f[v]
        nread += 1
    return ens, arrs, nread, bad


def load_day(day):
    """-> dict(times, lat, lon, fc={var: (member, time, y, x)}) with member 0 = ens0."""
    import netCDF4 as nc
    cf = CACHE / f"wrf_{day}.npz"
    if C.USE_CACHE and cf.exists():
        try:
            with np.load(cf) as z:
                if all(f"fc_{v}" in z.files for v in RAW):
                    print(f"  {day}: WRF fields read from cache")
                    return dict(times=pd.to_datetime(z["times"]), lat=z["lat"], lon=z["lon"],
                                fc={v: z[f"fc_{v}"] for v in RAW})
        except Exception as e:
            print("  cache unreadable ->", repr(e)[:60])
    d = DATASETS / f"sim_{day}_both" / CTRL / "wrf_out"
    times = sorted(pd.to_datetime(f.name.replace("wrfout_d01_", ""), format="%Y-%m-%d_%H:%M:%S")
                   for f in d.glob("wrfout_d01_*"))
    if not times:
        raise FileNotFoundError(f"no wrfout files for {CTRL} in {d}")
    with nc.Dataset(str(_wrf_path(day, CTRL, times[0]))) as ds:
        lat = np.asarray(ds.variables["XLAT"][0], dtype="float32")
        lon = np.asarray(ds.variables["XLONG"][0], dtype="float32")
    t0 = time.time()
    tasks = [(day, e, times) for e in ALL]
    with mp.get_context("fork").Pool(min(C.NWORK, len(tasks))) as pool:
        res = dict((r[0], r) for r in pool.imap_unordered(_read_member, tasks))
    shape = (len(ALL), len(times)) + lat.shape
    fc = {v: np.full(shape, np.nan, "float32") for v in RAW}
    for i, e in enumerate(ALL):
        _, arrs, nread, bad = res[e]
        if nread < len(times) or bad:
            print(f"  {day} {e}: {nread}/{len(times)} files read", bad[:2])
        for v, a in arrs.items():
            fc[v][i] = a
    if "RAIN" in fc:                                       # accumulation since the first output time
        fc["RAIN"] = fc["RAIN"] - fc["RAIN"][:, :1]
    print(f"  {day}: read {len(ALL)} members x {len(times)} times in {time.time() - t0:.0f} s")
    if C.USE_CACHE:
        np.savez(cf, times=np.array(times, dtype="datetime64[ns]"), lat=lat, lon=lon,
                 **{f"fc_{v}": fc[v] for v in RAW})
    return dict(times=pd.DatetimeIndex(times), lat=lat, lon=lon, fc=fc)


# =====================================================================================================
#  2. ERA5 interpolated to the WRF grid (optional)
# =====================================================================================================
ERA_SPEC = {"T2": "2t", "U10": "10u", "V10": "10v", "D2M": "2d", "PSFC": "sp", "RAIN": "tp"}


def open_era_var(path, short, bbox):
    import xarray as xr
    ds = xr.open_dataset(path, engine="cfgrib",
                         backend_kwargs=dict(filter_by_keys={"shortName": short}, indexpath=""))
    if not ds.data_vars:
        ds.close(); raise ValueError(f"No GRIB messages for {short} in {path}")
    da = ds[list(ds.data_vars)[0]]
    if "valid_time" in da.coords and da["valid_time"].ndim == 1:
        da = da.drop_vars("time", errors="ignore")
        da = da.swap_dims({da["valid_time"].dims[0]: "valid_time"}).rename(valid_time="time")
    elif "valid_time" in da.coords and da["valid_time"].ndim == 2:      # accumulated fields: forecast time x step
        tdim, sdim = da["valid_time"].dims
        rest = [d for d in da.dims if d not in (tdim, sdim)]
        vt = da["valid_time"].transpose(tdim, sdim).values.reshape(-1)
        vals = da.transpose(tdim, sdim, *rest).values.reshape((-1,) + tuple(da.sizes[d] for d in rest))
        da = xr.DataArray(vals, dims=("time",) + tuple(rest), name=da.name,
                          coords={"time": vt, **{d: da[d].values for d in rest}})
        da = da.dropna("time", how="all")
    da = da.reset_coords(drop=True).sortby("latitude")
    if da.longitude.max() > 180 and bbox["lon0"] < 0:
        da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(latitude=slice(bbox["lat0"], bbox["lat1"]),
                  longitude=slice(bbox["lon0"], bbox["lon1"])).load()


def load_era(times, lat2d, lon2d, pad=1.5):
    """ERA5 fields on the WRF grid and valid times: dict(var -> (time, y, x)), or None if unavailable."""
    import xarray as xr
    t = pd.DatetimeIndex(times)
    bbox = dict(lat0=float(lat2d.min() - pad), lat1=float(lat2d.max() + pad),
                lon0=float(lon2d.min() - pad), lon1=float(lon2d.max() + pad))
    dates = [x.strftime("%Y_%m_%d") for x in pd.date_range(t[0].normalize() - pd.Timedelta("1D"),
                                                            t[-1].normalize() + pd.Timedelta("1D"))]
    files = [DATASETS / f"datain_{dt}" / f"single_{dt}.grib" for dt in dates]
    files = [f for f in files if f.exists()]
    if not files:
        print("  no ERA5 single_*.grib found for these dates -> ERA5 panels skipped")
        return None
    data = {}
    for v in RAW:
        parts = []
        for f in files:
            try:
                parts.append(open_era_var(str(f), ERA_SPEC[v], bbox))
            except Exception as e:
                print(f"  ERA5 {v} in {f.name}: {repr(e)[:80]}")
        if not parts:
            print(f"  ERA5 {v} unavailable -> skipped"); continue
        a = xr.concat(parts, dim="time").sortby("time")
        a = a.isel(time=~a.indexes["time"].duplicated())
        if v in ("T2", "D2M"): a = a - 273.15
        elif v == "PSFC":      a = a / 100.0
        elif v == "RAIN":                                   # hourly accumulations (m) -> mm accumulated since t[0]
            cum = (a * 1000.0).sel(time=slice(t[0], t[-1])).cumsum("time", skipna=False).reindex(time=t)
            a = cum - cum.isel(time=0)
        if v != "RAIN":
            a = a.reindex(time=t, method="nearest", tolerance=pd.Timedelta("31min"))
        lon = lon2d if float(a.longitude.min()) < 0 else lon2d % 360
        a = a.interp(latitude=xr.DataArray(lat2d, dims=("y", "x")), longitude=xr.DataArray(lon, dims=("y", "x")),
                     method="linear")
        data[v] = a.values.astype("float32")
    return data or None


# =====================================================================================================
#  3. land mask, projection and map helper
# =====================================================================================================
def find_shapefile():
    cands = [Path(C.SHAPEFILE)] if C.SHAPEFILE else []
    cands += [DATASETS / "shapefile" / "maroc-world.shp", Path(C.ROOT) / "shapefile" / "maroc-world.shp",
              Path(C.ROOT) / "datasets" / "shapefile" / "maroc-world.shp"]
    return next((p for p in cands if p.exists()), None)


def morocco_geometry(shp):
    import shapefile as _pyshp
    from shapely.geometry import shape as _shape
    from shapely.ops import unary_union
    try:
        rd = _pyshp.Reader(str(shp), encoding="utf-8", encodingErrors="replace")
    except TypeError:
        rd = _pyshp.Reader(str(shp), encoding="latin-1")
    cols = [f[0] for f in rd.fields[1:]]
    nm = {str(n).strip().lower() for n in C.MASK_NAMES}
    picked = []
    for sr in rd.shapeRecords():
        vals = list(dict(zip(cols, sr.record)).values())
        if any(isinstance(x, str) and (x.strip().lower() in nm or "morocco" in x.lower() or "maroc" in x.lower())
               for x in vals):
            picked.append(sr.shape)
    if not picked:
        print("WARNING: no Morocco feature found in the shapefile -> using ALL features")
        picked = [sr.shape for sr in rd.shapeRecords()]
    return unary_union([_shape(p.__geo_interface__).buffer(0) for p in picked])


def land_mask(lat, lon, shp):
    import shapely
    geom = morocco_geometry(shp)
    lo, la = np.asarray(lon, dtype="float64"), np.asarray(lat, dtype="float64")
    if hasattr(shapely, "contains_xy"):
        return np.asarray(shapely.contains_xy(geom, lo, la))
    from shapely import vectorized
    return np.asarray(vectorized.contains(geom, lo, la))


try:
    import cartopy.crs as ccrs
    from cartopy.io import shapereader
    from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print("cartopy not found -> plain lon/lat axes (pip install cartopy)")

MAP = dict(proj=None, X=None, Y=None, ext=None, lines=[], lon=None, lat=None)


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


def setup_map(day, lat, lon, shp):
    """Projection of the WRF domain (from the wrfout attributes) + shapefile outlines inside the domain."""
    MAP["lat"], MAP["lon"] = lat, lon
    if not HAS_CARTOPY:
        return
    import netCDF4 as nc
    try:
        f = sorted((DATASETS / f"sim_{day}_both" / CTRL / "wrf_out").glob("wrfout_d01_*"))[0]
        with nc.Dataset(str(f)) as ds:
            mp_, tl1, tl2 = int(ds.getncattr("MAP_PROJ")), float(ds.getncattr("TRUELAT1")), float(ds.getncattr("TRUELAT2"))
            slon, clat = float(ds.getncattr("STAND_LON")), float(ds.getncattr("CEN_LAT"))
        if mp_ == 1:
            proj = ccrs.LambertConformal(central_longitude=slon, central_latitude=clat, standard_parallels=(tl1, tl2))
        elif mp_ == 2:
            proj = ccrs.Stereographic(central_longitude=slon, central_latitude=tl1)
        elif mp_ == 3:
            proj = ccrs.Mercator(central_longitude=slon, latitude_true_scale=tl1)
        else:
            proj = ccrs.PlateCarree()
    except Exception as e:
        print("could not read the projection from wrfout (", repr(e)[:80], ") -> estimated Lambert")
        proj = ccrs.LambertConformal(central_longitude=float(lon.mean()), central_latitude=float(lat.mean()),
                                     standard_parallels=(float(lat.min()), float(lat.max())))
    xyz = proj.transform_points(ccrs.PlateCarree(), np.asarray(lon), np.asarray(lat))
    MAP["proj"], MAP["X"], MAP["Y"] = proj, xyz[..., 0], xyz[..., 1]
    MAP["ext"] = [float(MAP["X"].min()), float(MAP["X"].max()), float(MAP["Y"].min()), float(MAP["Y"].max())]
    if shp is not None:
        ex = [float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())]
        for g in shapereader.Reader(str(shp)).geometries():
            b = g.bounds
            if b[2] >= ex[0] - 1 and b[0] <= ex[1] + 1 and b[3] >= ex[2] - 1 and b[1] <= ex[3] + 1:
                MAP["lines"] += list(_lines(g))


def new_axes(nrows, ncols, w, h):
    kw = dict(subplot_kw=dict(projection=MAP["proj"])) if HAS_CARTOPY else {}
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), constrained_layout=True,
                             squeeze=False, **kw)
    return fig, axes


def map_panel(ax, f, cmap, vmin, vmax, title, txt=None, left=True, bottom=True):
    if HAS_CARTOPY:
        im = ax.pcolormesh(MAP["X"], MAP["Y"], f, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
        for xy in MAP["lines"]:
            ax.plot(xy[:, 0], xy[:, 1], transform=ccrs.PlateCarree(), color="k", lw=0.6, zorder=5)
        ax.set_extent(MAP["ext"], crs=MAP["proj"])
        gl = ax.gridlines(draw_labels=True, lw=0.3, color="0.4", alpha=0.5, ls=":")
        gl.top_labels = gl.right_labels = False
        gl.left_labels, gl.bottom_labels = left, bottom
        gl.xlabel_style = gl.ylabel_style = {"size": 6.5}
        gl.xformatter, gl.yformatter = LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    else:
        lo, la = MAP["lon"], MAP["lat"]
        im = ax.pcolormesh(lo, la, f, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
        ax.set_xlim(lo.min(), lo.max()); ax.set_ylim(la.min(), la.max()); ax.set_aspect("equal")
        ax.spines[["top", "right"]].set_visible(True)
    ax.set_title(title, loc="left", pad=3)
    if txt:
        ax.text(0.98, 0.03, txt, transform=ax.transAxes, va="bottom", ha="right", fontsize=6.5,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    return im


def lims(arrs, div=False, zero=False, q=(2, 98)):
    x = np.concatenate([np.ravel(a)[np.isfinite(np.ravel(a))] for a in arrs if a is not None] or [np.zeros(1)])
    if x.size == 0:
        return 0.0, 1.0
    if div:
        m = float(np.percentile(np.abs(x), q[1])) or 1e-6
        return -m, m
    lo, hi = (float(v) for v in np.percentile(x, q))
    if zero:
        lo, hi = 0.0, max(hi, 1.0)
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi


def cbar(fig, im, ax, label):
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.9, pad=0.04, aspect=28)
    cb.set_label(label, fontsize=7); cb.ax.tick_params(width=0.5, length=2.5, labelsize=6.5)
    cb.outline.set_linewidth(0.5)
    return cb


def lead_idx(d, h):
    return int(np.argmin(np.abs(d["lead"] - h)))


def ens_stats(a):
    """a: (members, ...) -> mean, std over the members (NaN safe)."""
    return np.nanmean(a, 0), np.nanstd(a, 0, ddof=1)


# =====================================================================================================
#  4. figures
# =====================================================================================================
def fig_domain(mask, outdir):
    fig, axes = new_axes(1, 1, 4.6, 4.0)
    map_panel(axes[0, 0], np.where(mask, 1.0, np.nan), "Greens", 0, 1.6, "Evaluation domain: Morocco land points")
    save_fig(fig, outdir, "domain")


def fig_maps(day, d, v, h, outdir):
    """ERA5 | ens0 | ens mean | spread | ens mean - ens0 | ens mean - ERA5 at lead h."""
    info, j = VAR_INFO[v], lead_idx(d, h)
    fc = d["fc"][v][:, j]
    ctrl, (mean, spr) = fc[0], ens_stats(fc[1:])
    era = d["obs"][v][j] if d["obs"] is not None and v in d["obs"] else None
    u = info["unit"]
    panels = []
    if era is not None:
        panels.append(("ERA5", era, "f"))
    panels += [("ens0 (ERA5-driven WRF)", ctrl, "f"), ("TabGAN ensemble mean", mean, "f"),
               ("Ensemble spread (std)", spr, "s"), ("Ens mean $-$ ens0", mean - ctrl, "d")]
    if era is not None:
        panels.append(("Ens mean $-$ ERA5", mean - era, "d"))
    vmin, vmax = lims([era, ctrl, mean], info["div"], info["zero"])
    smax = lims([spr], zero=True)[1]
    dl = lims([p[1] for p in panels if p[2] == "d"], div=True)[1]
    ncol = 3; nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = new_axes(nrow, ncol, 3.4, 3.3)
    for ax in axes.ravel():
        ax.set_visible(False)
    for k, (t, f, kind) in enumerate(panels):
        ax = axes[k // ncol, k % ncol]; ax.set_visible(True)
        if kind == "f":
            im = map_panel(ax, f, info["cmap"], vmin, vmax, t, f"mean {np.nanmean(f):.2f}", k % ncol == 0, k // ncol == nrow - 1)
            lab = f"{v} ({u})"
        elif kind == "s":
            im = map_panel(ax, f, "YlGnBu", 0, smax, t, f"mean {np.nanmean(f):.2f}", k % ncol == 0, k // ncol == nrow - 1)
            lab = f"spread ({u})"
        else:
            im = map_panel(ax, f, "RdBu_r", -dl, dl, t, f"mean {np.nanmean(f):+.2f}", k % ncol == 0, k // ncol == nrow - 1)
            lab = f"difference ({u})"
        cbar(fig, im, ax, lab)
    fig.suptitle(f"{info['label']}: {day}, lead {d['lead'][j]:.0f} h (valid {d['times'][j]:%Y-%m-%d %H:%M})",
                 fontsize=9.5, fontweight="bold")
    save_fig(fig, outdir, f"maps_{v}_lead{int(round(d['lead'][j])):03d}h")


def fig_member_diff(day, d, v, h, outdir):
    """Every member minus ens0, one panel per member (common colour scale)."""
    info, j = VAR_INFO[v], lead_idx(d, h)
    fc = d["fc"][v][:, j]
    diffs = fc[1:] - fc[0]
    dl = lims(list(diffs), div=True)[1]
    ncol = 5; nrow = int(np.ceil(N / ncol))
    fig, axes = new_axes(nrow, ncol, 2.9, 2.8)
    for ax in axes.ravel():
        ax.set_visible(False)
    im = None
    for k in range(N):
        ax = axes[k // ncol, k % ncol]; ax.set_visible(True)
        rms = float(np.sqrt(np.nanmean(diffs[k] ** 2)))
        im = map_panel(ax, diffs[k], "RdBu_r", -dl, dl, MEMBERS[k], f"RMS {rms:.2f}", k % ncol == 0, k // ncol == nrow - 1)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), orientation="horizontal", shrink=0.5, pad=0.02, aspect=40)
    cb.set_label(f"member $-$ ens0 ({info['unit']})")
    fig.suptitle(f"{info['label']}: members minus ens0, {day}, lead {d['lead'][j]:.0f} h", fontsize=9.5, fontweight="bold")
    save_fig(fig, outdir, f"member_diff_{v}_lead{int(round(d['lead'][j])):03d}h")


def _spaghetti(ax, t, fc, era=None, label_members=True):
    for m in range(1, fc.shape[0]):
        ax.plot(t, fc[m], color="tab:red", lw=0.6, alpha=0.35, label="members" if (m == 1 and label_members) else None)
    ax.plot(t, np.nanmean(fc[1:], 0), color="tab:red", lw=1.6, ls="--", label="ensemble mean")
    ax.plot(t, fc[0], color="k", lw=1.5, label="ens0")
    if era is not None:
        ax.plot(t, era, color="tab:blue", lw=1.5, label="ERA5")
    ax.grid(alpha=0.3)


def fig_timeseries(day, d, outdir):
    """Land-mean time series of every variable."""
    nv = len(C.VARS)
    fig, axes = plt.subplots(nv, 1, figsize=(8, 2.6 * nv), sharex=True, squeeze=False)
    for i, v in enumerate(C.VARS):
        fc = np.nanmean(d["fc"][v], axis=(2, 3))
        era = np.nanmean(d["obs"][v], axis=(1, 2)) if d["obs"] is not None and v in d["obs"] else None
        _spaghetti(axes[i, 0], d["times"], fc, era)
        axes[i, 0].set_ylabel(f"{v} ({VAR_INFO[v]['unit']})"); axes[i, 0].set_title(f"{VAR_INFO[v]['label']}: land mean", loc="left")
        if i == 0:
            axes[i, 0].legend(ncol=4, loc="upper right")
    fig.autofmt_xdate(); fig.suptitle(f"Domain-mean time series, {day}", fontweight="bold")
    fig.tight_layout(); save_fig(fig, outdir, "timeseries_landmean")


def nearest_point(lat, lon, la, lo):
    dist = (lat - la) ** 2 + ((lon - lo) * np.cos(np.deg2rad(la))) ** 2
    k = np.unravel_index(np.nanargmin(dist), dist.shape)
    return k, float(np.sqrt(dist[k]))


def fig_points(day, d, outdir):
    """Plumes (all members + ens0 + ERA5) at the cities of C.POINTS."""
    pts = []
    for name, (la, lo) in C.POINTS.items():
        k, dd = nearest_point(d["lat"], d["lon"], la, lo)
        if dd > 0.5:
            print(f"   point {name} is outside the domain (nearest grid point {dd:.2f} deg away) -> skipped"); continue
        if not np.isfinite(d["fc"][C.VARS[0]][0, :, k[0], k[1]]).any():
            print(f"   point {name} is outside the land mask -> skipped"); continue
        pts.append((name, k))
    if not pts:
        return
    fig, axes = plt.subplots(len(pts), len(C.VARS), figsize=(4.4 * len(C.VARS), 2.5 * len(pts)),
                             sharex=True, squeeze=False)
    for r, (name, k) in enumerate(pts):
        for c, v in enumerate(C.VARS):
            fc = d["fc"][v][:, :, k[0], k[1]]
            era = d["obs"][v][:, k[0], k[1]] if d["obs"] is not None and v in d["obs"] else None
            _spaghetti(axes[r, c], d["times"], fc, era, label_members=True)
            axes[r, c].set_title(f"{name}: {v} ({VAR_INFO[v]['unit']})", loc="left")
            if r == 0 and c == 0:
                axes[r, c].legend(ncol=2, loc="upper right")
    fig.autofmt_xdate(); fig.suptitle(f"Plumes at selected points, {day}", fontweight="bold")
    fig.tight_layout(); save_fig(fig, outdir, "points_plumes")


def fig_spread(day, d, outdir):
    """Land-mean ensemble spread and member-to-ens0 RMS distance versus lead time."""
    nv = len(C.VARS)
    fig, axes = plt.subplots(2, nv, figsize=(4.6 * nv, 6.2), squeeze=False)
    for i, v in enumerate(C.VARS):
        fc = d["fc"][v]
        spr = np.sqrt(np.nanmean(np.nanvar(fc[1:], axis=0, ddof=1), axis=(1, 2)))
        axes[0, i].plot(d["lead"], spr, "b-o", ms=3)
        axes[0, i].set_title(f"{v}: ensemble spread (RMS over land)", loc="left"); axes[0, i].set_ylabel(VAR_INFO[v]["unit"])
        for m in range(1, N + 1):
            dist = np.sqrt(np.nanmean((fc[m] - fc[0]) ** 2, axis=(1, 2)))
            axes[1, i].plot(d["lead"], dist, lw=0.9, alpha=0.7, label=MEMBERS[m - 1])
        axes[1, i].set_title(f"{v}: member $-$ ens0 (RMS over land)", loc="left"); axes[1, i].set_ylabel(VAR_INFO[v]["unit"])
        for a in axes[:, i]:
            a.set_xlabel("lead time (h)"); a.grid(alpha=0.3)
    axes[1, 0].legend(ncol=2, fontsize=6)
    fig.suptitle(f"Spread and member departure from ens0, {day}", fontweight="bold")
    fig.tight_layout(); save_fig(fig, outdir, "spread_vs_lead")


def fig_hist(day, d, outdir):
    """Distributions of the members vs ens0 vs ERA5 (all land points, all times)."""
    nv = len(C.VARS)
    fig, axes = plt.subplots(1, nv, figsize=(4.4 * nv, 3.4), squeeze=False)
    s = (slice(None), slice(None), slice(None, None, 3), slice(None, None, 3))
    for i, v in enumerate(C.VARS):
        ax = axes[0, i]
        fc = d["fc"][v][s]
        ref = fc[0]; ref = ref[np.isfinite(ref)]
        era = None
        if d["obs"] is not None and v in d["obs"]:
            era = d["obs"][v][:, ::3, ::3]; era = era[np.isfinite(era)]
        base = ref if era is None or era.size == 0 else np.r_[ref, era]
        lo, hi = np.percentile(base, [0.5, 99.5]) if base.size else (0, 1)
        if hi <= lo: hi = lo + 1.0
        bins = np.linspace(lo, hi, 60)
        for m in range(1, N + 1):
            x = fc[m]; x = x[np.isfinite(x)]
            ax.hist(x, bins, density=True, histtype="step", color="tab:red", alpha=0.35)
        ax.hist(ref, bins, density=True, histtype="step", color="k", lw=1.5, label="ens0")
        if era is not None and era.size:
            ax.hist(era, bins, density=True, histtype="step", color="tab:blue", lw=2, label="ERA5")
        ax.plot([], [], color="tab:red", label=f"ens1-{N}")
        ax.set_title(f"{v} ({VAR_INFO[v]['unit']})", loc="left"); ax.set_ylabel("density")
        if VAR_INFO[v]["zero"] and v == "RAIN":
            ax.set_yscale("log")
        ax.legend()
    fig.suptitle(f"Distributions, {day}", fontweight="bold")
    fig.tight_layout(); save_fig(fig, outdir, "distributions")


# =====================================================================================================
#  5. main
# =====================================================================================================
def discover_days():
    days = sorted(p.name[4:14] for p in DATASETS.glob("sim_*_both") if p.is_dir())
    if C.DAYS:
        days = [d for d in days if d in set(C.DAYS)]
    return days[:C.MAX_DAYS] if C.MAX_DAYS else days


def prepare(d, mask):
    """Mask outside Morocco, derive WS10, add the lead axis."""
    d["lead"] = ((d["times"] - d["times"][0]) / pd.Timedelta("1h")).values
    for a in list(d["fc"].values()) + list((d["obs"] or {}).values()):
        a[..., ~mask] = np.nan
    if "WS10" in C.VARS:
        d["fc"]["WS10"] = np.hypot(d["fc"]["U10"], d["fc"]["V10"])
        if d["obs"] is not None and "U10" in d["obs"] and "V10" in d["obs"]:
            d["obs"]["WS10"] = np.hypot(d["obs"]["U10"], d["obs"]["V10"])
    return d


def run_day(day, F, shp_ready):
    print(f"\n=== {day} ===")
    d = load_day(day)
    d["obs"] = load_era(d["times"], d["lat"], d["lon"]) if C.USE_ERA5 else None
    if not shp_ready["done"]:
        shp = find_shapefile()
        if C.LAND_ONLY and shp is None:
            print("WARNING: shapefile not found -> no land mask, no outlines")
        shp_ready.update(done=True, shp=shp, lat=d["lat"], lon=d["lon"],
                         mask=land_mask(d["lat"], d["lon"], shp) if (C.LAND_ONLY and shp is not None)
                         else np.ones(d["lat"].shape, bool))
        print(f"land mask: {int(shp_ready['mask'].sum())} of {shp_ready['mask'].size} grid points kept")
        setup_map(day, d["lat"], d["lon"], shp)
        if F.get("domain"):
            fig_domain(shp_ready["mask"], OUT)
    d = prepare(d, shp_ready["mask"])
    outdir = OUT / day
    if F.get("maps"):
        for v in C.VARS:
            for h in C.LEADS_H:
                fig_maps(day, d, v, h, outdir)
    if F.get("member_diff"):
        for v in C.VARS:
            for h in C.LEADS_H:
                fig_member_diff(day, d, v, h, outdir)
    if F.get("timeseries"): fig_timeseries(day, d, outdir)
    if F.get("points"):     fig_points(day, d, outdir)
    if F.get("spread"):     fig_spread(day, d, outdir)
    if F.get("hist"):       fig_hist(day, d, outdir)


def main():
    days = discover_days()
    assert days, f"no sim_YYYY_MM_DD_both folder found in {DATASETS}"
    print(f"{len(days)} simulation day(s):", days)
    ready = dict(done=False)
    for day in days:
        try:
            run_day(day, C.FIGURES, ready)
        except Exception as e:
            print(f"SKIP {day} -> {repr(e)}")
    print("\nDone. Figures are in", OUT)


if __name__ == "__main__":
    main()
