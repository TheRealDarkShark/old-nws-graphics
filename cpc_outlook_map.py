#!/usr/bin/env python3
"""
cpc_outlook_map.py
==================

Redraw NOAA CPC 6-10 / 8-14 day temperature and precipitation outlooks in the
pre-2017 CPC style:

  * banded probability shading (33/40/50/.../90) with dotted band edges
  * near-normal areas left white, big A / B / N letters at each center
  * GrADS-style Hershey lettering, polar-stereographic frame fitted to the old maps
  * dashed black climatology lines over the CONUS (none over Alaska; Hawaii omitted)

Data sources
------------
Forecast       CPC GIS shapefiles (polygons: cat = Above/Below/Normal, prob = 33..90)
               https://ftp.cpc.ncep.noaa.gov/GIS/us_tempprcpfcst/{610|814}{temp|prcp}_{latest|YYYYMMDD}.zip
               (CPC keeps roughly the last 30 issues online.)
Temperature    NCEI Daily Gridded Normals 1991-2020, daily mean temperature (Tmax+Tmin)/2,
climatology    averaged over the outlook's valid days. One-time ~1.2 GB download that is
               reduced to a small 0.25-degree cache; the raw file is deleted afterwards
               unless --keep-raw is given.
Precipitation  1991-2020 MEDIAN total over the valid days (CPC's old maps drew the median
climatology    for precipitation, not the mean), computed from the CPC Unified Gauge-Based
               Analysis of Daily Precipitation over CONUS (0.25 deg) via NOAA PSL OPeNDAP.
               Results are cached per window.

Usage
-----
  python cpc_outlook_map.py                               # 6-10 day temperature, latest issue
  python cpc_outlook_map.py --var prcp                    # 6-10 day precipitation
  python cpc_outlook_map.py --period 610 814 --var temp prcp   # all four maps
  python cpc_outlook_map.py --date 20261020               # an archived issue
  python cpc_outlook_map.py --shapefile 610temp_20261027.zip   # a file you already have
  python cpc_outlook_map.py --scale 2                     # 1438 x 1520 px instead of 719 x 760
  python cpc_outlook_map.py --no-clim                     # skip the dashed climatology lines

Requirements
------------
  pip install numpy scipy matplotlib cartopy geopandas shapely xarray netCDF4
  pip install Hershey-Fonts      # optional, for the authentic GrADS lettering

Natural Earth boundaries are downloaded by cartopy on first use.
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import cartopy.crs as ccrs  # noqa: E402
import cartopy.io.shapereader as shpreader  # noqa: E402
import contourpy  # noqa: E402
import geopandas as gpd  # noqa: E402
import shapely  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from shapely.geometry import LineString, MultiPolygon, Polygon  # noqa: E402
from shapely.ops import polylabel, substring, unary_union  # noqa: E402

# --------------------------------------------------------------------------------------
# Data locations
# --------------------------------------------------------------------------------------
CPC_GIS_URL = "https://ftp.cpc.ncep.noaa.gov/GIS/us_tempprcpfcst/{period}{var}_{tag}.zip"
NCEI_TAVG_URL = (
    "https://www.ncei.noaa.gov/archive/accession/0259962/data/0-data/"
    "tavg-1991_2020-daily-normals-v1.0.nc"
)
# CPC Unified CONUS precipitation at PSL. 1948-2006 live in the main folder and later
# years in RT/; both are tried for every year, OPeNDAP first, then a plain download.
PSL_OPENDAP = [
    "https://psl.noaa.gov/thredds/dodsC/Datasets/cpc_us_precip/precip.V1.0.{year}.nc",
    "https://psl.noaa.gov/thredds/dodsC/Datasets/cpc_us_precip/RT/precip.V1.0.{year}.nc",
]
PSL_DOWNLOAD = [
    "https://downloads.psl.noaa.gov/Datasets/cpc_us_precip/precip.V1.0.{year}.nc",
    "https://downloads.psl.noaa.gov/Datasets/cpc_us_precip/RT/precip.V1.0.{year}.nc",
]
CLIM_YEARS = range(1991, 2021)
DEFAULT_CACHE = Path.home() / ".cache" / "cpc_outlook_map"
RUNS_DIR = Path(__file__).resolve().parent / "runs" / "cpc_outlooks"  # default output folder
USER_AGENT = "cpc-outlook-map/1.0 (python)"

# Python on Windows often can't find a CA bundle; use certifi's when available.
try:
    import certifi
    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CONTEXT = ssl.create_default_context()

# --------------------------------------------------------------------------------------
# Frame and layout. The projection and limits were fitted to CPC's 719 x 760 px GrADS
# output (map area 719 x 668 px): polar stereographic, central meridian 100W.
# All layout numbers below are in those "base pixels", origin at the top-left.
# --------------------------------------------------------------------------------------
PROJ = ccrs.NorthPolarStereo(central_longitude=-100.0)
PC = ccrs.PlateCarree()
XLIM = (-4661053.2, 4529520.0)
YLIM = (-8886318.6, -347649.7)
BASE_W, BASE_H, MAP_H = 719, 760, 668
PX_PER_M = BASE_W / (XLIM[1] - XLIM[0])  # same vertically (square pixels)

PERIODS = {"610": ("6-10", 6, 10), "814": ("8-14", 8, 14)}
VARS = {"temp": "TEMPERATURE", "prcp": "PRECIPITATION"}

# Probability bins and colors. Temperature colors were sampled from CPC's own legend;
# precipitation colors from CPC's brown/green ramp. Index i covers LEVELS[i]..LEVELS[i+1].
LEVELS = [33, 40, 50, 60, 70, 80, 90]
COLORS = {
    "temp": {
        "B": ["#a0c0de", "#77b5e2", "#389fdb", "#005ca1", "#2d3e6e", "#221852", "#1b1241"],
        "A": ["#e7b168", "#e38b4a", "#da5630", "#c72e28", "#cc3047", "#892f38", "#622228"],
    },
    "prcp": {
        "B": ["#f0d493", "#d8a74d", "#b36e34", "#9a4c2c", "#814104", "#63361c", "#4c2c2c"],
        "A": ["#b3daab", "#94cd7e", "#48ae38", "#058f41", "#357b5b", "#35543c", "#275514"],
    },
}
CLIM_LEVELS = {
    "temp": None,  # every 5 F across the data range
    "prcp": [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
}

# Sizes in base pixels
LETTER_CAP = 16      # A / B / N
PROB_CAP = 10        # probability labels on the dotted lines
CLIM_CAP = 8.5       # climatology labels on the dashed lines
LINE_PX = 1.0        # map boundary line width
EDGE_PX = 5          # contour pieces this close to a coast/border are not contours
PT_PER_PX = 0.72     # 1 base px = 0.72 pt at the base 100 dpi


# --------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def download(url: str, dest: Path, force: bool = False) -> Path:
    """Stream a URL to dest (atomic rename), with a simple progress readout."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    log(f"Downloading {url}")
    try:
        with urllib.request.urlopen(req, timeout=120, context=SSL_CONTEXT) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got, last = 0, -1
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total > 50e6:
                    pct = int(100 * got / total)
                    if pct != last and pct % 5 == 0:
                        log(f"  {pct:3d}%  ({got / 1e6:,.0f} / {total / 1e6:,.0f} MB)")
                        last = pct
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"HTTP {e.code} for {url}") from e
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)
    return dest


def daterange(start: dt.date, end: dt.date):
    for i in range((end - start).days + 1):
        yield start + dt.timedelta(days=i)


def safe_date(year: int, month: int, day: int) -> dt.date:
    try:
        return dt.date(year, month, day)
    except ValueError:  # Feb 29 in a non-leap year
        return dt.date(year, month, 28)


def parse_date(value) -> dt.date | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.date()
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    s = str(value).strip()
    if not s or s.lower() in ("nan", "nat", "none"):
        return None
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%d %b %Y"):
        try:
            return dt.datetime.strptime(s[: len(dt.date(2000, 1, 1).strftime(fmt))], fmt).date()
        except ValueError:
            pass
    try:
        return pd.to_datetime(s).date()
    except (ValueError, TypeError):
        return None


def iter_polys(geom):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        yield geom
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from iter_polys(g)


def iter_lines(geom):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        yield geom
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from iter_lines(g)


def polygonal(geom):
    """Keep only the polygon parts of a (possibly mixed) geometry, made valid."""
    if geom is None or geom.is_empty:
        return None
    geom = shapely.make_valid(geom)
    polys = [p for p in iter_polys(geom) if p.area > 0]
    if not polys:
        return None
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def safe_union(geoms):
    geoms = [polygonal(g) for g in geoms]
    geoms = [g for g in geoms if g is not None]
    if not geoms:
        return Polygon()
    try:
        return unary_union(geoms)
    except shapely.errors.GEOSException:
        return unary_union([g.buffer(0) for g in geoms])


def proj_to_px(x, y):
    """Projected map metres -> base pixels (top-left origin)."""
    px = (np.asarray(x) - XLIM[0]) * PX_PER_M
    py = (YLIM[1] - np.asarray(y)) * PX_PER_M
    return px, py


# --------------------------------------------------------------------------------------
# Forecast polygons
# --------------------------------------------------------------------------------------
@dataclass
class Outlook:
    gdf: gpd.GeoDataFrame  # projected to PROJ; columns: cat (A/B/N), prob (int), geometry
    period: str            # "610" or "814"
    var: str               # "temp" or "prcp"
    issued: dt.date
    start: dt.date
    end: dt.date


def _read_vector(path: Path) -> gpd.GeoDataFrame:
    path = Path(path)
    if path.suffix.lower() in (".zip", ".kmz"):
        tmpdir = Path(tempfile.mkdtemp(prefix="cpc_outlook_"))
        try:
            with zipfile.ZipFile(path) as zf:
                members = [m for m in zf.namelist()
                           if not m.endswith("/") and ".." not in Path(m).parts
                           and not Path(m).is_absolute()]
                for m in members:
                    target = tmpdir / Path(m).name
                    with zf.open(m) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            shps = sorted(tmpdir.glob("*.shp")) or sorted(tmpdir.glob("*.kml"))
            if not shps:
                raise RuntimeError(f"No shapefile found inside {path}")
            return gpd.read_file(shps[0])
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    return gpd.read_file(path)


def load_outlook(period: str, var: str, date: str | None, shapefile: str | None,
                 cache_dir: Path) -> Outlook:
    if shapefile:
        path = Path(shapefile)
    else:
        tag = date or "latest"
        url = CPC_GIS_URL.format(period=period, var=var, tag=tag)
        path = download(url, cache_dir / "outlooks" / f"{period}{var}_{tag}.zip",
                        force=(tag == "latest"))
    raw = _read_vector(path)
    cols = {c.lower(): c for c in raw.columns}
    if "cat" not in cols or "prob" not in cols:
        raise RuntimeError(f"{path}: expected 'cat' and 'prob' fields, found {list(raw.columns)}")

    def first(name):
        if name not in cols:
            return None
        vals = raw[cols[name]].dropna()
        return parse_date(vals.iloc[0]) if len(vals) else None

    lead_lbl, d0, d1 = PERIODS[period]
    issued = first("fcst_date") or parse_date(date) or dt.date.today()
    start = first("start_date") or issued + dt.timedelta(days=d0)
    end = first("end_date") or issued + dt.timedelta(days=d1)

    gdf = gpd.GeoDataFrame(
        {
            "cat": raw[cols["cat"]].astype(str).str.strip().str[:1].str.upper(),
            "prob": pd.to_numeric(raw[cols["prob"]], errors="coerce"),
        },
        geometry=raw.geometry.values,
        crs=raw.crs or "EPSG:4326",
    )
    if gdf["prob"].max() <= 1.0:
        gdf["prob"] *= 100.0
    gdf = gdf[gdf["cat"].isin(["A", "B", "N"]) & gdf["prob"].notna()]
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()]
    gdf = gdf.to_crs("EPSG:4326")
    gdf["geometry"] = shapely.make_valid(gdf.geometry.values)
    gdf = gdf.explode(index_parts=False)
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]

    # Drop Hawaii (CPC added it in 2023; the old maps never had it).
    b = gdf.geometry.bounds
    hawaii = (b.minx > -180) & (b.maxx < -150) & (b.maxy < 25) & (b.miny > 15)
    gdf = gdf[~hawaii]

    gdf = gdf.to_crs(PROJ)
    gdf["geometry"] = [polygonal(g) for g in gdf.geometry]
    gdf = gdf[gdf.geometry.notna()]
    gdf["prob"] = gdf["prob"].round().astype(int)
    return Outlook(gdf.reset_index(drop=True), period, var, issued, start, end)


def prob_bin(prob: int) -> int | None:
    idx = [i for i, lv in enumerate(LEVELS) if prob >= lv]
    return idx[-1] if idx else None


# --------------------------------------------------------------------------------------
# Climatology
# --------------------------------------------------------------------------------------
@dataclass
class Climatology:
    lon: np.ndarray     # 1-D, degrees east (-180..180)
    lat: np.ndarray     # 1-D
    values: np.ndarray  # 2-D (lat, lon) in F or inches; NaN outside data
    units: str          # "F" or "in"


def _find_dims(da):
    lat_dim = next((d for d in da.dims if "lat" in d.lower() or d.lower() == "y"), None)
    lon_dim = next((d for d in da.dims if "lon" in d.lower() or d.lower() == "x"), None)
    rest = [d for d in da.dims if d not in (lat_dim, lon_dim)]
    if lat_dim is None or lon_dim is None or len(rest) != 1:
        raise RuntimeError(f"Unexpected dimensions {da.dims}")
    return rest[0], lat_dim, lon_dim


def _mmdd_index(ds, day_dim: str, n: int) -> list[str]:
    """Month-day key for every entry along the day dimension."""
    if day_dim in ds.coords:
        vals = ds[day_dim].values
        try:
            if np.issubdtype(vals.dtype, np.datetime64):
                return [pd.Timestamp(v).strftime("%m%d") for v in vals]
            if vals.dtype == object and hasattr(vals[0], "month"):
                return [f"{v.month:02d}{v.day:02d}" for v in vals]
        except (TypeError, IndexError):
            pass
    year = 2000 if n == 366 else 2001  # leap or no-leap calendar
    if n not in (365, 366):
        raise RuntimeError(f"Day dimension has {n} entries; expected 365 or 366")
    return [(dt.date(year, 1, 1) + dt.timedelta(days=i)).strftime("%m%d") for i in range(n)]


def build_tavg_cache(cache_dir: Path, keep_raw: bool = False, factor: int = 6) -> Path:
    """Reduce NCEI's 5-km daily tavg normals to a 0.25-degree, degF cache (npz)."""
    out = cache_dir / "tavg_1991-2020_daily_0p25.npz"
    if out.exists():
        return out
    import xarray as xr

    raw = cache_dir / "raw" / Path(NCEI_TAVG_URL).name
    log("Building the temperature-normals cache (one-time, ~1.2 GB download).")
    download(NCEI_TAVG_URL, raw)
    try:
        ds = xr.open_dataset(raw)
    except ValueError:
        ds = xr.open_dataset(raw, decode_times=False)
    cands = [v for v in ds.data_vars if ds[v].ndim == 3]
    if not cands:
        raise RuntimeError(f"No 3-D variable in {raw}: {list(ds.data_vars)}")
    name = next((v for v in cands if "tavg" in v.lower()), cands[0])
    da = ds[name]
    day_dim, lat_dim, lon_dim = _find_dims(da)
    n = da.sizes[day_dim]
    mmdd = _mmdd_index(ds, day_dim, n)

    lat = np.asarray(ds[lat_dim].values, float)
    lon = np.asarray(ds[lon_dim].values, float)
    ny, nx = (len(lat) // factor) * factor, (len(lon) // factor) * factor
    lat_c = lat[:ny].reshape(-1, factor).mean(axis=1)
    lon_c = lon[:nx].reshape(-1, factor).mean(axis=1)
    lon_c = np.where(lon_c > 180, lon_c - 360, lon_c)

    units = str(da.attrs.get("units", "")).lower()
    in_f = ("f" in units and "c" not in units.replace("fahrenheit", "")) or "fahrenheit" in units

    blocks = []
    for i in range(0, n, 16):
        blk = da.isel({day_dim: slice(i, i + 16)}).transpose(day_dim, lat_dim, lon_dim)
        arr = np.asarray(blk.values, dtype=np.float32)
        arr[(arr < -90) | (arr > 200)] = np.nan
        arr = arr[:, :ny, :nx].reshape(arr.shape[0], ny // factor, factor, nx // factor, factor)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            arr = np.nanmean(arr, axis=(2, 4))
        blocks.append(arr if in_f else arr * 9.0 / 5.0 + 32.0)
        log(f"  reduced days {i + 1}-{min(i + 16, n)} of {n}")
    data = np.concatenate(blocks, axis=0).astype(np.float32)
    ds.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, lat=lat_c, lon=lon_c, mmdd=np.array(mmdd), tavg_f=data)
    if not keep_raw:
        raw.unlink(missing_ok=True)
    log(f"Saved {out}")
    return out


def temp_climatology(start: dt.date, end: dt.date, cache_dir: Path,
                     keep_raw: bool = False) -> Climatology:
    npz = np.load(build_tavg_cache(cache_dir, keep_raw))
    keys = list(npz["mmdd"])
    idx = []
    for day in daterange(start, end):
        key = day.strftime("%m%d")
        if key not in keys and key == "0229":
            key = "0228"
        idx.append(keys.index(key))
    vals = npz["tavg_f"][idx].mean(axis=0)  # NaN where any day is missing (ocean)
    return Climatology(npz["lon"], npz["lat"], vals, "F")


def _open_precip_year(year: int, cache_dir: Path, opened: dict):
    if year in opened:
        return opened[year]
    import xarray as xr

    order = [0, 1] if year <= 2006 else [1, 0]
    errors = []
    da = None
    for i in order:  # OPeNDAP: only the requested days travel over the network
        url = PSL_OPENDAP[i].format(year=year)
        try:
            da = xr.open_dataset(url)["precip"]
            break
        except Exception as e:  # noqa: BLE001
            errors.append(f"{url}: {e}")
    if da is None:  # fall back to downloading the yearly file (~10-30 MB)
        for i in order:
            url = PSL_DOWNLOAD[i].format(year=year)
            dest = cache_dir / "cpc_us_precip" / Path(url).name
            try:
                download(url, dest)
                da = xr.open_dataset(dest)["precip"]
                break
            except Exception as e:  # noqa: BLE001
                errors.append(f"{url}: {e}")
    if da is None:
        raise RuntimeError(f"Could not open CPC Unified precipitation for {year}:\n  "
                           + "\n  ".join(errors))
    lon = da["lon"].values
    da = da.assign_coords(lon=np.where(lon > 180, lon - 360, lon))
    opened[year] = da
    return da


def precip_climatology(start: dt.date, end: dt.date, cache_dir: Path) -> Climatology:
    ndays = (end - start).days + 1
    out = cache_dir / f"prcp_median_{start:%m%d}_{ndays}d_1991-2020.npz"
    if out.exists():
        z = np.load(out)
        return Climatology(z["lon"], z["lat"], z["median_in"], "in")

    log(f"Computing 1991-2020 median {ndays}-day precipitation from {start:%b %d} "
        "(CPC Unified, one request per year)...")
    opened: dict = {}
    totals, lat, lon = [], None, None
    for year in CLIM_YEARS:
        s = safe_date(year, start.month, start.day)
        days = [s + dt.timedelta(days=i) for i in range(ndays)]
        parts = []
        for yr in sorted({d.year for d in days}):
            da = _open_precip_year(yr, cache_dir, opened)
            these = [d for d in days if d.year == yr]
            sel = da.sel(time=slice(str(these[0]), str(these[-1]))).load()
            parts.append(np.asarray(sel.values, dtype=np.float32))
            lat, lon = sel["lat"].values, sel["lon"].values
        arr = np.concatenate(parts, axis=0)
        if arr.shape[0] != ndays:
            log(f"  {year}: only {arr.shape[0]} of {ndays} days available; skipped")
            continue
        arr[arr < 0] = np.nan
        totals.append(arr.sum(axis=0))
        log(f"  {year} done")
    if len(totals) < 20:
        raise RuntimeError("Too few years of precipitation data to form a median")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.stack(totals), axis=0) / 25.4  # mm -> inches
    for da in opened.values():
        da.close()
    order = np.argsort(lat)
    lat, med = lat[order], med[order]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, lat=lat, lon=lon, median_in=med.astype(np.float32))
    return Climatology(lon, lat, med, "in")


# --------------------------------------------------------------------------------------
# Natural Earth boundaries
# --------------------------------------------------------------------------------------
_NE: dict = {}


def ne(name: str, category: str) -> gpd.GeoDataFrame:
    key = (name, category)
    if key not in _NE:
        _NE[key] = gpd.read_file(shpreader.natural_earth("50m", category, name))
    return _NE[key]


def usa_geometries():
    """USA land with lakes (for masks) and the edge zone where polygon edges are coast/border."""
    us = ne("admin_0_countries", "cultural")
    us = us[us["ADM0_A3"] == "USA"].geometry.union_all()
    us_nolakes = ne("admin_0_countries_lakes", "cultural")
    us_nolakes = us_nolakes[us_nolakes["ADM0_A3"] == "USA"].geometry.union_all()
    conus_ll = unary_union([p for p in iter_polys(us)
                            if shapely.box(-130, 23, -60, 50).contains(p.representative_point())])
    us_p = gpd.GeoSeries([us, us_nolakes], crs="EPSG:4326").to_crs(PROJ)
    edges = unary_union([us_p.iloc[0].boundary, us_p.iloc[1].boundary])
    edge_zone = edges.buffer(EDGE_PX / PX_PER_M)
    return us_p.iloc[0], edge_zone, conus_ll


# --------------------------------------------------------------------------------------
# GrADS-style lettering
# --------------------------------------------------------------------------------------
class Lettering:
    """Hershey 'simplex roman' stroke text (what GrADS draws), fixed pitch.
    Falls back to a monospaced TrueType font if Hershey-Fonts is not installed."""

    ADVANCE = 1.05  # character pitch / cap height, measured on CPC's maps

    def __init__(self, fig):
        self.fig = fig
        self.cache: dict = {}
        try:
            from HersheyFonts import HersheyFonts

            f = HersheyFonts()
            f.load_default_font("futural")
            f.normalize_rendering(1.0)  # caps span y 0.25..1.0, baseline at 0.25
            self.font = f
        except ImportError:
            self.font = None
            log("Hershey-Fonts not installed; using a TrueType fallback "
                "(pip install Hershey-Fonts for the GrADS look).")

    def _glyph(self, ch: str) -> np.ndarray:
        if ch not in self.cache:
            segs = np.zeros((0, 2, 2))
            if ch.strip():
                raw = list(self.font.lines_for_text(ch))
                if raw:
                    segs = np.array(raw, dtype=float).reshape(-1, 2, 2)
                    segs[..., 1] = (segs[..., 1] - 0.25) / 0.75   # cap height 1, baseline 0
                    segs[..., 0] = segs[..., 0] / 0.75
                    segs[..., 0] -= (segs[..., 0].min() + segs[..., 0].max()) / 2
            self.cache[ch] = segs
        return self.cache[ch]

    def bbox(self, x, y, s, cap, ha="left", va="baseline"):
        width = len(s) * self.ADVANCE * cap
        x0 = {"left": x, "center": x - width / 2, "right": x - width}[ha]
        base = {"baseline": y, "center": y + cap / 2, "top": y + cap}[va]
        return x0, base, width

    def text(self, x, y, s, cap, ha="left", va="baseline", lw_px=1.6, color="k",
             zorder=10):
        """Draw text at base-pixel (x, y). Returns its box (x0, y0, x1, y1), top-left origin."""
        x0, base, width = self.bbox(x, y, s, cap, ha, va)
        if self.font is None:
            self.fig.text(x0 / BASE_W, 1 - base / BASE_H, s, family="DejaVu Sans Mono",
                          fontsize=cap / 0.73 * PT_PER_PX, ha="left", va="baseline",
                          color=color, zorder=zorder)
        else:
            segs = []
            for i, ch in enumerate(s):
                g = self._glyph(ch)
                if not len(g):
                    continue
                cx = x0 + (i + 0.5) * self.ADVANCE * cap
                gx = (cx + g[..., 0] * cap) / BASE_W
                gy = 1 - (base - g[..., 1] * cap) / BASE_H
                segs.append(np.stack([gx, gy], axis=-1))
            if segs:
                lc = LineCollection(np.concatenate(segs), colors=color,
                                    linewidths=lw_px * PT_PER_PX, capstyle="round",
                                    joinstyle="round", transform=self.fig.transFigure,
                                    zorder=zorder)
                self.fig.add_artist(lc)
        return (x0, base - cap, x0 + width, base + 0.25 * cap)


class Placer:
    """Keeps labels from overlapping each other or the text blocks."""

    def __init__(self, blocked=()):
        self.boxes = list(blocked)
        self._zone = None

    def free(self, box, pad=2):
        x0, y0, x1, y1 = box
        if x0 < 2 or x1 > BASE_W - 2 or y0 < 2 or y1 > MAP_H - 2:
            return False
        return all(x1 + pad < b[0] or x0 - pad > b[2] or y1 + pad < b[1] or y0 - pad > b[3]
                   for b in self.boxes)

    def add(self, box):
        self.boxes.append(box)
        self._zone = None

    def zone(self):
        """All placed boxes as one geometry in projected metres (lines are cut around it)."""
        if getattr(self, "_zone", None) is None:
            polys = []
            for x0, y0, x1, y1 in self.boxes:
                if x1 < 0 or x0 > BASE_W or y0 > MAP_H:
                    continue
                pad = 1.5
                gx0, gx1 = XLIM[0] + (x0 - pad) / PX_PER_M, XLIM[0] + (x1 + pad) / PX_PER_M
                gy1, gy0 = YLIM[1] - (y0 - pad) / PX_PER_M, YLIM[1] - (y1 + pad) / PX_PER_M
                polys.append(shapely.box(gx0, gy0, gx1, gy1))
            self._zone = unary_union(polys) if polys else Polygon()
        return self._zone


# --------------------------------------------------------------------------------------
# Lines with labels
# --------------------------------------------------------------------------------------
def labelled_line(lettering, placer, jobs, line: LineString, text: str, cap: float,
                  dashes, lw_px: float, min_px: float, zorder: int):
    """Label a projected line (horizontal text in gaps) and queue it for drawing.
    Lines are drawn only after every label exists, so no line runs through any label."""
    L_px = line.length * PX_PER_M
    if L_px < 6:
        return
    gaps = []
    if L_px >= min_px:
        wanted = 1 if L_px < 320 else 2
        tries = [0.5, 0.35, 0.65, 0.2, 0.8] if wanted == 1 else [1 / 3, 2 / 3, 0.2, 0.5, 0.8]
        for f in tries:
            if len(gaps) >= wanted:
                break
            p = line.interpolate(f, normalized=True)
            px, py = proj_to_px(p.x, p.y)
            x0, base, w = lettering.bbox(float(px), float(py), text, cap, "center", "center")
            box = (x0, base - cap, x0 + w, base)
            if not placer.free(box):
                continue
            placer.add(box)
            lettering.text(float(px), float(py), text, cap, "center", "center",
                           lw_px=1.5, zorder=zorder + 1)
            half = (w / 2 + 2.5) / PX_PER_M
            d = line.length * f
            gaps.append((max(0.0, d - half), min(line.length, d + half)))
    keep, cursor = [], 0.0
    for a, b in sorted(gaps):
        if a > cursor:
            keep.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < line.length:
        keep.append((cursor, line.length))
    for a, b in keep:
        seg = substring(line, a, b)
        if not seg.is_empty:
            jobs.append((seg, dashes, lw_px, zorder))


def draw_line_jobs(ax, jobs, placer):
    zone = placer.zone()
    for seg, dashes, lw_px, zorder in jobs:
        if not zone.is_empty and seg.intersects(zone):
            seg = seg.difference(zone)
            if seg.geom_type == "MultiLineString":
                seg = shapely.line_merge(seg)
        for part in iter_lines(seg):
            if part.length * PX_PER_M < 1.5:
                continue
            xy = np.asarray(part.coords)
            ax.plot(xy[:, 0], xy[:, 1], color="k", lw=lw_px * PT_PER_PX, ls=(0, dashes),
                    transform=PROJ, zorder=zorder, solid_capstyle="butt")


def probability_edges(outlook: Outlook, edge_zone, us_land):
    """Pieces of band edges that are real probability contours (not coast or border)."""
    gdf = outlook.gdf
    pieces = []
    for cat in ("A", "B"):
        sub = gdf[gdf["cat"] == cat]
        for prob in sorted(sub["prob"].unique()):
            if prob_bin(prob) is None:
                continue
            higher = sub[sub["prob"] > prob]
            higher_u = safe_union(higher.geometry) if len(higher) else None
            for geom in sub[sub["prob"] == prob].geometry:
                for poly in iter_polys(geom):
                    rings = [poly.exterior]
                    for hole in poly.interiors:
                        hp = Polygon(hole)
                        if higher_u is not None and higher_u.contains(hp.representative_point()):
                            continue  # exclusive-band file: the next band draws this line
                        rings.append(hole)
                    for ring in rings:
                        line = LineString(ring.coords).difference(edge_zone)
                        merged = shapely.line_merge(line) if not line.is_empty else line
                        for seg in iter_lines(merged):
                            if seg.length * PX_PER_M < 6:
                                continue
                            inside = seg.intersection(us_land).length / seg.length
                            if inside >= 0.8:
                                pieces.append((seg, int(prob)))
    return pieces


def letter_spots(outlook: Outlook, us_land):
    """(letter, x, y) at the strongest part of each A/B area and in near-normal areas."""
    gdf = outlook.gdf
    min_area = 250 / PX_PER_M ** 2
    spots = []
    ab_union = safe_union(gdf[gdf["cat"].isin(["A", "B"])].geometry) \
        if gdf["cat"].isin(["A", "B"]).any() else None
    for cat in ("A", "B"):
        sub = gdf[gdf["cat"] == cat]
        if sub.empty:
            continue
        regions = list(iter_polys(safe_union(sub.geometry)))
        for reg in regions:
            if reg.area < min_area:
                continue
            inside = sub[sub.geometry.representative_point().within(reg.buffer(1))]
            if inside.empty:
                continue
            top = inside[inside["prob"] == inside["prob"].max()]
            best = max((p for g in top.geometry for p in iter_polys(g)), key=lambda p: p.area)
            pt = polylabel(best, tolerance=1 / PX_PER_M)
            spots.append((cat, pt.x, pt.y))
    normal = gdf[gdf["cat"] == "N"]
    if len(normal):
        n_area = safe_union(normal.geometry)
        if ab_union is not None:
            n_area = n_area.difference(ab_union)
        n_min = min_area
    else:  # no explicit near-normal polygons: whatever land is left unshaded
        n_area = us_land.difference(ab_union) if ab_union is not None else us_land
        n_min = 6 * min_area
    for reg in iter_polys(n_area):
        if reg.area >= n_min:
            pt = polylabel(reg, tolerance=1 / PX_PER_M)
            spots.append(("N", pt.x, pt.y))
    return spots


def smooth_and_mask(clim: Climatology, sigma_deg: float, conus_ll) -> Climatology:
    lon, lat, z = clim.lon, clim.lat, np.asarray(clim.values, float)
    res = abs(float(lon[1] - lon[0]))
    sig = max(sigma_deg / res, 0.01)
    m = np.isfinite(z)
    num = gaussian_filter(np.where(m, z, 0.0), sig)
    den = gaussian_filter(m.astype(float), sig)
    with np.errstate(invalid="ignore", divide="ignore"):
        zs = np.where(den > 0.25, num / den, np.nan)
    LON, LAT = np.meshgrid(lon, lat)
    inside = shapely.contains_xy(conus_ll.buffer(0.2), LON, LAT)
    zs[~inside] = np.nan
    return Climatology(lon, lat, zs, clim.units)


def draw_climatology(lettering, placer, jobs, clim: Climatology, var: str):
    z = clim.values
    if not np.isfinite(z).any():
        return
    levels = CLIM_LEVELS[var]
    if levels is None:
        lo, hi = np.nanmin(z), np.nanmax(z)
        levels = list(np.arange(np.ceil(lo / 5) * 5, hi + 0.01, 5))
    gen = contourpy.contour_generator(clim.lon, clim.lat, np.ma.masked_invalid(z),
                                      line_type="Separate")
    for lev in levels:
        text = f"{lev:.0f}" if var == "temp" else f"{lev:g}".lstrip("0")
        for seg in gen.lines(lev):
            if len(seg) < 2:
                continue
            xy = PROJ.transform_points(PC, seg[:, 0], seg[:, 1])[:, :2]
            line = LineString(xy)
            if line.length * PX_PER_M < 15:
                continue
            labelled_line(lettering, placer, jobs, line, text, CLIM_CAP, (6.5, 3.5),
                          lw_px=1.0, min_px=70, zorder=3)


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------
def fmt_valid(start: dt.date, end: dt.date) -> str:
    if start.year != end.year:
        return f"VALID  {start:%b %d}, {start.year} - {end:%b %d}, {end.year}".upper()
    if start.month != end.month:
        return f"VALID  {start:%b %d} - {end:%b %d}, {end.year}".upper()
    return f"VALID  {start:%b %d} - {end:%d}, {end.year}".upper()


def draw_basemap(ax):
    lw = LINE_PX * PT_PER_PX
    box = shapely.box(-180, 10, -30, 90)
    coast = ne("coastline", "physical")
    borders = ne("admin_0_boundary_lines_land", "cultural")
    states = ne("admin_1_states_provinces_lines", "cultural")
    states = states[states["ADM0_A3"].isin(["USA", "CAN"])]
    lakes = ne("lakes", "physical")
    lakes = lakes[lakes.intersects(box)].to_crs(PROJ)
    lakes = lakes[lakes.area * PX_PER_M ** 2 >= 20]
    for layer in (coast, borders, states):
        layer = layer[layer.intersects(box)]
        ax.add_geometries(layer.geometry, crs=PC, facecolor="none", edgecolor="k",
                          linewidth=lw, zorder=4)
    ax.add_geometries(lakes.geometry.boundary, crs=PROJ, facecolor="none", edgecolor="k",
                      linewidth=lw, zorder=4)


_SANS = None


def sans_font() -> str:
    """First available of the Arial-like faces CPC's legend used."""
    global _SANS
    if _SANS is None:
        from matplotlib import font_manager
        for fam in ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"):
            try:
                font_manager.findfont(font_manager.FontProperties(family=fam),
                                      fallback_to_default=False)
                _SANS = fam
                break
            except ValueError:
                continue
        _SANS = _SANS or "DejaVu Sans"
    return _SANS


def draw_legend(fig, var: str):
    w = (BASE_W - 1) / 15
    y0, y1 = 672, 700
    ramp = COLORS[var]
    boxes = list(reversed(ramp["B"])) + ["#ffffff"] + list(ramp["A"])
    for k, c in enumerate(boxes):
        x = 0.5 + k * w
        fig.add_artist(Rectangle((x / BASE_W, 1 - y1 / BASE_H), w / BASE_W, (y1 - y0) / BASE_H,
                                 transform=fig.transFigure, facecolor=c, edgecolor="#808080",
                                 linewidth=1.0 * PT_PER_PX))
    font = dict(family=sans_font(), fontweight="bold")
    # Sizes are fitted to the widths measured on CPC's legend, whatever font is installed.
    labels = [f"{p}%" for p in reversed(LEVELS)] + [f"{p}%" for p in LEVELS]
    xs = [0.5 + i * w for i in range(1, 8)] + [0.5 + i * w for i in range(8, 15)]
    for x, s in zip(xs, labels):
        fit_text(fig, x + 3, 716.5, s, 23.5, color="#333333", **font)
    nx0, nx1 = 0.5 + 7 * w, 0.5 + 8 * w
    for x in (nx0, nx1):
        fig.add_artist(plt.Line2D([x / BASE_W] * 2, [1 - 728 / BASE_H, 1 - 754 / BASE_H],
                                  transform=fig.transFigure, color="#444444",
                                  lw=0.8 * PT_PER_PX, ls=(0, (3, 3))))
    fit_text(fig, (nx0 + nx1) / 2 + 1, 742, "Normal", 32, color="#222222", **font)
    fit_text(fig, 172.5, 743, "Probability of Below", 120, color="#222222", **font)
    fit_text(fig, 552.5, 743, "Probability of Above", 120, color="#222222", **font)


def fit_text(fig, x, y, s, width_px, **kw):
    """Centered text at base px (x, baseline y), font size chosen so it is width_px wide."""
    t = fig.text(x / BASE_W, 1 - y / BASE_H, s, ha="center", va="baseline", fontsize=10, **kw)
    w = t.get_window_extent(fig.canvas.get_renderer()).width
    if w > 0:
        t.set_fontsize(10 * width_px * fig.dpi / 100 / w)
    return t


def render(outlook: Outlook, clim: Climatology | None, out_path: Path, scale: float = 1.0,
           clim_smooth: float = 1.0, credit: str | None = None) -> Path:
    var = outlook.var
    us_land, edge_zone, conus_ll = usa_geometries()

    fig = plt.figure(figsize=(BASE_W / 100, BASE_H / 100), dpi=100 * scale, facecolor="white")
    ax = fig.add_axes([0, (BASE_H - MAP_H) / BASE_H, 1, MAP_H / BASE_H], projection=PROJ)
    ax.set_extent([XLIM[0], XLIM[1], YLIM[0], YLIM[1]], crs=PROJ)
    ax.spines["geo"].set_visible(False)
    ax.set_facecolor("white")
    lettering = Lettering(fig)

    # 1. probability shading, weakest first so stronger bands sit on top
    gdf = outlook.gdf
    for cat in ("A", "B"):
        sub = gdf[gdf["cat"] == cat].sort_values("prob")
        for prob, grp in sub.groupby("prob", sort=True):
            i = prob_bin(prob)
            if i is None:
                continue
            c = COLORS[var][cat][i]
            ax.add_geometries(grp.geometry, crs=PROJ, facecolor=c, edgecolor=c,
                              linewidth=0.3, zorder=1)

    # 2. text blocks (also reserve their space so labels stay clear of them)
    lead_lbl = PERIODS[outlook.period][0]
    left = [f"{lead_lbl} DAY OUTLOOK", f"{VARS[var]} PROBABILITY",
            f"MADE  {outlook.issued.day} {outlook.issued:%b %Y}".upper(),
            fmt_valid(outlook.start, outlook.end)]
    norm = "NORMAL" if var == "temp" else "MEDIAN"
    if clim is not None:
        right = ["DASHED BLACK LINES ARE CLIMATOLOGY",
                 f"({'DEG F' if var == 'temp' else 'INCHES'}) SHADED AREAS ARE FCST",
                 f"VALUES ABOVE (A) OR BELOW (B) {norm}",
                 f"UNSHADED AREAS ARE NEAR-{norm}"]
    else:
        right = ["SHADED AREAS ARE FCST VALUES",
                 f"ABOVE (A) OR BELOW (B) {norm}",
                 f"UNSHADED AREAS ARE NEAR-{norm}"]
    blocked = []
    for i, s in enumerate(left):
        blocked.append(lettering.text(11, 611.3 + i * 13.9, s, 10, lw_px=1.8, zorder=12))
    y_right = 620.5 + (4 - len(right)) * 11.5
    for i, s in enumerate(right):
        blocked.append(lettering.text(399, y_right + i * 11.5, s, 7.6, lw_px=1.5, zorder=12))
    if credit:
        blocked.append(lettering.text(11, 590, credit.upper(), 6.5, lw_px=1.2, zorder=12))
    placer = Placer(blocked)

    # 3. A / B / N letters at each center
    for letter, x, y in letter_spots(outlook, us_land):
        px, py = proj_to_px(x, y)
        box = lettering.text(float(px), float(py), letter, LETTER_CAP, "center", "center",
                             lw_px=2.0, zorder=8)
        placer.add(box)

    # 4. dotted probability contours with labels
    jobs: list = []
    pieces = probability_edges(outlook, edge_zone, us_land)
    pieces.sort(key=lambda t: -t[0].length)  # long lines get first pick of label spots
    for line, prob in pieces:
        labelled_line(lettering, placer, jobs, line, str(prob), PROB_CAP, (1, 1.8),
                      lw_px=1.15, min_px=45, zorder=5)

    # 5. dashed climatology (CONUS only)
    if clim is not None:
        draw_climatology(lettering, placer, jobs,
                         smooth_and_mask(clim, clim_smooth, conus_ll), var)
    draw_line_jobs(ax, jobs, placer)

    # 6. boundaries on top, then the legend strip
    draw_basemap(ax)
    draw_legend(fig, var)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100 * scale, facecolor="white")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Redraw CPC 6-10/8-14 day outlooks in the pre-2017 CPC style.")
    ap.add_argument("--period", nargs="+", choices=list(PERIODS), default=["610"],
                    help="610 and/or 814 (default 610)")
    ap.add_argument("--var", nargs="+", choices=list(VARS), default=["temp"],
                    help="temp and/or prcp (default temp)")
    ap.add_argument("--date", help="issue date YYYYMMDD (default: latest)")
    ap.add_argument("--shapefile", help="use a local CPC shapefile/zip instead of downloading "
                    "(only with a single --period/--var)")
    ap.add_argument("--out", help="output PNG path, or a directory for several maps "
                    "(default: runs/cpc_outlooks next to this script)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="pixel scale; 1 = CPC's 719x760, 2 = 1438x1520 (default 1)")
    ap.add_argument("--no-clim", action="store_true", help="skip the dashed climatology")
    ap.add_argument("--clim-smooth", type=float, default=1.0,
                    help="Gaussian smoothing of the climatology, degrees (default 1.0)")
    ap.add_argument("--credit", default="DATA: NOAA CPC",
                    help="small credit line above the title block ('' to hide)")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE),
                    help=f"download/cache folder (default {DEFAULT_CACHE})")
    ap.add_argument("--keep-raw", action="store_true",
                    help="keep NCEI's 1.2 GB raw normals file after building the cache")
    args = ap.parse_args(argv)

    combos = [(p, v) for p in args.period for v in args.var]
    if args.shapefile and len(combos) > 1:
        ap.error("--shapefile works with a single --period and --var")
    cache = Path(args.cache_dir).expanduser()
    cache.mkdir(parents=True, exist_ok=True)

    written = []
    for period, var in combos:
        outlook = load_outlook(period, var, args.date, args.shapefile, cache)
        clim = None
        if not args.no_clim:
            try:
                clim = (temp_climatology(outlook.start, outlook.end, cache, args.keep_raw)
                        if var == "temp" else
                        precip_climatology(outlook.start, outlook.end, cache))
            except Exception as e:  # noqa: BLE001
                log(f"WARNING: climatology unavailable ({e}); drawing without dashed lines.")
        name = f"cpc_{period}{var}_{outlook.issued:%Y%m%d}.png"
        if args.out and (len(combos) == 1 and not Path(args.out).is_dir()) \
                and Path(args.out).suffix:
            out = Path(args.out)
        else:
            out = (Path(args.out) if args.out else RUNS_DIR) / name
        render(outlook, clim, out, scale=args.scale, clim_smooth=args.clim_smooth,
               credit=args.credit or None)
        log(f"Wrote {out}")
        written.append(out)
    return written


if __name__ == "__main__":
    main()
