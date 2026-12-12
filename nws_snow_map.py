#!/usr/bin/env python3
"""
nws_snow_map.py
===============

Redraw the official NWS snowfall forecast for the Baltimore/Washington office (LWX)
in the 2017-2019 LWX winter-page style:

  * stepped colorbar on the left whose range follows the map (0.1 ... 2.0 / 8.0 / 18.0 ...)
  * blue -> yellow -> orange shading, black state/CWA lines, gray counties, red roads
  * interstate shields and 24 city labels ("Baltimore / 8-12\"") in white with a black outline
  * NOAA / NWS footer (logos are read from ./assets if you put them there)

Products
--------
expected   Official NWS (NDFD) snowfall: the 6-hour SnowAmt grids summed over the window.
low        Low End Amount  - 10th percentile, "9 in 10 chance of higher snowfall".
high       High End Amount - 90th percentile, "1 in 10 chance of higher snowfall".

Data
----
Live      https://tgftp.nws.noaa.gov/SL.us008001/ST.opnl/.../ds.snow.bin           (expected)
          https://tgftp.nws.noaa.gov/SL.us008001/ST.expr/.../ds.snow{24,48,72}e{10,90}.bin
Archive   https://noaa-ndfd-pds.s3.amazonaws.com/wmo/{snow,snow72e10,...}/YYYY/MM/DD/  (2020 on)
Older     Order NDFD GRIB2 from NCEI and pass the files with --grib / --grib-low / --grib-high.

Usage
-----
  python nws_snow_map.py                         # live expected snowfall, 2018 style
  python nws_snow_map.py --product all           # expected + low end + high end
  python nws_snow_map.py --style 2019            # full-frame shading, light-blue water
  python nws_snow_map.py --date 2022-01-03T00    # archived issuance (UTC), 2020 onward
  python nws_snow_map.py --hours 48              # 48-hour window instead of 72
  python nws_snow_map.py --start 2022-01-03T06 --end 2022-01-04T00   # custom storm window (UTC)
  python nws_snow_map.py --grib YSUZ98_KWBN_201703130000   # a GRIB2 file you already have
  python nws_snow_map.py --labels value          # 4" instead of 4-6"
  python nws_snow_map.py --title "Most Likely Snowfall"
  python nws_snow_map.py --exclude cecil garrett # forecast area without Cecil / Garrett counties

Requirements: numpy matplotlib cartopy geopandas shapely rasterio pyproj (tzdata on Windows).
Roads are the Interstates from Census TIGER primary roads (one-time 38 MB download);
counties, shoreline and the forecast area come from the NWS county shapefile (19 MB).
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import itertools
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

import cartopy.crs as ccrs  # noqa: E402
from cartopy.mpl.path import shapely_to_path  # noqa: E402
import geopandas as gpd  # noqa: E402
import pyproj  # noqa: E402
import rasterio  # noqa: E402
from rasterio.windows import Window  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from cpc_outlook_map import SSL_CONTEXT, download, log  # noqa: E402

# --------------------------------------------------------------------------------------
# Data locations
# --------------------------------------------------------------------------------------
TGFTP = "https://tgftp.nws.noaa.gov/SL.us008001/{status}/DF.gr2/DC.ndfd/AR.conus/VP.001-003/ds.{name}.bin"
S3 = "https://noaa-ndfd-pds.s3.amazonaws.com"
ARCHIVE_START = dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)
# NWS county shapefile: detailed shoreline, and a CWA column for the forecast area.
NWS_COUNTIES = "https://www.weather.gov/source/gis/Shapefiles/County/c_16ap26.zip"
# Limited-access highways; the LWX graphics drew only the Interstates (RTTYP "I").
TIGER_ROADS = "https://www2.census.gov/geo/tiger/TIGER2023/PRIMARYROADS/tl_2023_us_primaryroads.zip"
DEFAULT_CACHE = Path.home() / ".cache" / "nws_snow_map"
ASSETS = Path(__file__).resolve().parent / "assets"
RUNS_DIR = Path(__file__).resolve().parent / "runs" / "nws_snow_maps"  # default output folder
LIVE_MAX_AGE = 15 * 60  # seconds
EASTERN = ZoneInfo("America/New_York")
M_TO_IN = 39.3700787
UTC = dt.timezone.utc

# --------------------------------------------------------------------------------------
# Frame. Fitted to LWX's graphics: plain Mercator, 200.49 px per degree of longitude.
# A base pixel (origin top-left) maps to lon / Mercator-degrees linearly.
# --------------------------------------------------------------------------------------
PX_PER_DEG = 200.49244951
X0_2018 = 16169.62856843      # px = PX_PER_DEG * lon + X0
Y0_2018 = 8794.60452367       # py = Y0 - PX_PER_DEG' * mercator_degrees(lat)
PY_PER_DEG = 200.76934408

STYLES = {
    "2018": dict(
        size=(1066, 788), map=(125, 74, 965, 662), shift=(-1.0, 3.0), bar=(32, 70, 53, 654),
        title_y=29.0, subtitle_y=52.5, water=None,
        logos=[("noaa.png", (63, 680, 147, 765)), ("nws.png", (151, 681, 236, 764))],
        nws=(267, 715), office=(265, 734.0), issued=(267, 755.5),
        rules=[(268, 700, 739.0), (740, 1030, 739.0)],  # two rules with a gap, as in 2017-18
        follow=(762, 728, 14.94), icons=[("facebook.png", (902, 692, 937, 728)),
                                        ("twitter.png", (940, 694, 980, 728))],
        url=(761, 755.5), tz_in_valid=False,
    ),
    "2019": dict(
        size=(1001, 795), map=(126, 75, 975, 668), shift=(0.0, 0.0), bar=(30, 71, 50, 660),
        title_y=29.5, subtitle_y=52.0, water="#96daef",
        logos=[("noaa.png", (50, 686, 134, 771)), ("nws.png", (138, 687, 223, 770))],
        nws=(250, 721), office=(249, 741), issued=(250, 762.5),
        rules=[(251, 690, 746.0), (680, 964, 746.0)],
        follow=(697, 734, 15.0), icons=[("facebook.png", (837, 699, 873, 735)),
                                        ("twitter.png", (876, 701, 916, 735)),
                                        ("youtube.png", (918, 700, 954, 734))],
        url=(696, 761.5), tz_in_valid=True,
    ),
}

# Shading. Bin i covers BOUNDS[i] .. BOUNDS[i+1]; colors sampled from the LWX legends.
# 24" and up: the standard NWS snowfall color table.
BOUNDS = [0.0, 0.1, 1, 2, 3, 4, 6, 8, 12, 18, 24, 30, 36, 48, 60, 72, 96]
COLORS = ["#ffffff", "#bfd5e3", "#6dabda", "#3481b9", "#0b5199", "#052792",
          "#fcfe9b", "#fac402", "#ff8601", "#dd1204",
          "#9e0000", "#690000", "#360000", "#ccccff", "#9f8cd8", "#7c52a5"]
OVER_COLOR = "#561c72"  # 96"+
EXCLUDABLE = {"cecil": ("MD", "Cecil"), "garrett": ("MD", "Garrett")}
ROAD_RED = "#d01c24"   # drawn at alpha 0.85, so roads darken to maroon over navy
COUNTY_GRAY = "black"  # hairline: reads gray on white, dark over shading

CITIES = {  # name: (lon, lat)
    "Cumberland": (-78.7625, 39.6529), "Hagerstown": (-77.7200, 39.6418),
    "Westminster": (-76.9958, 39.5754), "Bel Air": (-76.3483, 39.5359),
    "Keyser": (-78.9739, 39.4409), "Martinsburg": (-77.9639, 39.4562),
    "Frederick": (-77.4105, 39.4143), "Baltimore": (-76.6122, 39.2904),
    "Winchester": (-78.1633, 39.1857), "Leesburg": (-77.5636, 39.1157),
    "Moorefield": (-78.9689, 39.0626), "Washington": (-77.0369, 38.9072),
    "Annapolis": (-76.4922, 38.9784), "Franklin": (-79.3317, 38.6429),
    "Luray": (-78.4594, 38.6654), "Warrenton": (-77.7953, 38.7135),
    "Monterey": (-79.5806, 38.4121), "Harrisonburg": (-78.8689, 38.4496),
    "Culpeper": (-77.9967, 38.4730), "La Plata": (-76.9753, 38.5293),
    "Staunton": (-79.0717, 38.1496), "Fredericksburg": (-77.4605, 38.3032),
    "Lexington Park": (-76.4535, 38.2668), "Charlottesville": (-78.4767, 38.0293),
}
# sign centres, matched to the signs on the 2018 reference maps
SHIELDS = [("68", -79.280, 39.699), ("83", -76.654, 39.718), ("95", -75.996, 39.609),
           ("70", -77.166, 39.369), ("66", -78.036, 38.899), ("81", -78.719, 38.608),
           ("95", -77.445, 37.996), ("64", -78.056, 37.907)]

TITLES = {
    "expected": "Expected Snowfall - Official NWS Forecast",
    "low": "Low End Amount - 9 in 10 Chance (90%) Of Higher Snowfall",
    "high": "High End Amount - 1 in 10 Chance (10%) Of Higher Snowfall",
}
PCT_SUFFIX = {"low": "e10", "high": "e90"}  # 10th percentile = low end, 90th = high end

PC = ccrs.PlateCarree()
MERC = ccrs.Mercator()
PT = 0.72  # points per base pixel at 100 dpi


# --------------------------------------------------------------------------------------
# Geometry of the frame
# --------------------------------------------------------------------------------------
def merc_deg(lat):
    return np.degrees(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))


def inv_merc_deg(y):
    return np.degrees(2 * np.arctan(np.exp(np.radians(y))) - np.pi / 2)


def frame_extent(style: dict):
    """lon0, lon1, lat0, lat1 of the map box for a style.

    The 2018 frame is fitted directly (px = PX_PER_DEG * lon + X0). The 2019 frame shows
    the same area in a slightly larger box, nudged by its own `shift` (in its pixels)."""
    x0, y0, x1, y1 = STYLES["2018"]["map"]
    dx, dy = STYLES["2018"]["shift"]
    lon = [(x - X0_2018 - dx) / PX_PER_DEG for x in (x0, x1)]
    my = [(y - Y0_2018 - dy) / -PY_PER_DEG for y in (y1, y0)]  # mercator degrees
    if style is not STYLES["2018"]:
        sx0, sy0, sx1, sy1 = style["map"]
        sdx, sdy = style["shift"]
        kx = (lon[1] - lon[0]) / (sx1 - sx0)
        ky = (my[1] - my[0]) / (sy1 - sy0)
        lon = [v - sdx * kx for v in lon]
        my = [v + sdy * ky for v in my]
    return lon[0], lon[1], float(inv_merc_deg(my[0])), float(inv_merc_deg(my[1]))


# --------------------------------------------------------------------------------------
# Grids
# --------------------------------------------------------------------------------------
@dataclass
class Grid:
    """A snowfall field (inches) on the NDFD Lambert grid, cut to the map area."""
    data: np.ndarray            # 2-D, NaN where NDFD has no data (water)
    x: np.ndarray               # 1-D projected cell-centre coordinates
    y: np.ndarray
    crs: pyproj.CRS
    start: dt.datetime          # UTC
    end: dt.datetime
    issued: dt.datetime
    source: str = ""


@dataclass
class Bands:
    """All messages read from one GRIB2 file (already windowed)."""
    element: str
    issued: dt.datetime
    periods: list = field(default_factory=list)   # (start, end, inches array)
    x: np.ndarray = None
    y: np.ndarray = None
    crs: pyproj.CRS = None


def read_grib(path: Path, extent, want: str | None = None) -> Bands:
    """Read SnowAmt / SnowNNeXX messages from an NDFD GRIB2 file with GDAL."""
    with rasterio.open(path) as ds:
        crs = pyproj.CRS.from_wkt(ds.crs.to_wkt())
        # window covering the extent (plus a margin)
        lon0, lon1, lat0, lat1 = extent
        lons = np.r_[np.linspace(lon0, lon1, 20), np.full(20, lon1),
                     np.linspace(lon1, lon0, 20), np.full(20, lon0)]
        lats = np.r_[np.full(20, lat0), np.linspace(lat0, lat1, 20),
                     np.full(20, lat1), np.linspace(lat1, lat0, 20)]
        fx, fy = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform(lons, lats)
        inv = ~ds.transform
        cols, rows = inv * (np.asarray(fx), np.asarray(fy))
        m = 6
        c0, c1 = max(int(np.floor(cols.min())) - m, 0), min(int(np.ceil(cols.max())) + m, ds.width)
        r0, r1 = max(int(np.floor(rows.min())) - m, 0), min(int(np.ceil(rows.max())) + m, ds.height)
        win = Window(c0, r0, c1 - c0, r1 - r0)
        t = ds.transform
        x = t.c + t.a * (np.arange(c0, c1) + 0.5)
        y = t.f + t.e * (np.arange(r0, r1) + 0.5)

        out = None
        for b in range(1, ds.count + 1):
            tags = ds.tags(b)
            elem = tags.get("GRIB_ELEMENT", "")
            if not elem.lower().startswith("snow"):
                continue
            if want and elem.lower() != want.lower():
                continue
            if out is None:
                out = Bands(element=elem,
                            issued=dt.datetime.fromtimestamp(int(tags["GRIB_REF_TIME"]), UTC),
                            x=x, y=y, crs=crs)
            elif elem != out.element:
                continue
            end = dt.datetime.fromtimestamp(int(tags["GRIB_VALID_TIME"]), UTC)
            arr = ds.read(b, window=win, masked=True).astype("float64").filled(np.nan)
            arr[arr > 9000] = np.nan
            unit = tags.get("GRIB_UNIT", "[m]")
            arr *= M_TO_IN if "m]" in unit and "mm" not in unit else 1.0
            out.periods.append([None, end, arr])
    if out is None:
        raise RuntimeError(f"No snow messages{' ' + want if want else ''} in {path}")
    out.periods.sort(key=lambda p: p[1])
    hrs = re.match(r"snow(\d+)e\d+", out.element, re.I)
    if hrs:  # percentile: one total over the stated number of hours
        for p in out.periods:
            p[0] = p[1] - dt.timedelta(hours=int(hrs.group(1)))
    else:    # 6-hour SnowAmt periods; the first starts at the issuance hour
        prev = None
        for p in out.periods:
            p[0] = prev if prev is not None else p[1] - dt.timedelta(hours=6)
            prev = p[1]
    out.periods = [tuple(p) for p in out.periods]
    return out


def live_file(name: str, cache: Path, refresh: bool) -> Path:
    status = "ST.expr" if re.search(r"e\d\d$", name) else "ST.opnl"
    dest = cache / "live" / f"ds.{name}.bin"
    stale = (not dest.exists()) or (time.time() - dest.stat().st_mtime > LIVE_MAX_AGE)
    return download(TGFTP.format(status=status, name=name), dest, force=refresh or stale)


def s3_list(prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        url = f"{S3}/?list-type=2&prefix={prefix}" + (f"&continuation-token={token}" if token else "")
        req = urllib.request.Request(url, headers={"User-Agent": "nws-snow-map/1.0"})
        with urllib.request.urlopen(req, timeout=60, context=SSL_CONTEXT) as r:
            root = ET.fromstring(r.read())
        ns = {"s": root.tag.split("}")[0].strip("{")}
        keys += [k.text for k in root.findall("s:Contents/s:Key", ns)]
        if root.findtext("s:IsTruncated", namespaces=ns) != "true":
            return keys
        token = urllib.request.quote(root.findtext("s:NextContinuationToken", namespaces=ns))


def archive_file(name: str, when: dt.datetime, cache: Path) -> Path:
    """Newest CONUS (…UZ98) file of NDFD element `name` issued at or before `when`."""
    if when < ARCHIVE_START:
        raise RuntimeError(
            f"The AWS NDFD archive starts in 2020; {when:%Y-%m-%d} is earlier. Order NDFD "
            "GRIB2 from NCEI (https://www.ncei.noaa.gov/products/weather-climate-models/"
            "national-digital-forecast-database) and pass it with --grib/--grib-low/--grib-high.")
    best = None
    for day in (when - dt.timedelta(days=1), when):
        for key in s3_list(f"wmo/{name}/{day:%Y/%m/%d}/"):
            base = key.rsplit("/", 1)[-1]
            m = re.match(r"([A-Z]{4}\d\d)_KWBN_(\d{12})$", base)
            if not m or not m.group(1).endswith("UZ98"):
                continue
            if name == "snow" and m.group(1) != "YSUZ98":
                continue
            stamp = dt.datetime.strptime(m.group(2), "%Y%m%d%H%M").replace(tzinfo=UTC)
            if stamp <= when and (best is None or stamp > best[0]):
                best = (stamp, key)
    if best is None:
        raise RuntimeError(f"No archived {name} file found at or before {when:%Y-%m-%d %H:%MZ}")
    return download(f"{S3}/{best[1]}", cache / "archive" / name / best[1].rsplit("/", 1)[-1])


def get_bands(name: str, args, cache: Path, extent, local: str | None) -> Bands:
    if local:
        path = Path(local)
    elif args.date:
        path = archive_file(name, args.date, cache)
    else:
        path = live_file(name, cache, args.refresh)
    want = None if name == "snow" else name
    try:
        return read_grib(path, extent, want="SnowAmt" if name == "snow" else want)
    except RuntimeError:
        if local:  # a user file may label the element differently; take any snow field
            return read_grib(path, extent)
        raise


def snap(t: dt.datetime, hours=6, up=False) -> dt.datetime:
    base = t.replace(minute=0, second=0, microsecond=0)
    h = (base.hour // hours) * hours
    out = base.replace(hour=h)
    if up and out < t:
        out += dt.timedelta(hours=hours)
    return out


def expected_grid(bands: Bands, window) -> Grid:
    s, e = window
    use = [p for p in bands.periods if p[0] >= s - dt.timedelta(minutes=1)
           and p[1] <= e + dt.timedelta(minutes=1)]
    if not use:
        span = f"{bands.periods[0][0]:%Y-%m-%d %HZ} - {bands.periods[-1][1]:%Y-%m-%d %HZ}"
        raise RuntimeError(f"No 6-hour snow periods inside {s:%Y-%m-%d %HZ} - {e:%Y-%m-%d %HZ} "
                           f"(the file covers {span})")
    total = np.zeros_like(use[0][2])
    nan = np.zeros(total.shape, bool)
    for _, _, a in use:
        nan |= np.isnan(a)
        total += np.nan_to_num(a)
    total[nan] = np.nan
    return Grid(total, bands.x, bands.y, bands.crs, use[0][0], use[-1][1], bands.issued)


def percentile_grid(bands: Bands) -> Grid:
    s, e, a = bands.periods[0]
    return Grid(a, bands.x, bands.y, bands.crs, s, e, bands.issued)


# --------------------------------------------------------------------------------------
# GIS layers
# --------------------------------------------------------------------------------------
@dataclass
class Layers:
    cwa: object
    counties: list
    coast: list          # thin lines: state outlines incl. shorelines
    borders: object      # thick lines: shared state borders
    roads: list
    land: list           # one land polygon per state (water = everything else)


def load_interstates(gis: Path, bbox) -> gpd.GeoDataFrame:
    """Interstates (TIGER primary roads, RTTYP "I") in bbox, cached as a small GeoJSON."""
    small = gis / "lwx_interstates_{:.2f}_{:.2f}_{:.2f}_{:.2f}.geojson".format(*bbox)
    if small.exists():
        return gpd.read_file(small)
    big = download(TIGER_ROADS, gis / "tl_2023_us_primaryroads.zip")
    roads = gpd.read_file(f"zip://{big}", bbox=bbox).to_crs(4326)
    roads = roads[roads["RTTYP"] == "I"][["FULLNAME", "geometry"]]
    roads.to_file(small, driver="GeoJSON")
    return roads


def load_layers(cache: Path, extent, exclude=()) -> Layers:
    """Basemap from the NWS county shapefile. exclude: keys of EXCLUDABLE left out of the CWA."""
    gis = cache / "gis"
    lon0, lon1, lat0, lat1 = extent
    bbox = (lon0 - 0.5, lat0 - 0.5, lon1 + 0.5, lat1 + 0.5)
    frame = box(*bbox)

    cz = download(NWS_COUNTIES, gis / Path(NWS_COUNTIES).name)
    counties = gpd.read_file(f"zip://{cz}", bbox=bbox).to_crs(4326)
    counties["geometry"] = counties.geometry.make_valid().intersection(frame)

    in_cwa = counties["CWA"] == "LWX"
    for key in exclude:
        st_, name = EXCLUDABLE[key]
        in_cwa &= ~((counties["STATE"] == st_) & (counties["COUNTYNAME"] == name))
    # tiny buffer closes slivers between neighbouring county polygons
    cwa_geom = unary_union(list(counties.geometry[in_cwa])).buffer(1e-5).buffer(-1e-5)

    # States are kept separate: dissolving 400k shoreline vertices into one land polygon
    # takes minutes. Shared borders are the exact common edges of neighbouring states.
    states = [unary_union(list(g.geometry)) for _, g in counties.groupby("STATE")]
    borders = unary_union([a.boundary.intersection(b.boundary)
                           for a, b in itertools.combinations(states, 2) if a.intersects(b)])

    roads = load_interstates(gis, bbox)
    return Layers(cwa_geom, [g.boundary for g in counties.geometry],
                  [g.boundary for g in states], borders, list(roads.geometry), states)


# --------------------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------------------
class Canvas:
    """Figure laid out in the reference graphic's pixels (origin top-left)."""

    def __init__(self, style: dict):
        self.style = style
        self.W, self.H = style["size"]
        self.fig = plt.figure(figsize=(self.W / 100, self.H / 100), dpi=100)

    def fx(self, x):
        return x / self.W

    def fy(self, y):
        return 1 - y / self.H

    def text(self, x, y, s, **kw):
        kw.setdefault("va", "baseline")
        kw.setdefault("color", "black")
        return self.fig.text(self.fx(x), self.fy(y), s, **kw)

    def line(self, x0, y0, x1, y1, lw_px=1.0, color="black"):
        self.fig.add_artist(plt.Line2D([self.fx(x0), self.fx(x1)], [self.fy(y0), self.fy(y1)],
                                       transform=self.fig.transFigure, color=color,
                                       lw=lw_px * PT, solid_capstyle="butt"))

    def rect(self, x0, y0, x1, y1, **kw):
        self.fig.add_artist(Rectangle((self.fx(x0), self.fy(y1)), (x1 - x0) / self.W,
                                      (y1 - y0) / self.H, transform=self.fig.transFigure, **kw))

    def image(self, path: Path, x0, y0, x1, y1) -> bool:
        if not path.exists():
            return False
        try:
            img = load_logo(path)
        except Exception:  # noqa: BLE001  e.g. an SVG saved with a .png name
            if path.name not in _MISSING_NOTED:
                kind = "an SVG" if path.read_bytes()[:256].lstrip().startswith((b"<svg", b"<?xml")) else "not a PNG"
                log(f"Note: {path} is {kind}, not a PNG image - leaving that footer space blank.")
                _MISSING_NOTED.add(path.name)
            return True  # reported here, not as missing
        ax = self.fig.add_axes([self.fx(x0), self.fy(y1), (x1 - x0) / self.W, (y1 - y0) / self.H])
        ax.imshow(img, interpolation="antialiased")
        ax.set_aspect("equal", anchor="C")
        ax.axis("off")
        return True


_MISSING_NOTED = set()


def load_logo(path: Path, max_px: int = 600) -> np.ndarray:
    """RGBA logo with its empty margin trimmed, so every logo fills its footer slot.

    A plain white or "fake transparent" checkerboard background that touches the image
    edge is made transparent first; transparent padding is then cropped away.
    """
    from PIL import Image, ImageDraw

    im = Image.open(path).convert("RGBA")
    im.thumbnail((max_px, max_px), Image.LANCZOS)
    a = np.asarray(im).astype(np.int16)
    rgb, alpha = a[..., :3], a[..., 3]
    # background candidates: opaque, light and gray (white, or the gray squares of a checkerboard)
    cand = (alpha > 200) & (rgb.min(2) > 185) & (rgb.max(2) - rgb.min(2) < 20)
    mask = Image.fromarray(np.where(cand, 255, 0).astype(np.uint8)).copy()  # writable
    h, w = cand.shape
    border = ([(x, 0) for x in range(w)] + [(x, h - 1) for x in range(w)]
              + [(0, y) for y in range(h)] + [(w - 1, y) for y in range(h)])
    for xy in border:  # fill each edge-connected background region once
        if mask.getpixel(xy) == 255:
            ImageDraw.floodfill(mask, xy, 128)
    bg = np.asarray(mask) == 128
    out = np.asarray(im).copy()
    if (~bg).mean() > 0.005:  # never erase a logo that is all light colors
        out[bg, 3] = 0
    ys, xs = np.nonzero(out[..., 3] > 8)
    if ys.size:
        out = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return out


def shield_path() -> MPath:
    """Interstate shield outline in points, centred on (0, 0): 20 x 19.5 pt (28 x 27 px)."""
    w, h = 10.1, 9.7
    top = [(-1.0, 0.80), (-0.93, 0.97), (-0.80, 1.0), (-0.45, 0.97), (-0.15, 0.94), (0.0, 0.91),
           (0.15, 0.94), (0.45, 0.97), (0.80, 1.0), (0.93, 0.97), (1.0, 0.80)]
    right = [(1.0, 0.80 - 0.9 * s) for s in np.linspace(0, 1, 6)[1:]]
    arc = [(np.cos(t), -0.10 - 0.90 * np.sin(t)) for t in np.linspace(0, np.pi, 31)[1:-1]]
    left = [(-x, y) for x, y in reversed(right)]
    pts = top + right + arc + left
    verts = [(x * w, y * h) for x, y in pts] + [(pts[0][0] * w, pts[0][1] * h)]
    codes = [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 2) + [MPath.CLOSEPOLY]
    return MPath(verts, codes)


# --- interstate signs from SVG files (assets/I-<route>.svg) ---------------------------
SHIELD_PT = 20.2  # sign width on the map, points (28 px, as on the reference maps)
_SVG = "{http://www.w3.org/2000/svg}"
_XLINK = "{http://www.w3.org/1999/xlink}href"
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_TOK = re.compile(r"[MmLlHhVvCcSsQqTtZzAa]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _svg_transform(text: str | None) -> np.ndarray:
    m = np.eye(3)
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", text or ""):
        v = [float(t) for t in _NUM.findall(args)]
        if name == "matrix":
            t = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == "translate":
            t = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0], [0, 0, 1]])
        elif name == "scale":
            t = np.diag([v[0], v[1] if len(v) > 1 else v[0], 1.0])
        else:
            raise ValueError(f"unsupported SVG transform {name!r}")
        m = m @ t
    return m


def _svg_path(d: str) -> MPath:
    """SVG path data (M L H V C S Q T Z, absolute and relative) -> matplotlib Path."""
    toks, i = _TOK.findall(d), 0
    verts, codes = [], []
    cur = start = np.zeros(2)
    ctrl, prev, cmd = None, "", None

    def pt(base):
        nonlocal i
        i += 2
        return base + (float(toks[i - 2]), float(toks[i - 1]))

    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]
            i += 1
        c, base = cmd.upper(), (cur if cmd.islower() else np.zeros(2))
        if c == "Z":
            verts.append(start)
            codes.append(MPath.CLOSEPOLY)
            cur, prev = start, "Z"
            continue
        if c == "M":
            cur = start = pt(base)
            verts.append(cur)
            codes.append(MPath.MOVETO)
            cmd = "l" if cmd.islower() else "L"  # further pairs are line-tos
        elif c in "LHV":
            if c == "L":
                cur = pt(base)
            else:
                v = float(toks[i])
                i += 1
                k = 0 if c == "H" else 1
                cur = cur.copy()
                cur[k] = v + (base[k] if cmd.islower() else 0)
            verts.append(cur)
            codes.append(MPath.LINETO)
        elif c in "CS":
            c1 = pt(base) if c == "C" else (2 * cur - ctrl if prev in "CS" else cur)
            c2, end = pt(base), pt(base)
            verts += [c1, c2, end]
            codes += [MPath.CURVE4] * 3
            ctrl, cur = c2, end
        elif c in "QT":
            q = pt(base) if c == "Q" else (2 * cur - ctrl if prev in "QT" else cur)
            end = pt(base)
            verts += [q, end]
            codes += [MPath.CURVE3] * 2
            ctrl, cur = q, end
        else:
            raise ValueError(f"unsupported SVG path command {cmd!r}")
        prev = c
    return MPath(np.array(verts, float), codes)


def _svg_style(el, inherited: dict) -> dict:
    st = dict(inherited)
    for k in ("fill", "stroke", "stroke-width", "font-size"):
        if el.get(k) is not None:
            st[k] = el.get(k)
    for item in (el.get("style") or "").split(";"):  # style wins over attributes
        if ":" in item:
            k, v = item.split(":", 1)
            st[k.strip()] = v.strip()
    return st


@functools.lru_cache(maxsize=None)
def load_svg(path: Path):
    """(parts, viewBox) for a flat SVG: parts are (Path in SVG units, style dict), in paint order."""
    root = ET.parse(path).getroot()
    ids = {el.get("id"): el for el in root.iter() if el.get("id")}
    vb = [float(v) for v in _NUM.findall(root.get("viewBox") or
                                          f"0 0 {root.get('width')} {root.get('height')}")]
    parts = []

    def walk(el, m, st):
        if not el.tag.startswith(_SVG):  # Inkscape / metadata namespaces
            return
        tag = el.tag[len(_SVG):]
        if tag in ("defs", "metadata", "title", "desc"):
            return
        m = m @ _svg_transform(el.get("transform"))
        st = _svg_style(el, st)
        if tag == "path" and el.get("d"):
            p = _svg_path(el.get("d"))
            v = (np.c_[p.vertices, np.ones(len(p.vertices))] @ m.T)[:, :2]
            parts.append((MPath(v, p.codes), st))
        elif tag == "use":
            ref = ids.get((el.get(_XLINK) or el.get("href") or "").lstrip("#"))
            if ref is not None:
                shift = _svg_transform(f"translate({el.get('x', 0)},{el.get('y', 0)})")
                walk(ref, m @ shift, st)
        elif tag in ("svg", "g"):
            for ch in el:
                walk(ch, m, st)

    walk(root, np.eye(3), {"fill": "black"})
    return parts, vb


def _font_size(st: dict) -> float:
    return float(_NUM.findall(st.get("font-size", "0"))[0]) if _NUM.findall(st.get("font-size", "0")) else 0.0


@functools.lru_cache(maxsize=None)
def shield_parts(route: str):
    """SVG parts for this route: assets/I-<route>.svg, or another sign with the number
    replaced (the route's own SVG is missing), or None (no SVG signs at all)."""
    own = ASSETS / f"I-{route}.svg"
    if own.exists():
        return load_svg(own)
    templates = sorted(ASSETS.glob("I-*.svg"))
    if not templates:
        return None
    parts, vb = load_svg(templates[0])
    sizes = [_font_size(st) for _, st in parts]
    big = max(sizes)
    if big == 0:  # numerals not marked as text: cannot swap them
        return None
    k_num = sizes.index(big)
    num_path, number_st = parts[k_num]
    num_box = num_path.get_extents()
    tp = TextPath((0, 0), route, size=100, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    tb = tp.get_extents()
    v = tp.vertices.copy()  # fit the number into the template numeral's box (SVG y points down)
    v[:, 0] = num_box.x0 + (v[:, 0] - tb.x0) * num_box.width / tb.width
    v[:, 1] = num_box.y1 - (v[:, 1] - tb.y0) * num_box.height / tb.height
    kept = [part for k, part in enumerate(parts) if k != k_num]
    return kept + [(MPath(v, tp.codes), number_st)], vb


def draw_shield(ax, fig, lon, lat, route, z=8):
    x, y = ax.projection.transform_point(lon, lat, PC)
    trans = (mtransforms.Affine2D().scale(1 / 72) + fig.dpi_scale_trans
             + mtransforms.ScaledTranslation(x, y, ax.transData))
    svg = shield_parts(route)
    if svg is not None:
        parts, (vx, vy, vw, vh) = svg
        s = SHIELD_PT / vw
        to_pt = mtransforms.Affine2D().translate(-(vx + vw / 2), -(vy + vh / 2)).scale(s, -s)
        for k, (path, st) in enumerate(parts):
            fc, ec = st.get("fill", "black"), st.get("stroke", "none")
            lw = max(float(_NUM.findall(st.get("stroke-width", "1"))[0]) * s, 0.15) if ec != "none" else 0
            ax.add_patch(PathPatch(path, transform=to_pt + trans, facecolor=fc, edgecolor=ec,
                                   lw=lw, zorder=z + 0.01 * k, clip_on=False))
        return
    # no SVG signs in assets/: draw a simple shield
    path = shield_path()
    ax.add_patch(PathPatch(path, transform=trans, facecolor="#0b3f8f", edgecolor="none",
                           zorder=z, clip_on=False))
    band = Rectangle((-12, 0.56 * 9.7), 24, 6, transform=trans, facecolor="#c8202f",
                     edgecolor="none", zorder=z + 0.1, clip_on=False)
    band.set_clip_path(path, trans)
    ax.add_patch(band)
    sep = plt.Line2D([-10.1, 10.1], [0.56 * 9.7] * 2, transform=trans, color="white",
                     lw=0.6, zorder=z + 0.15, clip_on=False)
    sep.set_clip_path(path, trans)
    ax.add_line(sep)
    ax.add_patch(PathPatch(path, transform=trans, facecolor="none", edgecolor="#e9eef5",
                           lw=0.7, zorder=z + 0.2, clip_on=False))
    kw = dict(xycoords="data", textcoords="offset points", ha="center", va="center",
              fontweight="bold", color="white", zorder=z + 0.3, annotation_clip=False)
    ax.annotate("INTERSTATE", (x, y), xytext=(0, 7.4), fontsize=2.6, **kw)
    ax.annotate(route, (x, y), xytext=(0, -2.3), fontsize=11.5 if len(route) < 3 else 8.8, **kw)


def range_label(v: float) -> str:
    if not np.isfinite(v) or v < 0.1:
        return '0"'
    if v < 1:
        return '<1"'
    for lo, hi in zip(BOUNDS[2:], BOUNDS[3:]):
        if v < hi:
            return f'{lo:g}-{hi:g}"'
    return f'{BOUNDS[-1]:g}"+'


def value_label(v: float) -> str:
    if not np.isfinite(v) or v < 0.1:
        return '0"'
    if v < 1:
        return '<1"'
    return f'{int(v + 0.5)}"'


def sample(grid: Grid, lon, lat) -> float:
    x, y = pyproj.Transformer.from_crs(4326, grid.crs, always_xy=True).transform(lon, lat)
    j = int(np.argmin(np.abs(grid.x - x)))
    i = int(np.argmin(np.abs(grid.y - y)))
    v = grid.data[i, j]
    if np.isnan(v):  # on the water: nearest land cell within 3 cells
        sub = grid.data[max(i - 3, 0):i + 4, max(j - 3, 0):j + 4]
        if np.isfinite(sub).any():
            ii, jj = np.indices(sub.shape)
            d = np.where(np.isfinite(sub), (ii - min(i, 3)) ** 2 + (jj - min(j, 3)) ** 2, 1e9)
            v = sub.flat[int(np.argmin(d))]
    return float(v)


def legend_range(values: np.ndarray):
    """(bottom, top) of the colorbar: follows the smallest and largest shaded value."""
    v = values[np.isfinite(values)]
    if v.size == 0:
        return 0.0, 1.0
    lo = 0.0 if v.min() < 0.1 else 0.1
    hi = next((b for b in BOUNDS if b > v.max()), BOUNDS[-1])
    return lo, max(hi, 1.0)


def fmt_local(t: dt.datetime, tz=False) -> str:
    lt = t.astimezone(EASTERN)
    s = lt.strftime("%m/%d/%Y %I:%M %p")
    return s + (f" {lt.tzname()}" if tz else "")


# --------------------------------------------------------------------------------------
# Render
# --------------------------------------------------------------------------------------
def render(grid: Grid, product: str, style_name: str, layers: Layers, out: Path, *,
           labels: str, title: str | None, shields: bool, scale: float) -> Path:
    st = STYLES[style_name]
    cv = Canvas(st)
    fig = cv.fig
    extent = frame_extent(st)
    x0, y0, x1, y1 = st["map"]
    ax = fig.add_axes([cv.fx(x0), cv.fy(y1), (x1 - x0) / cv.W, (y1 - y0) / cv.H], projection=MERC)
    ax.set_extent(extent, crs=PC)
    ax.set_aspect("auto")
    ax.spines["geo"].set_visible(False)
    ax.set_facecolor(st["water"] or "white")

    # --- shading ------------------------------------------------------------------
    lcc = ccrs.Projection(grid.crs)
    X, Y = np.meshgrid(grid.x, grid.y)
    lon, lat = pyproj.Transformer.from_crs(grid.crs, 4326, always_xy=True).transform(X, Y)
    data = np.ma.masked_invalid(grid.data)
    if st["water"]:  # 2019 look: water cells unshaded, so the blue background shows (blocky)
        on_land = np.zeros(lon.shape, bool)
        for g in layers.land:
            on_land |= shapely.contains_xy(g, lon, lat)
        data = np.ma.masked_where(~on_land, data)
    levels = BOUNDS + [1e4]
    cs = ax.contourf(X, Y, data, levels=levels, colors=COLORS + [OVER_COLOR],
                     transform=lcc, zorder=1, antialiased=True)

    if style_name == "2018":
        frame = box(extent[0], extent[2], extent[1], extent[3])
        geom = ax.projection.project_geometry(layers.cwa.intersection(frame), PC)
        clip = shapely_to_path(geom)
        cs.set_clip_path(clip, ax.transData)
        visible = shapely.contains_xy(layers.cwa, lon, lat)
    else:
        visible = ((lon >= extent[0]) & (lon <= extent[1]) & (lat >= extent[2])
                   & (lat <= extent[3]) & ~np.ma.getmaskarray(data))
    lo, hi = legend_range(np.where(visible, grid.data, np.nan))

    # --- basemap ------------------------------------------------------------------
    ax.add_geometries(layers.counties, crs=PC, facecolor="none", edgecolor=COUNTY_GRAY,
                      linewidth=0.16, zorder=2)
    ax.add_geometries(layers.coast, crs=PC, facecolor="none", edgecolor="black",
                      linewidth=0.75, zorder=3)
    ax.add_geometries(layers.roads, crs=PC, facecolor="none", edgecolor=ROAD_RED,
                      linewidth=0.9, alpha=0.85, zorder=4)
    ax.add_geometries([layers.borders], crs=PC, facecolor="none", edgecolor="black",
                      linewidth=1.45, zorder=5)
    ax.add_geometries([layers.cwa.boundary], crs=PC, facecolor="none", edgecolor="black",
                      linewidth=1.45, zorder=5)
    if shields:
        for route, slon, slat in SHIELDS:
            draw_shield(ax, fig, slon, slat, route)

    # --- city labels --------------------------------------------------------------
    outline = [pe.withStroke(linewidth=1.8, foreground="black")]
    fmt = range_label if labels == "range" else value_label
    for name, (clon, clat) in CITIES.items():
        v = sample(grid, clon, clat)
        kw = dict(xycoords=PC._as_mpl_transform(ax), textcoords="offset points", ha="center",
                  va="center", color="white", fontweight="bold", path_effects=outline,
                  zorder=10, annotation_clip=False)
        ax.annotate(name, (clon, clat), xytext=(0, 12.0 * PT), fontsize=10.9, **kw)
        ax.annotate(fmt(v), (clon, clat), xytext=(0, -7.5 * PT), fontsize=12.6, **kw)

    # --- colorbar -----------------------------------------------------------------
    bins = [i for i in range(len(BOUNDS) - 1) if BOUNDS[i] >= lo and BOUNDS[i + 1] <= hi]
    bx0, by0, bx1, by1 = st["bar"]
    hpx = (by1 - by0) / len(bins)
    for k, i in enumerate(bins):  # bottom bin first
        top = by1 - (k + 1) * hpx
        cv.rect(bx0, top, bx1, top + hpx, facecolor=COLORS[i], edgecolor="none", zorder=3)
    cv.rect(bx0, by0, bx1, by1, facecolor="none", edgecolor="black", lw=1.6 * PT, zorder=4)
    edges = [BOUNDS[bins[0]]] + [BOUNDS[i + 1] for i in bins]
    ticks = []
    for k, b in enumerate(edges):
        yy = by1 - k * hpx
        cv.line(bx1 - 6, yy, bx1, yy, lw_px=1.0)  # short tick inside the bar's right edge
        ticks.append(cv.text(bx1 + 6, yy + 1, f"{b:.1f}", ha="left", va="center", fontsize=12.2))
    # "Inches" sits a fixed gap past the widest tick label, as a matplotlib colorbar label does
    renderer = fig.canvas.get_renderer()
    right = max(t.get_window_extent(renderer).x1 for t in ticks) * 100 / fig.dpi
    cv.text(right + 2, (by0 + by1) / 2 - 3.5, "Inches", ha="left", va="center",
            rotation=90, fontsize=11.2)

    # --- header -------------------------------------------------------------------
    cv.text(cv.W / 2, st["title_y"], title or TITLES[product], ha="center",
            fontsize=16.0, fontweight="bold")
    valid = f"Valid: {fmt_local(grid.start)} - {fmt_local(grid.end, tz=st['tz_in_valid'])}"
    cv.text(cv.W / 2, st["subtitle_y"], valid, ha="center", fontsize=12.05, fontweight="bold")

    # --- footer -------------------------------------------------------------------
    missing = []
    for fname, bb in st["logos"] + st["icons"]:
        if not cv.image(ASSETS / fname, *bb):
            missing.append(fname)
    new = [m for m in missing if m not in _MISSING_NOTED]
    if new:
        log(f"Note: no {', '.join(new)} in {ASSETS} - leaving that footer space blank.")
        _MISSING_NOTED.update(new)
    # sizes fitted to the reference footers (DejaVu Sans Bold, as on the originals)
    cv.text(*st["nws"], "National Weather Service", fontsize=13.05, fontweight="bold")
    cv.text(*st["office"], "Baltimore/Washington", fontsize=11.85, fontweight="bold")
    for rx0, rx1, ry in st["rules"]:
        cv.line(rx0, ry, rx1, ry, lw_px=1.0)
    cv.text(*st["issued"], fmt_local(grid.issued, tz=True), fontsize=12.0, fontweight="bold")
    fx_, fy_, fsize = st["follow"]
    cv.text(fx_, fy_, "Follow Us:", fontsize=fsize, fontweight="bold")
    cv.text(*st["url"], "www.weather.gov/lwx/winter", fontsize=11.85, fontweight="bold")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100 * scale, facecolor="white")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_utc(s: str) -> dt.datetime:
    s = s.strip().upper().rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M", "%Y-%m-%dT%H", "%Y-%m-%d %H", "%Y%m%d%H", "%Y-%m-%d", "%Y%m%d"):
        try:
            return dt.datetime.strptime(s, fmt).replace(tzinfo=UTC)
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(f"cannot read time '{s}' (use YYYY-MM-DDTHH, UTC)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Redraw the NWS LWX snowfall forecast in the "
                                             "2017-2019 winter-page style.")
    ap.add_argument("--product", nargs="+", default=["expected"],
                    choices=["expected", "low", "high", "all"])
    ap.add_argument("--style", nargs="+", default=["2018"], choices=list(STYLES),
                    help="2018 (shading inside the CWA, default) and/or 2019 (full frame)")
    ap.add_argument("--date", type=parse_utc, help="archived issuance, UTC (2020 onward)")
    ap.add_argument("--grib", help="local GRIB2 for the expected map (SnowAmt)")
    ap.add_argument("--grib-low", help="local GRIB2 for the low-end map (10th percentile)")
    ap.add_argument("--grib-high", help="local GRIB2 for the high-end map (90th percentile)")
    ap.add_argument("--hours", type=int, choices=[24, 48, 72], default=72,
                    help="forecast window length (default 72)")
    ap.add_argument("--start", type=parse_utc, help="expected map: window start (UTC)")
    ap.add_argument("--end", type=parse_utc, help="expected map: window end (UTC)")
    ap.add_argument("--labels", choices=["range", "value"],
                    help="city amounts as ranges (4-6\") or values (4\"); "
                         "default: range for expected, value for low/high")
    ap.add_argument("--title", help="replace the title, e.g. 'Most Likely Snowfall'")
    ap.add_argument("--exclude", nargs="+", default=[], choices=sorted(EXCLUDABLE),
                    help="leave these counties out of the forecast area (2017-2019 boundary: "
                         "--exclude cecil garrett)")
    ap.add_argument("--no-shields", action="store_true", help="leave out interstate shields")
    ap.add_argument("--out", help="output PNG (one map) or folder (default: runs/nws_snow_maps next to this script)")
    ap.add_argument("--scale", type=float, default=1.0, help="pixel scale (default 1)")
    ap.add_argument("--refresh", action="store_true", help="download live files again")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    args = ap.parse_args(argv)

    products = ["expected", "low", "high"] if "all" in args.product else list(dict.fromkeys(args.product))
    if (args.start is None) != (args.end is None):
        ap.error("--start and --end go together")
    if args.start and args.end <= args.start:
        ap.error("--end must be after --start")
    cache = Path(args.cache_dir).expanduser()
    extent = frame_extent(STYLES["2019"])  # the wider of the two frames
    layers = load_layers(cache, extent, args.exclude)

    hours = args.hours
    if args.start and set(products) & {"low", "high"}:
        dur = (args.end - args.start).total_seconds() / 3600
        near = min((24, 48, 72), key=lambda h: abs(h - dur))
        if near != dur:
            log(f"WARNING: percentile grids only come as 24/48/72-hour totals; "
                f"the low/high maps use {near} h.")
        hours = near

    pct = {}
    for p in ("low", "high"):
        align = (p == "low" and "expected" in products and not args.start
                 and (not args.grib or args.grib_low))  # a local file aligns to itself
        if p in products or align:
            local = args.grib_low if p == "low" else args.grib_high
            try:
                pct[p] = get_bands(f"snow{hours}{PCT_SUFFIX[p]}", args, cache, extent, local)
            except Exception as e:  # noqa: BLE001
                if p in products:
                    raise
                log(f"(no percentile grid to align the window: {e})")

    grids = {}
    if "expected" in products:
        bands = get_bands("snow", args, cache, extent, args.grib)
        if args.start:
            window = (snap(args.start), snap(args.end, up=True))
        elif "low" in pct:
            window = pct["low"].periods[0][:2]
        else:
            s = bands.periods[0][0]
            window = (s, s + dt.timedelta(hours=hours))
        grids["expected"] = expected_grid(bands, window)
    for p in ("low", "high"):
        if p in products:
            grids[p] = percentile_grid(pct[p])
    if "low" in grids and "high" in grids:
        lo, hi = grids["low"].data, grids["high"].data
        if np.nanmean(lo) > np.nanmean(hi):
            log("WARNING: the 10th-percentile grid is larger than the 90th; swapping.")
            grids["low"], grids["high"] = grids["high"], grids["low"]

    written = []
    many = len(products) * len(args.style) > 1
    for p in products:
        g = grids[p]
        for style in args.style:
            labels = args.labels or ("range" if p == "expected" else "value")
            name = f"nws_snow_{p}_{g.issued:%Y%m%d_%H%M}z" + ("" if style == "2018" else "_2019") + ".png"
            if args.out and not many and Path(args.out).suffix:
                out = Path(args.out)
            else:
                out = (Path(args.out) if args.out else RUNS_DIR) / name
            render(g, p, style, layers, out, labels=labels, title=args.title,
                   shields=not args.no_shields, scale=args.scale)
            vmax = np.nanmax(g.data) if np.isfinite(g.data).any() else 0
            log(f"Wrote {out}  (valid {g.start:%m/%d %HZ}-{g.end:%m/%d %HZ}, "
                f"max {vmax:.1f}\" in frame)")
            written.append(out)
    return written


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        log(f"ERROR: {e}")
        sys.exit(1)
