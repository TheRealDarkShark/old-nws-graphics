# Old-style NOAA weather maps

Two Python scripts that take current (and archived) NOAA forecast data and draw it the way the
maps used to look:

| Script | What it draws | Look |
|---|---|---|
| `cpc_outlook_map.py` | Climate Prediction Center 6-10 and 8-14 day temperature and precipitation outlooks | The pre-2017 CPC maps |
| `nws_snow_map.py` | NWS Baltimore/Washington (LWX) snowfall forecasts: expected, low end and high end | The 2017-2019 LWX winter-page graphics |

Both scripts download everything they need from public NOAA, NWS and Census servers, so no API
keys are required.

## Setup

Python 3.10 or newer.

```
pip install numpy scipy matplotlib cartopy geopandas shapely xarray netCDF4 rasterio pyproj
pip install Hershey-Fonts   # optional: the authentic lettering on the CPC maps
pip install tzdata          # Windows only: time-zone data for the snow maps
```

Keep the two scripts in the same folder: `nws_snow_map.py` reuses the download helpers in
`cpc_outlook_map.py`.

## CPC outlooks

```
python cpc_outlook_map.py                                   # 6-10 day temperature, latest issue
python cpc_outlook_map.py --var prcp                        # 6-10 day precipitation
python cpc_outlook_map.py --period 610 814 --var temp prcp  # all four maps
python cpc_outlook_map.py --date 20261020                   # an archived issue (about the last 30 are online)
python cpc_outlook_map.py --scale 2                         # double resolution
python cpc_outlook_map.py --no-clim                         # skip the dashed climatology lines
```

The maps have banded probability shading, A / B / N letters at each center and dashed 1991-2020
climatology lines: mean temperature, and median precipitation as on the old maps.

The first run with climatology downloads about 1.2 GB of NCEI temperature normals. The script
reduces them to a small cache and then deletes the raw file, unless you pass `--keep-raw`.

## NWS snowfall maps

```
python nws_snow_map.py                          # live expected snowfall, 2018 style
python nws_snow_map.py --product all            # expected + low end + high end
python nws_snow_map.py --style 2019             # 2019 look: full-frame shading, light-blue water
python nws_snow_map.py --style 2018 2019        # both looks
python nws_snow_map.py --date 2022-01-03T00     # an archived forecast (UTC), 2020 onward
python nws_snow_map.py --hours 48               # 48-hour window instead of 72
python nws_snow_map.py --start 2022-01-03T06 --end 2022-01-04T00   # custom storm window (UTC)
python nws_snow_map.py --labels value           # 4" instead of 4-6" in the city labels
python nws_snow_map.py --title "Most Likely Snowfall"
python nws_snow_map.py --exclude cecil garrett  # forecast area as it was in 2017-2019
```

The maps come from the official NWS forecast grids (NDFD):

- **Expected:** the 6-hour snowfall grids added up over the window.
- **Low end:** the 10th percentile, "9 in 10 chance of higher snowfall".
- **High end:** the 90th percentile, "1 in 10 chance of higher snowfall".

The colors follow the standard NWS snowfall color table, from 0.1" up to 96"+.

Archived forecasts on AWS start in 2020. For older storms, order the NDFD GRIB2 files from NCEI
and pass them with `--grib`, `--grib-low` and `--grib-high`.

On the first run the script downloads the NWS county shapefile (19 MB) and the Census roads file
(38 MB). The counties give the shoreline, county lines and forecast area; the roads file gives the
Interstates.

## Images you add yourself

The logos are not part of this repository, because they belong to NOAA, the NWS, Facebook and
Twitter. Download your own and put them in `assets/` as `noaa.png`, `nws.png`, `facebook.png`,
`twitter.png` and, for the 2019 style, `youtube.png`. A missing logo just leaves its space blank.

The interstate signs come from the `assets/I-<route>.svg` files. See
[assets/README.md](assets/README.md) for logo sizes, what kinds of files work and how the signs are
used.

## Output and cache

| Location | What is there |
|---|---|
| `runs/cpc_outlooks/` | CPC outlook maps |
| `runs/nws_snow_maps/` | NWS snowfall maps |
| `~/.cache/cpc_outlook_map/` | Downloaded CPC data and climatology |
| `~/.cache/nws_snow_map/` | Downloaded snow grids and map layers |

`--out` saves a map somewhere else, and `--cache-dir` moves the cache. The `runs/` folder and the
logos are listed in `.gitignore`, so they are not committed.

## Folders

- `assets/`: interstate sign SVGs, plus the logos you add.
- `reference/`: the original 2017-2019 LWX graphics the snow maps were matched against.
- `runs/`: map output (not committed).
