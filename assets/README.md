# Footer images for nws_snow_map.py

These images aren't included, and `.gitignore` keeps them out of the repository: they are NOAA, NWS and
social-media logos, so each user downloads their own copies. Put PNGs with these exact names here and they
appear in the footer, in the same spots as on the 2017-2019 LWX graphics. If one is missing, its space stays blank.

| File           | Where                                | Box (2018 style, px) |
|----------------|--------------------------------------|----------------------|
| `noaa.png`     | footer, far left                     | 84 x 85              |
| `nws.png`      | footer, next to the NOAA logo        | 85 x 83              |
| `facebook.png` | after "Follow Us:"                   | 35 x 36              |
| `twitter.png`  | after the Facebook icon              | 40 x 34              |
| `youtube.png`  | after the Twitter icon (2019 style only) | 35 x 34          |

Images are scaled to fit their box and keep their proportions. Empty margins are cropped first, and a plain white or
"fake transparent" checkerboard background around the logo is removed, so any reasonable download works.
The file must be a real PNG: an SVG renamed to .png is skipped with a note.

## Interstate signs

`I-<route>.svg` (for example `I-95.svg`) replaces the drawn shield for that route on the map.
The SVG is drawn as vector paths, so it must be plain paths with no embedded text or images
(Wikimedia Commons interstate shields work). If a route on the map has no SVG, its sign is built
from one of the other SVGs with the number swapped in. With no SVGs at all, a simple drawn shield is used.

## Output folder

Maps are saved to `runs/` next to the scripts: `runs/cpc_outlooks/` for `cpc_outlook_map.py` and
`runs/nws_snow_maps/` for `nws_snow_map.py` (use `--out` to save somewhere else). `.gitignore` leaves
the whole `runs/` folder out of the repository.
