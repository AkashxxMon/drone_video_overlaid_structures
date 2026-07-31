"""
Google satellite XYZ tile fetch/cache/stitch, used as the nadir-imagery source
for synth_render.py's reverse-projection (see roma_dashboard/calibration.py).

Prototype-quality ortho source only -- not survey-grade truth, and scraping the
raw XYZ endpoint server-side (rather than through the Maps JS SDK, as
static/app.js does client-side) is a licensing gray area. Acceptable for this
single-video, cached, non-looping test; do not extend this fetch pattern to a
looped 800-video batch without revisiting licensing.

Tile scheme mirrors static/app.js's googleHybrid layer (mt1.google.com/vt),
but uses lyrs=s (pure satellite, no road/label overlay) since drawn map labels
would be false ground texture that can't appear in the real DJI footage.
"""

import hashlib
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

TILE_SIZE = 256
GOOGLE_TILE_URL = "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) drone-calibration-prototype/1.0"
REQUEST_DELAY_S = 0.15
MAX_RETRIES = 3

# Process-wide rate limit on freshly-fetched (not cached) tile requests --
# a single lock+sleep shared by every calibration thread, so N concurrent
# threads still only hit the tile endpoint at the same aggregate rate a
# single-threaded run would (REQUEST_DELAY_S between fetches, globally, not
# REQUEST_DELAY_S per thread which would multiply the request rate by N).
_fetch_rate_lock = threading.Lock()
_last_fetch_time = [0.0]

# Guards the check-cache/fetch/stitch/write sequence in build_mosaic() per
# cache key, so two threads calibrating videos with the same or overlapping
# flight bbox don't both decide "not cached" and duplicate the fetch+stitch
# work, or race the mosaic cache files (see build_mosaic).
_mosaic_locks = {}
_mosaic_locks_guard = threading.Lock()


def _mosaic_lock_for(key):
    with _mosaic_locks_guard:
        lock = _mosaic_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _mosaic_locks[key] = lock
        return lock


def _atomic_write_bytes(path, data):
    """Writes `data` to `path` via a temp file + os.replace, so a concurrent
    reader never observes a partially-written file (unlike a direct
    path.write_bytes/write_text, which can be read mid-write)."""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}_{threading.get_ident()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)

DEFAULT_ZOOM = 17          # ~1.1 m/px ground resolution at ~21 deg latitude; bump
                            # to 18 (~0.56 m/px) if a spot-check tile looks blurry
ORTHO_PAD_M = 700.0         # flat padding around the flight bbox (camera at ~160m
                            # AGL / -43deg pitch sees several hundred meters forward)

EARTH_CIRCUMFERENCE_M = 40075016.685578488
MERC_ORIGIN_SHIFT = EARTH_CIRCUMFERENCE_M / 2.0


def bbox_from_records(records, pad_m=ORTHO_PAD_M):
    """records: dict[frame -> {'lat':.., 'lon':..}] (an srt parse_srt() result).
    Returns (lat_min, lat_max, lon_min, lon_max) padded by pad_m (flat, both axes)."""
    lats = np.array([r['lat'] for r in records.values()])
    lons = np.array([r['lon'] for r in records.values()])
    lat0 = float(lats.mean())
    pad_lat = pad_m / 111320.0
    pad_lon = pad_m / (111320.0 * math.cos(math.radians(lat0)))
    return (float(lats.min()) - pad_lat, float(lats.max()) + pad_lat,
            float(lons.min()) - pad_lon, float(lons.max()) + pad_lon)


def deg2num(lat_deg, lon_deg, zoom):
    """lon/lat -> continuous (float) tile coordinates at the given zoom."""
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = (lon_deg + 180.0) / 360.0 * n
    ytile = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return xtile, ytile


def num2deg(xtile, ytile, zoom):
    """Inverse of deg2num: continuous tile coordinates -> (lat, lon)."""
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    return math.degrees(lat_rad), lon_deg


def ground_m_per_px(lat_deg, zoom):
    """Real-world ground resolution (accounts for Web Mercator's cos(lat) scale
    distortion) -- NOT the same as the projected-meters-per-pixel used for the
    GeoTIFF affine transform below."""
    return 156543.03392804097 * math.cos(math.radians(lat_deg)) / (2 ** zoom)


def _tile_cache_path(cache_dir, z, x, y):
    return Path(cache_dir) / str(z) / str(x) / f"{y}.png"


def fetch_tile(z, x, y, cache_dir):
    """Returns a (256,256,3) BGR uint8 array, from disk cache if present."""
    path = _tile_cache_path(cache_dir, z, x, y)
    if path.exists():
        data = path.read_bytes()
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None and img.shape[:2] == (TILE_SIZE, TILE_SIZE):
            return img

    # Global (process-wide, not per-thread) rate limit on live fetches --
    # multiple calibration threads share this one lock+timestamp so the
    # aggregate request rate to the tile endpoint stays the same regardless
    # of how many videos are being calibrated concurrently.
    with _fetch_rate_lock:
        wait = REQUEST_DELAY_S - (time.time() - _last_fetch_time[0])
        if wait > 0:
            time.sleep(wait)
        _last_fetch_time[0] = time.time()

    url = GOOGLE_TILE_URL.format(x=x, y=y, z=z)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            break
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            time.sleep(0.5 * (attempt + 1))
    else:
        raise RuntimeError(f"failed to fetch tile z={z} x={x} y={y}: {last_err}")

    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(path, data)
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != (TILE_SIZE, TILE_SIZE):
        raise RuntimeError(f"unexpected tile response z={z} x={x} y={y} (not a {TILE_SIZE}x{TILE_SIZE} image)")
    return img


class Mosaic:
    """A stitched Web Mercator raster + the tile-grid metadata needed to sample
    it by lat/lon. `image` is BGR uint8, shape (height_px, width_px, 3)."""

    def __init__(self, image, zoom, global_x0, global_y0):
        self.image = image
        self.zoom = zoom
        self.global_x0 = global_x0
        self.global_y0 = global_y0

    def sample_latlon(self, lat, lon):
        """Bilinear color sample, or None if outside the mosaic."""
        xt, yt = deg2num(lat, lon, self.zoom)
        px = xt * TILE_SIZE - self.global_x0 * TILE_SIZE
        py = yt * TILE_SIZE - self.global_y0 * TILE_SIZE
        h, w = self.image.shape[:2]
        if not (0 <= px < w and 0 <= py < h):
            return None
        colors, valid = self.sample_latlon_bulk(np.array([lat]), np.array([lon]))
        return colors[0] if valid[0] else None

    def sample_latlon_bulk(self, lats, lons):
        """Vectorized bilinear sampling for numpy arrays of lat/lon. Nearest-
        neighbor left hard tile-pixel edges in the synthetic render's
        near-field (highest magnification, closest to camera) that aren't
        real texture -- just aliasing -- and looked enough like spurious
        repetitive structure to plausibly worsen the matcher's repetitive-
        texture confusion. Returns (colors uint8 (N,3), valid bool mask (N,))."""
        n = 2.0 ** self.zoom
        lat_rad = np.radians(lats)
        xt = (lons + 180.0) / 360.0 * n
        yt = (1.0 - np.arcsinh(np.tan(lat_rad)) / math.pi) / 2.0 * n
        px = xt * TILE_SIZE - self.global_x0 * TILE_SIZE
        py = yt * TILE_SIZE - self.global_y0 * TILE_SIZE
        h, w = self.image.shape[:2]

        valid = (px >= 0) & (px < w - 1) & (py >= 0) & (py < h - 1)
        px_c, py_c = np.clip(px, 0, w - 1.001), np.clip(py, 0, h - 1.001)
        x0 = px_c.astype(np.int64)
        y0 = py_c.astype(np.int64)
        wx = (px_c - x0)[:, None]
        wy = (py_c - y0)[:, None]

        img = self.image.astype(np.float32)
        c00, c10 = img[y0, x0], img[y0, x0 + 1]
        c01, c11 = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
        top = c00 * (1 - wx) + c10 * wx
        bot = c01 * (1 - wx) + c11 * wx
        colors = np.clip(top * (1 - wy) + bot * wy, 0, 255).astype(np.uint8)
        colors[~valid] = 0
        return colors, valid

    def meta(self):
        h, w = self.image.shape[:2]
        return {"zoom": self.zoom, "global_x0": self.global_x0, "global_y0": self.global_y0,
                "width_px": w, "height_px": h}


def _mosaic_cache_key(lat_min, lat_max, lon_min, lon_max, zoom):
    tag = f"{zoom}_{lat_min:.5f}_{lat_max:.5f}_{lon_min:.5f}_{lon_max:.5f}"
    return hashlib.sha1(tag.encode()).hexdigest()[:16]


def build_mosaic(lat_min, lat_max, lon_min, lon_max, zoom=DEFAULT_ZOOM,
                  cache_dir="testing/ortho_cache", mosaic_cache_dir="testing/ortho",
                  log=print):
    """Fetches (from disk cache where possible) and stitches every tile
    covering the given bbox at `zoom`, returning a Mosaic. Also caches the
    stitched array itself so reruns with the same bbox/zoom skip stitching.

    The whole check-cache/fetch/stitch/write sequence is held under a lock
    keyed to this bbox+zoom (see _mosaic_lock_for) -- when multiple videos
    are calibrated concurrently and two of them cover the same or
    overlapping flight area, this serializes them onto the SAME cache
    build instead of both deciding "not cached" and duplicating the fetch/
    stitch work (or racing the cache files -- see _atomic_write_bytes)."""
    cache_dir = Path(cache_dir)
    mosaic_cache_dir = Path(mosaic_cache_dir)
    mosaic_cache_dir.mkdir(parents=True, exist_ok=True)

    key = _mosaic_cache_key(lat_min, lat_max, lon_min, lon_max, zoom)
    npy_path = mosaic_cache_dir / f"mosaic_{key}.npy"
    meta_path = mosaic_cache_dir / f"mosaic_{key}.json"

    with _mosaic_lock_for(key):
        if npy_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            image = np.load(npy_path)
            log(f"Loaded cached mosaic {npy_path.name} ({image.shape[1]}x{image.shape[0]} px, zoom {meta['zoom']})")
            return Mosaic(image, meta['zoom'], meta['global_x0'], meta['global_y0'])

        x0f, y0f = deg2num(lat_max, lon_min, zoom)  # north-west corner
        x1f, y1f = deg2num(lat_min, lon_max, zoom)  # south-east corner
        global_x0, global_x1 = int(math.floor(x0f)), int(math.floor(x1f))
        global_y0, global_y1 = int(math.floor(y0f)), int(math.floor(y1f))

        n_tiles_x = global_x1 - global_x0 + 1
        n_tiles_y = global_y1 - global_y0 + 1
        n_tiles = n_tiles_x * n_tiles_y
        log(f"Mosaic: zoom={zoom}, {n_tiles_x}x{n_tiles_y} = {n_tiles} tiles "
            f"({ground_m_per_px((lat_min + lat_max) / 2, zoom):.3f} m/px ground res)")
        if n_tiles > 4000:
            raise ValueError(f"{n_tiles} tiles is too many for this prototype (bbox too large or zoom too fine); "
                              f"reduce zoom or bbox padding")

        image = np.zeros((n_tiles_y * TILE_SIZE, n_tiles_x * TILE_SIZE, 3), dtype=np.uint8)
        fetched, cached = 0, 0
        for i, x in enumerate(range(global_x0, global_x1 + 1)):
            for j, y in enumerate(range(global_y0, global_y1 + 1)):
                was_cached = _tile_cache_path(cache_dir, zoom, x, y).exists()
                tile = fetch_tile(zoom, x, y, cache_dir)
                image[j * TILE_SIZE:(j + 1) * TILE_SIZE, i * TILE_SIZE:(i + 1) * TILE_SIZE] = tile
                if was_cached:
                    cached += 1
                else:
                    fetched += 1
        log(f"Tiles: {cached} from disk cache, {fetched} freshly fetched")

        # np.save() writes directly to its target path (not atomic) -- save
        # to a temp path first, then os.replace() into place, so a
        # concurrent reader (another thread's npy_path.exists() + np.load()
        # above) never observes a partially-written file. np.save() appends
        # ".npy" unless the given name already ends in exactly that, so
        # pass a name ending in ".npy" and read back the actual path it
        # wrote (str, not Path, since np.save can take either but always
        # returns None -- we derive the real on-disk name ourselves).
        tmp_stem = npy_path.with_name(f"{npy_path.stem}.tmp{os.getpid()}_{threading.get_ident()}.npy")
        np.save(tmp_stem, image)
        os.replace(tmp_stem, npy_path)

        meta_bytes = json.dumps({"zoom": zoom, "global_x0": global_x0, "global_y0": global_y0,
                                  "lat_min": lat_min, "lat_max": lat_max,
                                  "lon_min": lon_min, "lon_max": lon_max}).encode()
        _atomic_write_bytes(meta_path, meta_bytes)
        log(f"Cached stitched mosaic to {npy_path}")
        return Mosaic(image, zoom, global_x0, global_y0)


def write_geotiff(mosaic, out_path):
    """Optional QGIS-openable sanity artifact (EPSG:3857)."""
    import rasterio
    from rasterio.transform import from_origin

    res = (2 * MERC_ORIGIN_SHIFT) / (TILE_SIZE * (2 ** mosaic.zoom))
    merc_x0 = mosaic.global_x0 * TILE_SIZE * res - MERC_ORIGIN_SHIFT
    merc_y0 = MERC_ORIGIN_SHIFT - mosaic.global_y0 * TILE_SIZE * res  # northern edge
    transform = from_origin(merc_x0, merc_y0, res, res)

    h, w = mosaic.image.shape[:2]
    rgb = cv2.cvtColor(mosaic.image, cv2.COLOR_BGR2RGB)
    with rasterio.open(out_path, 'w', driver='GTiff', height=h, width=w, count=3,
                        dtype=rgb.dtype, crs='EPSG:3857', transform=transform) as dst:
        for b in range(3):
            dst.write(rgb[:, :, b], b + 1)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
    import render_core as rc

    srt_path = r"D:\video_generation\DJI_20260524160734_0001.srt"
    out_dir = Path(__file__).parent / "testing" / "ortho"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = rc.parse_srt(srt_path)
    lat_min, lat_max, lon_min, lon_max = bbox_from_records(records)
    print(f"Flight bbox (+{ORTHO_PAD_M:.0f}m pad): lat [{lat_min:.5f}, {lat_max:.5f}], "
          f"lon [{lon_min:.5f}, {lon_max:.5f}]")

    mosaic = build_mosaic(lat_min, lat_max, lon_min, lon_max,
                           cache_dir=str(Path(__file__).parent / "testing" / "ortho_cache"),
                           mosaic_cache_dir=str(out_dir))

    # Spot-check: draw the SRT track onto the mosaic and save both a full-res
    # crop-free overlay and a downscaled quick-view.
    overlay = mosaic.image.copy()
    lats = np.array([r['lat'] for r in records.values()])
    lons = np.array([r['lon'] for r in records.values()])
    step = max(1, len(lats) // 3000)
    for lat, lon in zip(lats[::step], lons[::step]):
        xt, yt = deg2num(lat, lon, mosaic.zoom)
        px = int(xt * TILE_SIZE - mosaic.global_x0 * TILE_SIZE)
        py = int(yt * TILE_SIZE - mosaic.global_y0 * TILE_SIZE)
        cv2.circle(overlay, (px, py), 3, (0, 0, 255), -1, cv2.LINE_AA)

    cv2.imwrite(str(out_dir / "track_overlay_full.png"), overlay)
    h, w = overlay.shape[:2]
    scale = min(1.0, 2000.0 / max(h, w))
    preview = cv2.resize(overlay, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_dir / "track_overlay_preview.png"), preview)
    print(f"Wrote {out_dir / 'track_overlay_full.png'} and track_overlay_preview.png "
          f"({w}x{h} full res) -- open the preview to eyeball track-vs-imagery registration.")

    try:
        write_geotiff(mosaic, str(out_dir / "mosaic.tif"))
        print(f"Wrote {out_dir / 'mosaic.tif'} (EPSG:3857, openable in QGIS)")
    except Exception as e:
        print(f"WARNING: GeoTIFF export failed (non-fatal, skipping): {e}")
