"""
Reverse-projection synthetic-oblique-image renderer: given an SRT-claimed drone
pose and the Google-tile ortho mosaic (ortho_tiles.py), renders an image that
should look roughly like what the real camera saw from that pose, by casting a
ray per pixel from the camera through the terrain and sampling ortho color at
the ground intersection. Every synthetic pixel also carries the (lat,lon,elev)
of its ground point, which is what turns a later feature-match into a 2D-3D
correspondence for cv2.solvePnPRansac (see pose_solve.py / roma_dashboard/calibration.py).

Reuses render_core.py's camera model directly (camera_basis / make_camera /
enu_offset / fetch_dem_elevations / NEAR_PLANE_M / SENSOR_WIDTH_MM) -- this
module only implements the INVERSE direction (pixel -> world), never
reimplementing the forward pinhole math.

Ray-DEM intersection is a locally-flat-plane approximation refined by a few
fixed-point iterations against a coarse (~30m, matching SRTM's native posting)
DEM grid -- NOT true ray-marching against a dense DEM. Accuracy is capped by
SRTM 30m resolution regardless of iteration count; this is an accepted,
known limitation (see auto_calibrate_agent_prompt.md), not something this
module tries to solve.
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
import render_core as rc  # noqa: E402

WORK_LONG_SIDE = 1280       # shared working resolution (long side) for synth render,
                            # resized real frame, and the PnP intrinsics -- keeps
                            # CPU-only ray-casting/LightGlue tractable
DEM_GRID_SPACING_M = 30.0   # matches SRTM's native posting; finer would be fake precision
DEM_MARGIN_M = 200.0        # padding around the flat-plane footprint so ray-march
                            # refinement iterations don't walk outside the DEM grid
N_RAY_ITERS = 3
FAR_PLANE_M = 5000.0        # reject rays whose flat-plane ground intersection is farther
                            # than this -- these drones fly at most a few hundred meters
                            # up, so a "ground hit" many km away only happens when a
                            # near-horizon pixel's dir_up is close enough to zero that
                            # t = flat_target_up / dir_up blows up numerically (seen on a
                            # gimbal-tilt-up frame near end-of-flight: one such pixel
                            # stretched the footprint bbox to continental scale, which
                            # made _dem_interpolator try to build a multi-billion-point
                            # DEM grid and hang -- not a slow computation, just an
                            # effectively-unfinishable one)


def working_resolution(native_w, native_h, long_side=WORK_LONG_SIDE):
    if native_w >= native_h:
        return long_side, round(long_side * native_h / native_w)
    return round(long_side * native_w / native_h), long_side


def _enu_to_latlon(lat0, lon0, east, north):
    """Exact inverse of render_core.enu_offset (same lat0-based cos factor,
    so forward-then-inverse round-trips to numerical precision)."""
    lat = lat0 + north / 111320.0
    lon = lon0 + east / (111320.0 * math.cos(math.radians(lat0)))
    return lat, lon


DEM_CACHE_PATH = str(Path(__file__).parent / "testing" / "dem_cache_test.json")
# Separate from render_core's own dem_cache.json (production/Dankuni-Andal data)
# so this prototype's test-flight DEM lookups stay contained under testing/.


def compute_datum_shift(records, log=print):
    """Same anchoring trick as render_video(): SRTM and DJI abs_alt use
    different vertical datums (can differ by tens of meters), so anchor SRTM
    to the flight's own takeoff abs_alt-rel_alt at frame 1. Computed ONCE per
    video and reused across all keyframes (not re-fetched per keyframe)."""
    frames = sorted(records.keys())
    first = records[frames[0]]
    takeoff_elev = float(np.mean([r['abs_alt'] - r['rel_alt'] for r in records.values()]))
    elev_map = rc.fetch_dem_elevations([(first['lat'], first['lon'])], cache_path=DEM_CACHE_PATH)
    srtm_at_start = elev_map.get(rc._dem_key(first['lat'], first['lon']))
    if srtm_at_start is None:
        log("WARNING: DEM lookup failed at takeoff point; datum_shift=0.0 (flat-plane fallback only)")
        return 0.0, takeoff_elev
    shift = takeoff_elev - srtm_at_start
    log(f"DEM datum shift (DJI abs_alt vs SRTM): {shift:+.1f} m (takeoff_elev={takeoff_elev:.1f}m)")
    return shift, takeoff_elev


def _dem_interpolator(lat_min, lat_max, lon_min, lon_max, datum_shift, takeoff_elev,
                       spacing_m=DEM_GRID_SPACING_M, log=print):
    lat0 = (lat_min + lat_max) / 2
    n_lat = max(2, math.ceil((lat_max - lat_min) * 111320.0 / spacing_m))
    n_lon = max(2, math.ceil((lon_max - lon_min) * 111320.0 * math.cos(math.radians(lat0)) / spacing_m))
    lat_grid = np.linspace(lat_min, lat_max, n_lat)
    lon_grid = np.linspace(lon_min, lon_max, n_lon)

    coords = [(la, lo) for la in lat_grid for lo in lon_grid]
    try:
        elev_map = rc.fetch_dem_elevations(coords, cache_path=DEM_CACHE_PATH)
    except Exception as e:
        # OpenTopoData's free API rate-limits (HTTP 429) under sustained use --
        # fall back to whatever's already on disk rather than crashing the
        # render; uncached points get the takeoff-elev flat-plane fallback
        # below, same as render_video()'s own DEM-failure handling.
        log(f"  WARNING: DEM fetch failed ({e}); using cached DEM only for this keyframe")
        try:
            elev_map = json.loads(Path(DEM_CACHE_PATH).read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            elev_map = {}
    grid = np.empty((n_lat, n_lon), dtype=np.float64)
    n_missing = 0
    for i, la in enumerate(lat_grid):
        for j, lo in enumerate(lon_grid):
            v = elev_map.get(rc._dem_key(la, lo))
            if v is None:
                v = takeoff_elev - datum_shift  # pre-shift fallback, shifted below like the rest
                n_missing += 1
            grid[i, j] = v + datum_shift
    if n_missing:
        log(f"  DEM grid: {n_missing}/{n_lat * n_lon} points missing from SRTM, used takeoff-elev fallback")

    return RegularGridInterpolator((lat_grid, lon_grid), grid, method='linear',
                                    bounds_error=False, fill_value=None)


def render_synthetic(drone, img_w, img_h, mosaic, datum_shift, takeoff_elev, log=print):
    """Returns (synth_bgr uint8 (H,W,3), world_latlonelev float64 (H,W,3), valid bool (H,W)).
    `drone`: an srt record dict (lat/lon/abs_alt/rel_alt/yaw/pitch/roll/focal_len/dzoom_ratio),
    already smoothed/corrected as desired by the caller."""
    cam = rc.make_camera(drone, img_w, img_h, rc.SENSOR_WIDTH_MM)
    D, U, R = cam['D'], cam['U'], cam['R']
    fx, cx, cy = cam['fx'], cam['cx'], cam['cy']

    u, v = np.meshgrid(np.arange(img_w, dtype=np.float64), np.arange(img_h, dtype=np.float64))
    a = (u - cx) / fx
    b = (cy - v) / fx  # fy == fx (make_camera only stores one)

    dir_east = D[0] + a * R[0] + b * U[0]
    dir_north = D[1] + a * R[1] + b * U[1]
    dir_up = D[2] + a * R[2] + b * U[2]

    flat_terrain_elev = drone['abs_alt'] - drone['rel_alt']
    flat_target_up = flat_terrain_elev - drone['abs_alt']  # == -rel_alt

    looking_down = dir_up < -1e-9
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(looking_down, flat_target_up / dir_up, -1.0)
    valid = looking_down & (t > rc.NEAR_PLANE_M) & (t < FAR_PLANE_M)

    east = t * dir_east
    north = t * dir_north

    # Flat-plane footprint bbox (+margin) drives how much DEM we need to fetch.
    lat_fp, lon_fp = _enu_to_latlon(drone['lat'], drone['lon'], east[valid], north[valid])
    if lat_fp.size == 0:
        log("  WARNING: no pixel rays intersect the ground plane within FAR_PLANE_M "
            "(camera pointed at/above horizon)")
        h, w = img_h, img_w
        return (np.zeros((h, w, 3), np.uint8), np.zeros((h, w, 3), np.float64), np.zeros((h, w), bool))

    pad_lat = DEM_MARGIN_M / 111320.0
    pad_lon = DEM_MARGIN_M / (111320.0 * math.cos(math.radians(drone['lat'])))
    interp = _dem_interpolator(lat_fp.min() - pad_lat, lat_fp.max() + pad_lat,
                                lon_fp.min() - pad_lon, lon_fp.max() + pad_lon,
                                datum_shift, takeoff_elev, log=log)

    # Fixed-point ray-march refinement against the coarse DEM grid.
    for _ in range(N_RAY_ITERS):
        lat_pix, lon_pix = _enu_to_latlon(drone['lat'], drone['lon'], east, north)
        elev = interp(np.stack([lat_pix.ravel(), lon_pix.ravel()], axis=-1)).reshape(img_h, img_w)
        target_up = elev - drone['abs_alt']
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(looking_down, target_up / dir_up, -1.0)
        valid = looking_down & (t > rc.NEAR_PLANE_M) & (t < FAR_PLANE_M)
        east = t * dir_east
        north = t * dir_north

    lat_final, lon_final = _enu_to_latlon(drone['lat'], drone['lon'], east, north)
    elev_final = interp(np.stack([lat_final.ravel(), lon_final.ravel()], axis=-1)).reshape(img_h, img_w)

    colors, mosaic_valid = mosaic.sample_latlon_bulk(lat_final.ravel(), lon_final.ravel())
    colors = colors.reshape(img_h, img_w, 3)
    valid = valid & mosaic_valid.reshape(img_h, img_w)

    synth = np.where(valid[..., None], colors, 0).astype(np.uint8)
    world = np.stack([lat_final, lon_final, elev_final], axis=-1)
    world[~valid] = np.nan
    return synth, world, valid


if __name__ == "__main__":
    import time
    import ortho_tiles as ot

    base = Path(__file__).parent
    srt_path = r"D:\video_generation\DJI_20260524160734_0001.srt"
    video_path = r"D:\video_generation\DJI_20260524160734_0001_V.MP4"
    out_dir = base / "testing" / "synth_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Parsing SRT...")
    records = rc.parse_srt(srt_path)
    smoothed = rc.smooth_srt_records(records, rc.SMOOTH_WINDOW)

    lat_min, lat_max, lon_min, lon_max = ot.bbox_from_records(records)
    mosaic = ot.build_mosaic(lat_min, lat_max, lon_min, lon_max,
                              cache_dir=str(base / "testing" / "ortho_cache"),
                              mosaic_cache_dir=str(base / "testing" / "ortho"))

    print("Computing DEM datum shift...")
    datum_shift, takeoff_elev = compute_datum_shift(records)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    work_w, work_h = working_resolution(native_w, native_h)
    print(f"Native {native_w}x{native_h} @ {fps:.2f}fps -> working res {work_w}x{work_h}")

    demo_frame_idx = round(fps * 300)  # ~5 min in
    cap.set(cv2.CAP_PROP_POS_FRAMES, demo_frame_idx)
    ret, real_frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"could not read frame {demo_frame_idx}")
    real_resized = cv2.resize(real_frame, (work_w, work_h), interpolation=cv2.INTER_AREA)

    drone = rc.srt_lookup(smoothed, demo_frame_idx)
    print(f"Rendering synthetic view for frame {demo_frame_idx}: "
          f"lat={drone['lat']:.6f} lon={drone['lon']:.6f} yaw={drone['yaw']:.1f} pitch={drone['pitch']:.1f}")

    t0 = time.time()
    synth, world, valid = render_synthetic(drone, work_w, work_h, mosaic, datum_shift, takeoff_elev)
    print(f"Synth render took {time.time() - t0:.2f}s, {valid.mean() * 100:.1f}% of pixels hit ground")

    cv2.imwrite(str(out_dir / f"real_{demo_frame_idx}.jpg"), real_resized)
    cv2.imwrite(str(out_dir / f"synth_{demo_frame_idx}.jpg"), synth)
    side_by_side = np.hstack([real_resized, synth])
    cv2.imwrite(str(out_dir / f"side_by_side_{demo_frame_idx}.jpg"), side_by_side)
    print(f"Wrote real/synth/side_by_side images for frame {demo_frame_idx} to {out_dir}")
