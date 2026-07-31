"""
Self-contained chainage/RoW overlay rendering pipeline for the Dankuni-Andal
corridor. Ported from overlay_chainage_on_video_copy.py so gcp_dashboard has
no Python import dependency outside this folder -- only the geojson/DEM-cache
DATA paths below point elsewhere on disk, which is fine (they're data, not
code). Camera-model conventions (ENU frame, camera_basis yaw/pitch/roll
composition, pinhole projection) are unchanged from that script, so output
matches it exactly.

Two entry points matter to the rest of gcp_dashboard:
  - render_video(video_path, srt_path, output_path, correction, ...) -- the
    full DEM-draped render used for real deliverables (Generate video).
  - apply_correction / srt_lookup / CORRECTION_KEYS -- used by preview.py for
    the fast, flat-plane live preview and single-frame "Generate frame".
"""

import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------------------------------
# CONFIG -- geojson layers + drawing constants. Bundled inside this folder
# (not referenced from D:\video_generation\... anymore) so a clone onto a
# different machine brings them along automatically -- no per-machine setup.
# --------------------------------------------------------------------------

GEOJSON_DIR = str(Path(__file__).parent / "geojsons")
COLOR_MAGENTA = "255,0,255"
COLOR_CYAN = "255,255,0"
COLOR_RED = "0,0,255"
COLOR_YELLOW = "0,255,255"
COLOR_ORANGE = "0,140,255"
COLOR_BLACK = "0,0,0"
COLOR_WHITE = "255,255,255"

# Network-wide DFC master geometry (all sections/corridors) + the
# bridge-specific overlay, corrected/matched to this project's bridge list,
# plus district administrative boundaries (outline-only, no fill, no name/
# label logic of any kind -- see load_geometry_sources/
# DIST_BOUNDARY_COLOR_BGR_STR). Only these 6 files are active -- the old
# per-corridor land_boundary_*/structure_locations_* files are no longer
# wired in.
BRIDGES_LINES_PATH = str(Path(GEOJSON_DIR) / "Bridges_corrected_lines.geojson")
BRIDGES_POINTS_PATH = str(Path(GEOJSON_DIR) / "Bridges_corrected_points.geojson")
MASTER_LINES_PATH = str(Path(GEOJSON_DIR) / "DFCC_master_all_sections_Lines.geojson")
MASTER_POINTS_PATH = str(Path(GEOJSON_DIR) / "DFCC_master_all_sections_Points.geojson")
DIST_BOUNDARY_PATH = str(Path(GEOJSON_DIR) / "dist_dfcc.geojson")
DST_NAMES_PATH = str(Path(GEOJSON_DIR) / "dst_names.geojson")  # district-name WORD glyphs, as tiny
                                                                # MultiPolygon letterform outlines --
                                                                # rendered as plain white outlines (see
                                                                # DST_NAMES_COLOR_BGR_STR)
# EHT (extra-high-tension) transmission line crossings -- a single merged
# file with both LineString crossings and named Point labels, same shape as
# the Bridges_corrected_* pair above but in one file; parse_chainage_geojson
# already returns lines AND labels from any one file, so it's loaded the
# exact same way as BRIDGES_LINES_PATH/BRIDGES_POINTS_PATH (see
# load_geometry_sources) -- no new parsing/autocrop logic needed.
EHT_CROSSINGS_PATH = str(Path(GEOJSON_DIR) / "DFCC_EHT_Crossings_merged_edit.geojson")

BRIDGES_LINE_COLOR_BGR_STR = COLOR_ORANGE
EHT_CROSSINGS_LINE_COLOR_BGR_STR = COLOR_CYAN
EHT_LABEL_TEXT_COLOR_BGR = (0, 255, 255)  # yellow -- EHT crossing labels only, others stay white
# DFCC_master_all_sections_Lines.geojson lines are colored per-feature by
# their own `feature_type` property (see MASTER_LINE_COLOR_BY_FEATURE_TYPE)
# rather than one flat color for the whole file -- MASTER_LINE_COLOR_BGR_STR
# remains as the fallback for any feature_type not in that map (and is what
# the legend/map-layer swatch shows, since a single swatch can't represent
# multiple line colors).
MASTER_LINE_COLOR_BGR_STR = COLOR_MAGENTA
MASTER_LINE_COLOR_BY_FEATURE_TYPE = {
    'centerline': COLOR_RED,
    'tick': COLOR_RED,
    'ROW': COLOR_MAGENTA,
}
LINE_COLOR_BGR = MASTER_LINE_COLOR_BGR_STR  # kept for callers/legend that still read this name

DIST_BOUNDARY_COLOR_BGR_STR = COLOR_YELLOW
DIST_BOUNDARY_DASH_M = 15.0  # dotted district line: solid for this many meters, gap for the same

DST_NAMES_COLOR_BGR_STR = COLOR_BLACK  # dst_names.geojson word-glyph outlines, undotted
DST_NAMES_FILL_COLOR_BGR_STR = COLOR_WHITE  # glyph interior fill
DST_NAMES_FILL_ALPHA = 0.5

# DFCC_master_all_sections_Points.geojson has many point categories (its own
# feature_type property) beyond what should render as labels -- only chg
# (running chainage, e.g. "CH: 228+700") and structures (e.g. "Viaduct - 3")
# are shown; special_points (TTP/CTP tangent markers) etc are not.
MASTER_POINT_FEATURE_TYPES = ('chg', 'structures')

MAX_DISTANCE_M = 2000.0     # only consider chainage segments passing within this many meters of the drone
SENSOR_WIDTH_MM = 36.0      # assumed equivalent full-frame sensor width, for focal_len-to-pixel conversion
LINE_THICKNESS = 4
SMOOTH_WINDOW = 15          # frames (~0.5s) of telemetry smoothing to kill quantization jitter

LABEL_FONT_SCALE = 1.2
LABEL_MAX_DISTANCE_M = 700.0
LABEL_PULL_TO_CENTER = 0.0
LABEL_POINT_GAP_PX = 18
LABEL_HORIZONTAL_GAP_PX = 20  # clears the marker/line before the label box's own bg padding starts
POINT_MARKER_RADIUS_PX = 6
POINT_MARKER_OUTLINE_PX = 2
POINT_MARKER_COLOR_BGR = (255, 255, 255)
POINT_MARKER_OUTLINE_BGR = (0, 0, 0)
TOWER_MARKER_SCALE = 2.0  # draw_tower_marker's size relative to the plain dot's own dimensions
LABEL_BG_ALPHA = 0.55
LABEL_BG_COLOR_BGR = (20, 20, 20)
LABEL_WRAP_CHARS = 36

DISCLAIMER_TEXT = ("Disclaimer: This video is only for representational purposes, "
                   "the bridge and chainage locations may drift from "
                   "their original position.")
DISCLAIMER_FONT_SCALE = 0.8
DISCLAIMER_BG_ALPHA = 0.55
DISCLAIMER_WRAP_WIDTH_RATIO = 1.0

LEGEND_ENTRIES = [
    ("Centerline", MASTER_LINE_COLOR_BY_FEATURE_TYPE['centerline']),
    ("ROW", MASTER_LINE_COLOR_BY_FEATURE_TYPE['ROW']),
    ("Bridges / Structures", BRIDGES_LINE_COLOR_BGR_STR),
    ("EHT Crossings", EHT_CROSSINGS_LINE_COLOR_BGR_STR),
]
LEGEND_FONT_SCALE = 1.4
LEGEND_BG_ALPHA = 0.55

STRUCTURE_LABEL_OFFSET_M = 50.0
STRUCTURE_LABEL_GAP_M = 5.0

TERRAIN_OFFSET_M = 0.0
SRT_OFFSET_FRAMES = 0
OUTPUT_HEIGHT = 1080
SHOW_TELEMETRY_HUD = True
HUD_FONT_SCALE = 1.2
HUD_BG_ALPHA = 0.55
NEAR_PLANE_M = 1.0

# Final rendered videos' network destination -- \\145.145.51.51\2923 - EWDFC
# DPR Updation\03. Report\05. Drone Videography\2000km, reached on this
# Linux box through a local CIFS mount (see csv_rows.py/roma_csv_rows.py's
# own UNC_TO_LOCAL_MOUNTS, same convention, kept here too since those modules
# import render_core and a reverse import would be circular). A raw
# "\\host\share\..." string is NOT a valid path on Linux -- pathlib treats
# every backslash as a literal filename character, not a separator, so
# Path(...).mkdir() would silently create one garbage relative directory
# named "\\145.145.51.51\2923 ...\2000km" inside whatever the current
# working directory happens to be, instead of erroring -- this bit us once
# already (a batch run's renders wrote there before the mount below existed).
OUTPUT_BASE_DIR = Path("/home/geoint/network_storage_51/03. Report/05. Drone Videography/2000km")

# DEM: per-vertex ground elevation from SRTM (30m), so the overlay follows
# real terrain instead of one flat plane. Cache lives INSIDE this folder now
# (self-contained) rather than next to the original script.
USE_DEM = True
DEM_API_URL = "https://api.opentopodata.org/v1/srtm30m?locations={locations}"
DEM_CACHE_PATH = str(Path(__file__).parent / "dem_cache.json")

POSITION_ONLY_TEXT = ("Position-only telemetry: this drone's SRT has no gimbal yaw/pitch/roll, so the "
                      "chainage/RoW overlay could not be projected for this video. Showing GPS position only.")

CORRECTION_KEYS = ('yaw_offset_deg', 'pitch_offset_deg', 'roll_offset_deg',
                   'pos_offset_east_m', 'pos_offset_north_m', 'pos_offset_up_m')

# --- intro title card: applied to the first INTRO_SECONDS of EVERY rendered
# video (see build_intro_overlay / render_video), so the whole batch opens on
# the same template -- only the chainage range differs, computed per-video.
ASSETS_DIR = Path(__file__).parent / "assets"
AARVEE_LOGO_PATH = str(ASSETS_DIR / "aarvee_logo.png")
DFCCIL_LOGO_PATH = str(ASSETS_DIR / "DFCCIL_logo.png")
INTRO_SECONDS = 4.0
INTRO_TITLE_LINES = ["DFC East West Corridor", "Bhusaval Dankuni Section", "Alignment Video Walkthrough"]
INTRO_DATE_TEXT = "July 2026"
INTRO_FONT_DIR = Path("/usr/share/fonts/truetype/liberation")

# --------------------------------------------------------------------------
# GPU-accelerated video writing
# --------------------------------------------------------------------------

def _get_video_writer_codec(log=print):
    """Returns (fourcc_code, codec_name) tuple for video encoding."""
    log("Using OpenCV MPEG-4 encoding (mp4v)")
    return cv2.VideoWriter_fourcc(*"mp4v"), "MPEG-4 (mp4v)"


# --------------------------------------------------------------------------
# Post-render compression (ffmpeg + NVENC) -- cv2.VideoWriter above has no
# rate-control/quality knobs and mp4v is CPU-only and comparatively huge for
# the same visual quality, so every render is re-encoded to H.264 via
# ffmpeg's NVENC hardware encoder right after cv2.VideoWriter finishes (see
# render_one.py) -- decode+encode both happen on the GPU (-hwaccel cuda),
# fully separate silicon from the CUDA cores RoMa calibration uses, so this
# doesn't compete with calibration for GPU compute.
# --------------------------------------------------------------------------

COMPRESS_NVENC_PRESET = "p7"      # slowest/highest-quality NVENC preset
COMPRESS_NVENC_TUNE = "hq"
COMPRESS_NVENC_CQ = "26"          # constant-quality target (lower = better quality, bigger file)

# Consumer NVIDIA GPUs (this pipeline's GeForce cards, not datacenter Teslas)
# cap concurrent NVENC hardware-encode sessions at the DRIVER level -- around
# 3-8 depending on driver/patch, regardless of VRAM headroom. batch_roma_
# calibration.py launches up to --batch-size render_one.py subprocesses at
# once (e.g. 50), and each one calls compress_video_nvenc the moment ITS OWN
# render finishes -- with no limiter, renders finishing in a cluster would
# fire off dozens of simultaneous ffmpeg NVENC calls, blowing past the
# session cap (ffmpeg then errors out or the driver/GPU wedges).
#
# This is a cross-PROCESS limit (each render_one.py is a separate OS
# process, not a thread of this one), so an in-process threading.Semaphore
# can't gate it -- instead this claims one of NVENC_MAX_CONCURRENT lock
# files (flock, blocking) for the duration of the ffmpeg call, release on
# exit. Safe if a process dies mid-encode: flock releases automatically when
# the fd closes (process exit), no stale-lock cleanup needed.
NVENC_MAX_CONCURRENT = 3
_NVENC_LOCK_DIR = Path(__file__).parent / ".nvenc_locks"


def _acquire_nvenc_slot():
    _NVENC_LOCK_DIR.mkdir(exist_ok=True)
    for i in range(NVENC_MAX_CONCURRENT):
        fd = open(_NVENC_LOCK_DIR / f"slot_{i}.lock", "w")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            fd.close()
    # Every slot busy -- block on slot 0 until whoever holds it releases.
    fd = open(_NVENC_LOCK_DIR / "slot_0.lock", "w")
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def compress_video_nvenc(video_path, log=print):
    """Re-encodes `video_path` in place to H.264 via ffmpeg's NVENC hardware
    encoder (GPU decode AND encode), REPLACING the original file with the
    compressed one on success. Encodes to a temp path first and os.replace's
    over the original only once ffmpeg exits cleanly -- so a crashed/killed
    ffmpeg run never leaves a half-written file at the expected output path,
    and the original survives untouched if compression fails for any reason
    (ffmpeg missing, no NVENC-capable GPU, etc -- logged as a warning, not
    raised, since a slightly larger mp4v file is still a usable deliverable).

    Audio is passed through uncopied (-c:a copy) -- there is none in these
    renders (see render_video: OpenCV writes video-only), so this is a no-op
    in practice, kept only for parity with a source that does carry audio."""
    video_path = Path(video_path)
    if shutil.which("ffmpeg") is None:
        log("  WARNING: ffmpeg not found on PATH -- skipping compression, keeping raw render as-is")
        return video_path

    tmp_path = video_path.with_name(f"{video_path.stem}.compressing{video_path.suffix}")
    command = [
        "ffmpeg", "-y",
        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
        "-i", str(video_path),
        "-c:v", "h264_nvenc",
        "-preset", COMPRESS_NVENC_PRESET,
        "-tune", COMPRESS_NVENC_TUNE,
        "-rc", "vbr",
        "-cq", COMPRESS_NVENC_CQ,
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(tmp_path),
    ]
    slot_fd = _acquire_nvenc_slot()
    try:
        original_mb = video_path.stat().st_size / (1024 * 1024)
        subprocess.run(command, check=True, capture_output=True, text=True)
        compressed_mb = tmp_path.stat().st_size / (1024 * 1024)
        os.replace(tmp_path, video_path)  # atomic on the same filesystem -- no half-written output
        reduction = (original_mb - compressed_mb) / original_mb * 100 if original_mb > 0 else 0.0
        log(f"  Compressed (NVENC h264, cq={COMPRESS_NVENC_CQ}): "
            f"{original_mb:.1f} MB -> {compressed_mb:.1f} MB ({reduction:+.1f}%)")
    except subprocess.CalledProcessError as e:
        tmp_path.unlink(missing_ok=True)
        log(f"  WARNING: NVENC compression failed ({e.stderr.strip().splitlines()[-1] if e.stderr else e}); "
            f"keeping raw mp4v render as-is")
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        log(f"  WARNING: NVENC compression failed ({e}); keeping raw mp4v render as-is")
    finally:
        fcntl.flock(slot_fd, fcntl.LOCK_UN)
        slot_fd.close()
    return video_path


def get_output_path(video_path, suffix="_overlaid_1080p", output_base_dir=None):
    """Generates output path in local directory instead of network location.

    Args:
        video_path: original video file path
        suffix: filename suffix (e.g., "_overlaid_1080p" or "_test_clip")
        output_base_dir: base output directory (defaults to OUTPUT_BASE_DIR)

    Returns:
        Path object for output file
    """
    if output_base_dir is None:
        output_base_dir = OUTPUT_BASE_DIR
    output_base_dir = Path(output_base_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)
    return output_base_dir / f"{Path(video_path).stem}{suffix}.mp4"


# --------------------------------------------------------------------------
# SRT parsing
# --------------------------------------------------------------------------

SRT_PATTERN = re.compile(
    r'FrameCnt:\s*(\d+).*?([\d\-]+) ([\d:\.]+).*?'
    r'\[focal_len:\s*([\d\.]+)\]\s*\[dzoom_ratio:\s*([\d\.]+)[^\]]*\][,]?\s*'
    r'\[latitude:\s*([\-\d\.]+)\]\s*\[longitude:\s*([\-\d\.]+)\]\s*'
    r'\[rel_alt:\s*([\-\d\.]+)\s+abs_alt:\s*([\-\d\.]+)\]\s*'
    r'\[gb_yaw:\s*([\-\d\.]+)\s+gb_pitch:\s*([\-\d\.]+)\s+gb_roll:\s*([\-\d\.]+)\]',
    re.S
)

# Consumer-line DJI drones (Mavic 2 Pro, Air 2S) emit GPS/altitude but no
# gimbal orientation block. has_orientation() below detects this so the
# caller can fall back to render_position_only().
SRT_PATTERN_NO_ORIENTATION = re.compile(
    r'FrameCnt:\s*(\d+).*?([\d\-]+) ([\d:\.]+).*?'
    r'\[focal_len:\s*([\d\.]+)\]\s*'
    r'\[latitude:\s*([\-\d\.]+)\]\s*\[longitude:\s*([\-\d\.]+)\]\s*'
    r'\[rel_alt:\s*([\-\d\.]+)\s+abs_alt:\s*([\-\d\.]+)\]',
    re.S
)


def parse_srt(srt_path):
    text = Path(srt_path).read_text(encoding='utf-8')
    blocks = re.split(r'\n\s*\n', text.strip())
    records = {}
    for b in blocks:
        m = SRT_PATTERN.search(b)
        if m:
            frame = int(m.group(1))
            records[frame] = {
                'focal_len': float(m.group(4)), 'dzoom_ratio': float(m.group(5)),
                'lat': float(m.group(6)), 'lon': float(m.group(7)),
                'rel_alt': float(m.group(8)), 'abs_alt': float(m.group(9)),
                'yaw': float(m.group(10)), 'pitch': float(m.group(11)), 'roll': float(m.group(12)),
            }
            continue
        m = SRT_PATTERN_NO_ORIENTATION.search(b)
        if m:
            frame = int(m.group(1))
            records[frame] = {
                'focal_len': float(m.group(4)), 'dzoom_ratio': 1.0,
                'lat': float(m.group(5)), 'lon': float(m.group(6)),
                'rel_alt': float(m.group(7)), 'abs_alt': float(m.group(8)),
            }
    return records


def has_orientation(records):
    return bool(records) and 'yaw' in next(iter(records.values()))


def _moving_average(x, window):
    if window <= 1 or len(x) < 3:
        return x
    w = min(window | 1, len(x) if len(x) % 2 == 1 else len(x) - 1)
    pad = w // 2
    xp = np.pad(x, pad, mode='edge')
    return np.convolve(xp, np.ones(w) / w, mode='valid')


def smooth_srt_records(records, window):
    if window <= 1 or len(records) < 3:
        return records
    frames = sorted(records.keys())

    def series(key):
        return np.array([records[f][key] for f in frames], dtype=np.float64)

    fields = {}
    for key in ('lat', 'lon', 'rel_alt', 'abs_alt', 'pitch', 'roll', 'focal_len', 'dzoom_ratio'):
        fields[key] = _moving_average(series(key), window)
    # yaw must be unwrapped across the +/-180 boundary before averaging
    fields['yaw'] = _moving_average(np.degrees(np.unwrap(np.radians(series('yaw')))), window)

    return {f: {k: float(v[i]) for k, v in fields.items()} for i, f in enumerate(frames)}


def srt_lookup(records, frame, srt_offset_frames=0):
    """video frame (0-based) -> SRT FrameCnt (1-based) convention."""
    key = int(frame) + 1 + srt_offset_frames
    return records.get(key) or records[min(records, key=lambda k: abs(k - key))]


def apply_correction(rec, correction):
    """correction = (dyaw, dpitch, droll, de, dn, du). Same formulas as
    render_video()'s bulk offset-application block, for a single record."""
    dyaw, dpitch, droll, de, dn, du = correction
    r2 = dict(rec)
    r2['yaw'] = rec['yaw'] + dyaw
    r2['pitch'] = rec['pitch'] + dpitch
    r2['roll'] = rec['roll'] + droll
    r2['lat'] = rec['lat'] + dn / 111320.0
    r2['lon'] = rec['lon'] + de / (111320.0 * math.cos(math.radians(r2['lat'])))
    r2['abs_alt'] = rec['abs_alt'] + du
    r2['rel_alt'] = rec['rel_alt'] + du  # ground datum (abs_alt - rel_alt) unchanged
    return r2


# --------------------------------------------------------------------------
# GeoJSON parsing (KML/KMZ dropped -- every CONFIG layer above is .geojson)
# --------------------------------------------------------------------------

def _clean_label_text(text):
    return re.sub(r'\s+', ' ', text).strip()


def parse_chainage_geojson(path, point_filter=None):
    """LineString/MultiLineString features -> polylines; named Point features
    (e.g. "CH: 496+500") -> (name, lon, lat) label tuples.

    point_filter: optional callable(properties_dict) -> bool. When given,
    only Point features whose properties pass this check become labels --
    e.g. DFCC_master_all_sections_Points.geojson has far more point
    categories (chg/special_points/structures/etc, via its own
    feature_type property) than should actually render as labels.

    Returns (lines, labels, line_feature_types) -- line_feature_types[i] is
    feature i's own `feature_type` property value (or None if absent), same
    length/order as `lines`, so callers can color lines by feature_type
    (see load_geometry_sources) instead of one flat color per source file."""
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    lines, labels, line_feature_types = [], [], []

    def add_line(coords, feature_type):
        pts = [(float(c[0]), float(c[1])) for c in coords
               if len(c) >= 2 and c[0] != 0 and c[1] != 0]
        if len(pts) >= 2:
            lines.append(pts)
            line_feature_types.append(feature_type)

    for feat in data.get('features', []):
        geom = feat.get('geometry') or {}
        gtype = geom.get('type')
        coords = geom.get('coordinates')
        if not coords:
            continue
        props = feat.get('properties') or {}
        if gtype == 'LineString':
            add_line(coords, props.get('feature_type'))
        elif gtype == 'MultiLineString':
            for part in coords:
                add_line(part, props.get('feature_type'))
        elif gtype == 'Point':
            if point_filter is not None and not point_filter(props):
                continue
            name = props.get('name') or props.get('Name')
            if name and len(coords) >= 2:
                labels.append((_clean_label_text(str(name)), float(coords[0]), float(coords[1])))

    return lines, labels, line_feature_types


def _dash_ring(pts, dash_m):
    """Splits a closed ring's perimeter into alternating dash_m-long ON/OFF
    stretches (walked along the actual ring, not straight-line chords),
    returning only the ON stretches as separate short polylines -- so the
    ring renders dotted once each ON stretch becomes its own entry in
    `lines` and gets drawn by the existing per-frame segment pipeline
    unchanged (a gap is simply a stretch with no line data at all, not a
    styling flag on a continuous line)."""
    if len(pts) < 2 or dash_m <= 0:
        return [pts]

    on = True
    dist_in_stretch = 0.0
    current_dash = [pts[0]]
    dashes = []
    cursor = pts[0]

    ring = pts + [pts[0]]  # walk all the way back to the start, closing the ring
    for i in range(1, len(ring)):
        seg_end = ring[i]
        seg_len_m = haversine(cursor[1], cursor[0], seg_end[1], seg_end[0])
        while seg_len_m > 0:
            step_m = min(dash_m - dist_in_stretch, seg_len_m)
            frac = step_m / seg_len_m
            next_pt = (cursor[0] + (seg_end[0] - cursor[0]) * frac,
                       cursor[1] + (seg_end[1] - cursor[1]) * frac)
            if on:
                current_dash.append(next_pt)
            dist_in_stretch += step_m
            seg_len_m -= step_m
            cursor = next_pt
            if dist_in_stretch >= dash_m - 1e-9:
                if on and len(current_dash) >= 2:
                    dashes.append(current_dash)
                on = not on
                current_dash = [cursor] if on else None
                dist_in_stretch = 0.0
    if on and current_dash and len(current_dash) >= 2:
        dashes.append(current_dash)
    return dashes


def parse_boundary_lines_only(path, dash_m=None):
    """District/state administrative-boundary geojson (Polygon/MultiPolygon
    features) -> boundary_rings, for OUTLINE-ONLY rendering (no fill, no
    name/point-in-polygon tracking of any kind -- just draws the lines).

    dash_m is None -> every ring (exterior + holes) as one continuous
    polyline. dash_m set -> each ring is first split into alternating
    dash_m-long ON/OFF stretches (_dash_ring) and only the ON stretches
    become separate polylines, so the boundary renders dotted. Either way,
    in the exact (lines) shape parse_chainage_geojson returns, so it
    concatenates straight into load_geometry_sources' existing lines/
    line_colors arrays and draws through the current per-frame segment
    pipeline unchanged."""
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    boundary_rings = []

    for feat in data.get('features', []):
        geom = feat.get('geometry') or {}
        gtype = geom.get('type')
        coords = geom.get('coordinates')
        if not coords:
            continue

        if gtype == 'Polygon':
            polys = [coords]
        elif gtype == 'MultiPolygon':
            polys = coords
        else:
            continue

        for poly in polys:
            for ring in poly:
                pts = [(float(c[0]), float(c[1])) for c in ring if len(c) >= 2]
                if len(pts) >= 3:
                    if dash_m:
                        boundary_rings.extend(_dash_ring(pts, dash_m))
                    else:
                        boundary_rings.append(pts)

    return boundary_rings


def parse_boundary_fill_polygons(path):
    """District/state administrative-boundary geojson (Polygon/MultiPolygon
    features) -> a list of polygon-parts, each itself a list of rings
    ([(lon, lat), ...] exterior first, then any holes) -- for FILL
    rendering (draw_glyph_fills), where exterior + holes of the SAME part
    must be passed to cv2.fillPoly TOGETHER in one call for the holes to be
    correctly punched out (verified: fillPoly uses even-odd fill across
    multiple contours in a single call). Completely separate from
    parse_boundary_lines_only's flattened, per-ring outline segments."""
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    fill_polygons = []

    for feat in data.get('features', []):
        geom = feat.get('geometry') or {}
        gtype = geom.get('type')
        coords = geom.get('coordinates')
        if not coords:
            continue

        if gtype == 'Polygon':
            polys = [coords]
        elif gtype == 'MultiPolygon':
            polys = coords
        else:
            continue

        for poly in polys:
            rings = []
            for ring in poly:
                pts = [(float(c[0]), float(c[1])) for c in ring if len(c) >= 2]
                if len(pts) >= 3:
                    rings.append(pts)
            if rings:
                fill_polygons.append(rings)

    return fill_polygons


# --------------------------------------------------------------------------
# DEM elevation lookup (SRTM via web API, cached locally)
# --------------------------------------------------------------------------

def _dem_key(lat, lon):
    return f"{lat:.4f},{lon:.4f}"  # ~11m grid, finer than SRTM's 30m posting


# Guards the read-check-fetch-write sequence in fetch_dem_elevations(), keyed
# per cache_path (different callers use different DEM caches -- e.g.
# synth_render.py's testing/dem_cache_test.json vs this module's own
# dem_cache.json -- so a lock per path, not one global lock, avoids
# serializing unrelated caches against each other). Needed once multiple
# videos can be calibrated concurrently (see batch_roma_calibration.py):
# without this, two threads could both read the same "before" cache state,
# each fetch their own missing points, and whichever writes last would
# silently discard the other's newly-fetched points (lost update) -- or,
# on some filesystems, one thread's read could race a torn write and see
# corrupt/truncated JSON.
_dem_cache_locks = {}
_dem_cache_locks_guard = threading.Lock()

# Global (process-wide, not per-thread) rate limit on live DEM API calls --
# OpenTopoData's free tier rate-limits (HTTP 429) under sustained use (see
# synth_render.py's _dem_interpolator, which already has a fallback for
# this). Multiple calibration threads share this one lock+timestamp so the
# aggregate request rate stays the same as a single-threaded run instead of
# being multiplied by however many videos are being calibrated concurrently.
_dem_fetch_rate_lock = threading.Lock()
_dem_last_fetch_time = [0.0]
DEM_FETCH_DELAY_S = 1.1


def _dem_cache_lock_for(cache_path):
    with _dem_cache_locks_guard:
        lock = _dem_cache_locks.get(cache_path)
        if lock is None:
            lock = threading.Lock()
            _dem_cache_locks[cache_path] = lock
        return lock


def fetch_dem_elevations(coords, cache_path=DEM_CACHE_PATH, api_url=DEM_API_URL):
    """Returns {key -> elevation_m or None}. Only points missing from the
    local cache are queried (100/request, rate-limited to 1 req/s across
    ALL callers, not per-call -- see _dem_fetch_rate_lock).

    The whole read-check-fetch-write sequence is held under a lock keyed to
    `cache_path`, so concurrent callers targeting the same cache file (e.g.
    two videos calibrating at once) don't race each other's read of the
    "before" state or the final write."""
    cpath = Path(cache_path)
    with _dem_cache_lock_for(cache_path):
        cache = {}
        if cpath.exists():
            try:
                cache = json.loads(cpath.read_text(encoding='utf-8'))
            except (json.JSONDecodeError, OSError):
                pass

        todo = sorted({_dem_key(lat, lon) for lat, lon in coords} - set(cache))
        if todo:
            BATCH = 100
            for b in range(0, len(todo), BATCH):
                batch = todo[b:b + BATCH]
                url = api_url.format(locations='|'.join(batch))
                with _dem_fetch_rate_lock:
                    wait = DEM_FETCH_DELAY_S - (time.time() - _dem_last_fetch_time[0])
                    if wait > 0:
                        time.sleep(wait)
                    with urllib.request.urlopen(url, timeout=60) as resp:
                        data = json.loads(resp.read().decode('utf-8'))
                    _dem_last_fetch_time[0] = time.time()
                for key, res in zip(batch, data['results']):
                    elev = res.get('elevation')
                    cache[key] = float(elev) if elev is not None else None
            # Atomic write (temp file + os.replace) -- a direct write_text()
            # can be read mid-write by a concurrent caller of a DIFFERENT
            # cache_path's lock... no, same cache_path is already excluded
            # by the lock above; this guards instead against any reader
            # that doesn't go through this same lock (e.g. a future direct
            # read elsewhere) ever seeing a partially-written file.
            tmp = cpath.with_name(cpath.name + f".tmp{os.getpid()}_{threading.get_ident()}")
            tmp.write_text(json.dumps(cache), encoding='utf-8')
            os.replace(tmp, cpath)
        return cache


# --------------------------------------------------------------------------
# Camera geometry
# --------------------------------------------------------------------------

def enu_offset(lat0, lon0, lat, lon):
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))
    return (lon - lon0) * m_per_deg_lon, (lat - lat0) * m_per_deg_lat


def camera_basis(yaw_deg, pitch_deg, roll_deg):
    """Returns (forward, up, right) unit vectors in ENU world coordinates."""
    yaw, pitch, roll = math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg)

    D_yaw = np.array([math.sin(yaw), math.cos(yaw), 0.0])
    R_yaw = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
    Up0 = np.array([0.0, 0.0, 1.0])

    D = D_yaw * math.cos(pitch) + Up0 * math.sin(pitch)
    U = Up0 * math.cos(pitch) - D_yaw * math.sin(pitch)
    R = R_yaw

    if abs(roll_deg) > 1e-6:
        R_new = R * math.cos(roll) + np.cross(D, R) * math.sin(roll)
        U_new = U * math.cos(roll) + np.cross(D, U) * math.sin(roll)
        R, U = R_new, U_new

    return D, U, R


def project_point(drone, lon, lat, ground_elev, img_w, img_h, sensor_w_mm):
    east, north = enu_offset(drone['lat'], drone['lon'], lat, lon)
    up = ground_elev - drone['abs_alt']
    P = np.array([east, north, up])

    D, U, R = camera_basis(drone['yaw'], drone['pitch'], drone['roll'])
    Z_cam = float(np.dot(P, D))
    if Z_cam <= 1.0:
        return None
    X_cam, Y_cam = float(np.dot(P, R)), float(np.dot(P, U))

    eff_focal = drone['focal_len'] * drone['dzoom_ratio']
    fx = fy = (img_w * eff_focal) / sensor_w_mm
    cx, cy = img_w / 2.0, img_h / 2.0
    return cx + fx * (X_cam / Z_cam), cy - fy * (Y_cam / Z_cam)


def make_camera(drone, img_w, img_h, sensor_w_mm):
    D, U, R = camera_basis(drone['yaw'], drone['pitch'], drone['roll'])
    eff_focal = drone['focal_len'] * drone['dzoom_ratio']
    fx = (img_w * eff_focal) / sensor_w_mm
    return {'D': D, 'U': U, 'R': R, 'fx': fx, 'cx': img_w / 2.0, 'cy': img_h / 2.0}


def project_segment(cam, P1, P2):
    """Clips a 3D segment at the near plane instead of dropping it, so long
    segments passing under/behind the drone still draw their visible part."""
    z1, z2 = float(P1 @ cam['D']), float(P2 @ cam['D'])
    if z1 <= NEAR_PLANE_M and z2 <= NEAR_PLANE_M:
        return None
    if z1 <= NEAR_PLANE_M or z2 <= NEAR_PLANE_M:
        t = (NEAR_PLANE_M - z1) / (z2 - z1)
        Pc = P1 + t * (P2 - P1)
        if z1 <= NEAR_PLANE_M:
            P1, z1 = Pc, NEAR_PLANE_M
        else:
            P2, z2 = Pc, NEAR_PLANE_M

    def to_px(P, z):
        x, y = float(P @ cam['R']), float(P @ cam['U'])
        return (cam['cx'] + cam['fx'] * x / z, cam['cy'] - cam['fx'] * y / z)

    return to_px(P1, z1), to_px(P2, z2)


def project_segments_batch(cam, P1, P2):
    """Vectorized equivalent of calling project_segment(cam, P1[i], P2[i]) for
    every row -- same near-plane clip + pinhole projection math, but done as
    array ops across all N segments in one frame instead of a Python-level
    loop calling a scalar function per segment (the per-frame hot path in
    render_video, where N is in the thousands and this runs once per frame).

    P1, P2: (N, 3) arrays of segment endpoints in the camera-centered ENU
    frame (i.e. drone position already subtracted out).

    Returns (visible, x1, y1, x2, y2): `visible` is a (N,) bool mask (False
    where the whole segment is behind the near plane, matching
    project_segment returning None); the coordinate arrays are only
    meaningful where visible is True."""
    z1, z2 = P1 @ cam['D'], P2 @ cam['D']
    visible = (z1 > NEAR_PLANE_M) | (z2 > NEAR_PLANE_M)

    # Clip the near-plane-crossing endpoint onto the near plane, same as the
    # scalar version's `Pc = P1 + t * (P2 - P1)`. Segments fully in front of
    # (or fully behind) the near plane are unaffected by this (t is only
    # applied where used below).
    denom = np.where(z2 != z1, z2 - z1, 1.0)  # avoid /0; result unused where z1==z2 and both clipped
    t = (NEAR_PLANE_M - z1) / denom
    Pc = P1 + t[:, None] * (P2 - P1)

    clip1 = z1 <= NEAR_PLANE_M
    clip2 = (~clip1) & (z2 <= NEAR_PLANE_M)
    P1c = np.where(clip1[:, None], Pc, P1)
    z1c = np.where(clip1, NEAR_PLANE_M, z1)
    P2c = np.where(clip2[:, None], Pc, P2)
    z2c = np.where(clip2, NEAR_PLANE_M, z2)

    x1, y1 = P1c @ cam['R'], P1c @ cam['U']
    x2, y2 = P2c @ cam['R'], P2c @ cam['U']
    px1 = cam['cx'] + cam['fx'] * x1 / z1c
    py1 = cam['cy'] - cam['fx'] * y1 / z1c
    px2 = cam['cx'] + cam['fx'] * x2 / z2c
    py2 = cam['cy'] - cam['fx'] * y2 / z2c
    return visible, px1, py1, px2, py2


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def build_segment_index(lines):
    """Flattens polylines into per-SEGMENT endpoint arrays so a long segment
    passing near/under the drone survives distance filtering even when both
    its endpoints are far away."""
    lon1, lat1, lon2, lat2, line_ids = [], [], [], [], []
    for line_id, pts in enumerate(lines):
        for (a_lon, a_lat), (b_lon, b_lat) in zip(pts[:-1], pts[1:]):
            lon1.append(a_lon); lat1.append(a_lat)
            lon2.append(b_lon); lat2.append(b_lat)
            line_ids.append(line_id)
    return (np.array(lon1), np.array(lat1), np.array(lon2), np.array(lat2),
            np.array(line_ids, dtype=np.int64))


def label_point_side(px, py, seg_px1, seg_py1, seg_px2, seg_py2):
    """True if (px, py) sits to the RIGHT (screen-space, larger x) of the
    nearest reference-line segment -- i.e. pulling a multi-line label box
    further left would cross the line, so it should extend right instead.

    seg_px1/py1/px2/py2: already-projected screen coords of this frame's
    VISIBLE reference-line segments (e.g. the red centerline/structures
    layer) -- the same per-frame projection the main overlay draw already
    computes, not reprojected here. Picks the single nearest segment by
    point-to-segment distance, then uses the sign of the 2D cross product
    of (segment direction) x (point - segment start) to tell which side
    the point is on. Falls back to True (right) if no reference segments
    are visible this frame -- matches this codebase's default of anchoring
    new labels to the right of their marker dot."""
    if len(seg_px1) == 0:
        return True

    dx, dy = seg_px2 - seg_px1, seg_py2 - seg_py1
    wx, wy = px - seg_px1, py - seg_py1
    seg_len_sq = np.maximum(dx * dx + dy * dy, 1e-9)
    t = np.clip((wx * dx + wy * dy) / seg_len_sq, 0.0, 1.0)
    nearest_x, nearest_y = seg_px1 + t * dx, seg_py1 + t * dy
    dist_sq = (px - nearest_x) ** 2 + (py - nearest_y) ** 2
    i = int(np.argmin(dist_sq))

    cross = dx[i] * wy[i] - dy[i] * wx[i]
    return cross < 0  # screen y grows downward, so this sign = point right of segment direction


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

def _wrap_text(text, max_chars):
    words = text.split()
    lines, cur = [], ''
    for w in words:
        if cur and len(cur) + 1 + len(w) > max_chars:
            lines.append(cur); cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        lines.append(cur)
    return lines or [text]


BRIDGE_TYPE_KEYWORDS = ('RCC', 'PSC', 'Composite', 'OWG', 'OCW', 'ROR')

_BRIDGE_TYPE_PATTERN = re.compile(r'\b(?:' + '|'.join(BRIDGE_TYPE_KEYWORDS) + r')\b')


def split_label_lines(name, multi_line=True):
    """'CH: 0+826.954 Br. No. : 0/6 Drain + BT Road RCC Box RUB 2x 5 x 4'
    (post-whitespace-collapse) -> three lines:
        'CH: 0+826.954'
        'Br. No. : 0/6 Drain + BT Road'
        'RCC Box RUB 2x 5 x 4'
    Falls back to a CH:-line + one description line if no recognized bridge-
    type keyword (BRIDGE_TYPE_KEYWORDS) is found -- e.g. "...Bow String
    Girder ROB..." labels, which use none of them. Anything not starting
    with 'CH:' stays a single unwrapped line, unchanged from before.

    multi_line=False skips the CH:/Br. No.:/<type> split entirely and
    returns the name as-is (single line) -- for label sources whose "name"
    is already meant to be shown plainly, e.g.
    DFCC_master_all_sections_Points.geojson's chg/structures labels
    ("CH: 228+700", "Viaduct - 3").

    multi_line="eht" is EHT_CROSSINGS_PATH's own 2-line split: a fixed
    "HT WIRE CROSSING (## KV)" header line, with the raw chainage (the
    "CH"/"KM"/':' labels stripped out since a chainage figure is
    self-evident here) on line 2 -- e.g. 'KM CH: 312+951.15(400Kv)' ->
        'HT WIRE CROSSING (400 KV)'
        '312+951.15'
    Falls back to the name as one line if no kv value can be found."""
    if multi_line == "eht":
        clean = ' '.join(name.split())
        kv_match = re.search(r'(\d+)\s*[kK][vV]', clean)
        if not kv_match:
            return [clean]
        before_kv = clean[:kv_match.start()].rsplit('(', 1)[0]
        chainage = re.sub(r'^\s*(CH|KM)\s*[\s:]*(CH|KM)?[\s:]*', '', before_kv, flags=re.IGNORECASE).strip()
        return [f"HT WIRE CROSSING ({kv_match.group(1)} KV)", chainage or clean]
    if not multi_line:
        return [name]
    clean = ' '.join(name.split())
    m = re.match(r'(CH:\s*[\-\d.+]+)\s+(Br\.\s*No\.\s*:.*)$', clean)
    if not m:
        return [name]
    chainage_line, rest = m.group(1), m.group(2)

    kw_match = _BRIDGE_TYPE_PATTERN.search(rest)
    if not kw_match:
        return [chainage_line] + _wrap_text(rest, LABEL_WRAP_CHARS)

    desc_line = rest[:kw_match.start()].rstrip()
    type_line = rest[kw_match.start():].strip()
    return [chainage_line, desc_line] + _wrap_text(type_line, LABEL_WRAP_CHARS)


def draw_tower_marker(canvas, x, y):
    """A small procedural pylon/powerline-tower glyph (outline + fill, same
    black-outline/white-fill treatment as draw_point_marker's dot) -- used
    for EHT_CROSSINGS_PATH points instead of the plain dot, so a transmission
    line crossing reads as a tower at a glance rather than a generic marker.
    2x the size of draw_point_marker's plain dot (see TOWER_MARKER_SCALE)."""
    h = int(round(POINT_MARKER_RADIUS_PX * 3 * TOWER_MARKER_SCALE))
    top_w = int(round(POINT_MARKER_RADIUS_PX * TOWER_MARKER_SCALE))
    base_w = int(round(POINT_MARKER_RADIUS_PX * 2 * TOWER_MARKER_SCALE))
    top_y, base_y = y - h, y
    pts = np.array([
        [x - top_w, top_y], [x + top_w, top_y],
        [x + base_w, base_y], [x - base_w, base_y],
    ], dtype=np.int32)
    cv2.polylines(canvas, [pts], isClosed=True, color=POINT_MARKER_OUTLINE_BGR,
                  thickness=POINT_MARKER_OUTLINE_PX + 1, lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts], POINT_MARKER_COLOR_BGR, cv2.LINE_AA)
    # cross-braces, mirroring a lattice tower's silhouette
    for frac in (0.35, 0.65):
        yy = int(top_y + frac * h)
        span = int(top_w + frac * (base_w - top_w))
        cv2.line(canvas, (x - span, yy), (x + span, yy), POINT_MARKER_OUTLINE_BGR, 1, cv2.LINE_AA)
    cv2.circle(canvas, (x, base_y), int(round(2 * TOWER_MARKER_SCALE)), POINT_MARKER_OUTLINE_BGR, -1, cv2.LINE_AA)


def draw_point_marker(canvas, x, y, marker_kind="dot"):
    if marker_kind == "tower":
        draw_tower_marker(canvas, x, y)
        return
    cv2.circle(canvas, (x, y), POINT_MARKER_RADIUS_PX + POINT_MARKER_OUTLINE_PX,
               POINT_MARKER_OUTLINE_BGR, -1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), POINT_MARKER_RADIUS_PX, POINT_MARKER_COLOR_BGR, -1, cv2.LINE_AA)


def draw_label(canvas, name, lx, ly, frame_w, frame_h, placed=None, label_on_right=False, multi_line=True,
               text_color_bgr=(255, 255, 255)):
    """`placed`: per-frame list of already-drawn structure-label rects; a new
    box that would overlap one is pushed straight down until it clears.

    `label_on_right`: multi-line labels default to sitting left of the anchor
    point (`lx`, just right of the marker dot) -- correct for a west->east
    flight, where the rail line/marker sits to the label's right. A flight
    flown in reverse (east->west) needs this mirrored so the box doesn't
    overlap the line: pass True to keep the box anchored at `lx` (right of
    the dot) instead of pulling it left by its own width.

    `multi_line`: False for label sources that should always render as a
    single plain line, "eht" for EHT_CROSSINGS_PATH's 2-line "HT WIRE
    CROSSING (## KV)" / chainage split (see split_label_lines).

    `text_color_bgr`: defaults to white; EHT_CROSSINGS_PATH labels pass
    EHT_LABEL_TEXT_COLOR_BGR (yellow) instead -- see the render loop."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_lines = split_label_lines(name, multi_line=multi_line)
    sizes = [cv2.getTextSize(t, font, LABEL_FONT_SCALE, 2) for t in text_lines]
    th_max = max(th for (_, th), _ in sizes)
    bl_max = max(bl for _, bl in sizes)
    line_h = th_max + bl_max + 6
    box_w = max(tw for (tw, _), _ in sizes)
    box_pad = 8

    if len(text_lines) > 1:
        if not label_on_right:
            lx = max(lx - box_w, box_pad)
        if placed is not None:
            rx1, rx2 = lx - box_pad, lx + box_w + box_pad
            ry1 = ly - th_max - box_pad
            block_h = (len(text_lines) - 1) * line_h + th_max + bl_max + 2 * box_pad
            moved = True
            while moved:
                moved = False
                for px1, py1, px2, py2 in placed:
                    if rx1 < px2 and rx2 > px1 and ry1 < py2 and ry1 + block_h > py1:
                        ry1 = py2 + 4
                        moved = True
            ly = ry1 + box_pad + th_max
            placed.append((rx1, ry1, rx2, ry1 + block_h))

    if LABEL_BG_ALPHA > 0:
        top = ly - th_max
        bottom = ly + (len(text_lines) - 1) * line_h + bl_max
        bx1, by1 = max(lx - box_pad, 0), max(top - box_pad, 0)
        bx2, by2 = min(lx + box_w + box_pad, frame_w), min(bottom + box_pad, frame_h)
        if bx2 > bx1 and by2 > by1:
            roi = canvas[by1:by2, bx1:bx2]
            box = np.empty_like(roi); box[:] = LABEL_BG_COLOR_BGR
            canvas[by1:by2, bx1:bx2] = cv2.addWeighted(roi, 1.0 - LABEL_BG_ALPHA, box, LABEL_BG_ALPHA, 0)

    for i, t in enumerate(text_lines):
        cv2.putText(canvas, t, (lx, ly + i * line_h), font, LABEL_FONT_SCALE, text_color_bgr, 2, cv2.LINE_AA)


def _wrap_text_px(text, font, scale, thickness, max_width):
    lines, cur = [], ''
    for word in text.split():
        candidate = f"{cur} {word}" if cur else word
        width = cv2.getTextSize(candidate, font, scale, thickness)[0][0]
        if cur and width > max_width:
            lines.append(cur); cur = word
        else:
            cur = candidate
    if cur:
        lines.append(cur)
    return lines or [text]


def draw_disclaimer(canvas, frame_w, frame_h, text=None):
    """Returns the box's top y so callers can stack the legend above it."""
    margin = max(24, frame_w // 80)
    text = DISCLAIMER_TEXT if text is None else text
    if not text:
        return frame_h - margin

    font, thickness, scale = cv2.FONT_HERSHEY_SIMPLEX, 2, DISCLAIMER_FONT_SCALE
    pad_x, pad_y = 12, 10
    max_text_w = int(frame_w * DISCLAIMER_WRAP_WIDTH_RATIO)
    lines = _wrap_text_px(text, font, scale, thickness, max_text_w)
    sizes = [cv2.getTextSize(line, font, scale, thickness) for line in lines]
    text_w = max(tw for (tw, _), _ in sizes)
    text_h = max(th for (_, th), _ in sizes)
    baseline = max(bl for _, bl in sizes)
    line_h = text_h + baseline + 6

    box_w = text_w + 2 * pad_x
    box_h = len(lines) * line_h - 6 + 2 * pad_y
    bx2, by2 = frame_w - margin, frame_h - margin
    bx1, by1 = max(0, bx2 - box_w), max(0, by2 - box_h)

    if DISCLAIMER_BG_ALPHA > 0 and bx2 > bx1 and by2 > by1:
        roi = canvas[by1:by2, bx1:bx2]
        box = np.empty_like(roi); box[:] = LABEL_BG_COLOR_BGR
        canvas[by1:by2, bx1:bx2] = cv2.addWeighted(roi, 1.0 - DISCLAIMER_BG_ALPHA, box, DISCLAIMER_BG_ALPHA, 0)

    x, y = bx1 + pad_x, by1 + pad_y + text_h
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (x, y + i * line_h), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return by1


def draw_legend(canvas, frame_w, frame_h):
    """Returns the box's bottom y (frame_w // 80 margin's own top-anchor y if
    there's no legend at all) -- unused by current callers, kept for any
    future top-right panel that wants to stack directly below it."""
    margin = max(24, frame_w // 80)
    if not LEGEND_ENTRIES:
        return margin
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, LEGEND_FONT_SCALE, 1
    pad_x, pad_y = 10, 8
    swatch_w, swatch_h, gap = 28, 14, 8

    sizes = [cv2.getTextSize(label, font, scale, thickness) for label, _ in LEGEND_ENTRIES]
    text_h = max(th for (_, th), _ in sizes)
    text_w = max(tw for (tw, _), _ in sizes)
    line_h = max(text_h, swatch_h) + 10

    box_w = swatch_w + gap + text_w + 2 * pad_x
    box_h = len(LEGEND_ENTRIES) * line_h + 2 * pad_y
    bx2, by1 = frame_w - margin, margin
    bx1, by2 = max(0, bx2 - box_w), by1 + box_h

    if LEGEND_BG_ALPHA > 0 and bx2 > bx1 and by2 > by1:
        roi = canvas[by1:by2, bx1:bx2]
        box = np.empty_like(roi); box[:] = LABEL_BG_COLOR_BGR
        canvas[by1:by2, bx1:bx2] = cv2.addWeighted(roi, 1.0 - LEGEND_BG_ALPHA, box, LEGEND_BG_ALPHA, 0)

    x, y = bx1 + pad_x, by1 + pad_y
    for label, color_str in LEGEND_ENTRIES:
        color = tuple(int(c) for c in color_str.split(","))
        sw_y1 = y + (line_h - swatch_h) // 2
        cv2.rectangle(canvas, (x, sw_y1), (x + swatch_w, sw_y1 + swatch_h), color, -1)
        cv2.putText(canvas, label, (x + swatch_w + gap, y + (line_h + text_h) // 2),
                    font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_h
    return by2


def draw_telemetry_hud(canvas, drone, frame_w, frame_h):
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, HUD_FONT_SCALE, 1
    margin = max(24, frame_w // 80)
    pad_x, pad_y = 10, 8

    lines = [
        f"Lat: {drone['lat']:.6f}  Lon: {drone['lon']:.6f}",
        f"Alt (rel/abs): {drone['rel_alt']:.1f} / {drone['abs_alt']:.1f} m",
    ]
    if 'yaw' in drone:
        lines.append(f"Yaw: {drone['yaw']:.1f}  Pitch: {drone['pitch']:.1f}  Roll: {drone['roll']:.1f}")
    else:
        lines.append("Yaw/Pitch/Roll: not available (position-only telemetry)")
    sizes = [cv2.getTextSize(line, font, scale, thickness) for line in lines]
    text_w = max(tw for (tw, _), _ in sizes)
    text_h = max(th for (_, th), _ in sizes)
    baseline = max(bl for _, bl in sizes)
    line_h = text_h + baseline + 6

    box_w = text_w + 2 * pad_x
    box_h = len(lines) * line_h - 6 + 2 * pad_y
    bx1, by1 = margin, margin
    bx2, by2 = bx1 + box_w, by1 + box_h

    if HUD_BG_ALPHA > 0 and bx2 > bx1 and by2 > by1:
        roi = canvas[by1:by2, bx1:bx2]
        box = np.empty_like(roi); box[:] = LABEL_BG_COLOR_BGR
        canvas[by1:by2, bx1:bx2] = cv2.addWeighted(roi, 1.0 - HUD_BG_ALPHA, box, HUD_BG_ALPHA, 0)

    x, y = bx1 + pad_x, by1 + pad_y + text_h
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (x, y + i * line_h), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_glyph_fills(canvas, drone, glyph_fill_polygons, terrain_elev, img_w, img_h, sensor_w_mm,
                     fill_color_bgr, fill_alpha, outline_color_bgr):
    """dst_names.geojson word-glyph interiors: semi-transparent fill (holes
    -- letters like O/A/D -- punched out via cv2.fillPoly's even-odd rule
    across a glyph's exterior+hole rings in one call) plus a solid outline
    on top. Each glyph is tiny (a single letterform), so unlike the
    kilometers-wide line layers, projecting every ring vertex individually
    per glyph per frame is cheap -- there are only ever a handful of glyphs
    anywhere near a given flight (see the auto-crop bbox filter in
    render_video) and at most a few visible in any one frame.

    A glyph is skipped entirely for this frame if ANY of its vertices fail
    to project (project_point returns None, i.e. behind the camera) --
    correctly clipping a partially-behind-camera polygon would need real
    near-plane polygon clipping, not worth it for something this small; a
    glyph that's mostly behind the camera anyway isn't legible regardless."""
    for rings in glyph_fill_polygons:
        screen_rings = []
        skip = False
        for ring in rings:
            screen_pts = []
            for lo, la in ring:
                result = project_point(drone, lo, la, terrain_elev, img_w, img_h, sensor_w_mm)
                if result is None:
                    skip = True
                    break
                screen_pts.append(result)
            if skip:
                break
            screen_rings.append(np.array(screen_pts, dtype=np.int32))
        if skip or not screen_rings:
            continue

        xs = np.concatenate([r[:, 0] for r in screen_rings])
        ys = np.concatenate([r[:, 1] for r in screen_rings])
        x1, y1 = max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2)
        x2, y2 = min(img_w, int(xs.max()) + 2), min(img_h, int(ys.max()) + 2)
        if x2 <= x1 or y2 <= y1:
            continue  # entirely off-screen

        if fill_alpha > 0:
            mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            shifted_rings = [r - [x1, y1] for r in screen_rings]
            cv2.fillPoly(mask, shifted_rings, 255)
            roi = canvas[y1:y2, x1:x2]
            fill = np.empty_like(roi); fill[:] = fill_color_bgr
            blended = cv2.addWeighted(roi, 1.0 - fill_alpha, fill, fill_alpha, 0)
            roi[mask.astype(bool)] = blended[mask.astype(bool)]

        for ring in screen_rings:
            cv2.polylines(canvas, [ring], isClosed=True, color=outline_color_bgr, thickness=1, lineType=cv2.LINE_AA)


# --------------------------------------------------------------------------
# Geometry loading (shared by preview.py and render_video)
# --------------------------------------------------------------------------

def _master_point_filter(props):
    return props.get('feature_type') in MASTER_POINT_FEATURE_TYPES


def load_geometry_sources():
    """Line + label geometry from the 5 active geojsons:
      - Bridges_corrected_lines.geojson (orange) + _points.geojson: bridge
        labels get the 3-line CH:/Br. No.:/<type> split (see
        split_label_lines) -- multi_line=True.
      - DFCC_master_all_sections_Lines.geojson: colored per-feature by its
        own feature_type property (MASTER_LINE_COLOR_BY_FEATURE_TYPE --
        centerline/tick red, ROW magenta; anything else falls back to
        MASTER_LINE_COLOR_BGR_STR) + _Points.geojson filtered to
        feature_type in MASTER_POINT_FEATURE_TYPES (chg + structures): plain
        single-line "name" text only, no split -- multi_line=False.
      - dist_dfcc.geojson: district administrative boundaries, dotted,
        OUTLINE ONLY (no fill -- these are MultiPolygons, but only their ring
        edges get added to `lines`, drawn through the exact same per-frame
        segment pipeline as every other line layer -- see _dash_ring/
        DIST_BOUNDARY_DASH_M for how "dotted" is achieved with no special-
        casing in the draw loop). No name/label logic at all -- just lines.
      - dst_names.geojson: district-name WORD glyphs (each district's name
        spelled out as tiny MultiPolygon letterform outlines, scattered
        across that district's area). Outline: same treatment as
        dist_dfcc.geojson (parse_boundary_lines_only, ring edges added to
        `lines`, drawn through the identical per-frame segment pipeline),
        just black (DST_NAMES_COLOR_BGR_STR) and UNDOTTED (no dash_m).
        Fill: each glyph's exterior+holes (parse_boundary_fill_polygons)
        get a semi-transparent white interior (DST_NAMES_FILL_COLOR_BGR_STR/
        DST_NAMES_FILL_ALPHA, see the render loop's draw_glyph_fills), holes
        (letters like O/A/D) correctly punched out via cv2.fillPoly's
        even-odd rule across a glyph's rings in one call. Entirely separate
        from dist_dfcc.geojson above.

    Returns (lines, labels, line_colors, glyph_fill_polygons) -- `labels` is
    (name, lon, lat, multi_line, marker_kind) 5-tuples (multi_line tells
    draw_label(), via the render loop, whether/how this label's text is
    split -- True for the bridge 3-line split, False for a single plain
    line, "eht" for EHT_CROSSINGS_PATH's own 2-line "HT WIRE CROSSING (## KV)"
    / chainage split, see split_label_lines; marker_kind tells draw_point_marker() which glyph
    to draw at the point -- "dot" (default) or "tower" for EHT crossings);
    `glyph_fill_polygons` is dst_names.geojson's per-glyph ring groups from
    parse_boundary_fill_polygons, for the render loop's fill."""
    bridges_color = tuple(int(x) for x in BRIDGES_LINE_COLOR_BGR_STR.split(","))
    eht_crossings_color = tuple(int(x) for x in EHT_CROSSINGS_LINE_COLOR_BGR_STR.split(","))
    master_default_color = tuple(int(x) for x in MASTER_LINE_COLOR_BGR_STR.split(","))
    master_color_by_feature_type = {
        ft: tuple(int(x) for x in color_str.split(","))
        for ft, color_str in MASTER_LINE_COLOR_BY_FEATURE_TYPE.items()
    }
    dist_color = tuple(int(x) for x in DIST_BOUNDARY_COLOR_BGR_STR.split(","))
    dst_names_color = tuple(int(x) for x in DST_NAMES_COLOR_BGR_STR.split(","))

    lines, labels, line_colors = [], [], []

    src_lines, src_labels, _ = parse_chainage_geojson(BRIDGES_LINES_PATH)
    lines.extend(src_lines)
    line_colors.extend([bridges_color] * len(src_lines))
    labels.extend((n, lo, la, True, "dot") for n, lo, la in src_labels)

    _, src_labels, _ = parse_chainage_geojson(BRIDGES_POINTS_PATH)
    labels.extend((n, lo, la, True, "dot") for n, lo, la in src_labels)

    src_lines, src_labels, _ = parse_chainage_geojson(EHT_CROSSINGS_PATH)
    lines.extend(src_lines)
    line_colors.extend([eht_crossings_color] * len(src_lines))
    labels.extend((n, lo, la, "eht", "tower") for n, lo, la in src_labels)

    src_lines, _, src_feature_types = parse_chainage_geojson(MASTER_LINES_PATH)
    lines.extend(src_lines)
    line_colors.extend(master_color_by_feature_type.get(ft, master_default_color) for ft in src_feature_types)

    _, src_labels, _ = parse_chainage_geojson(MASTER_POINTS_PATH, point_filter=_master_point_filter)
    labels.extend((n, lo, la, False, "dot") for n, lo, la in src_labels)

    dist_rings = parse_boundary_lines_only(DIST_BOUNDARY_PATH, dash_m=DIST_BOUNDARY_DASH_M)
    lines.extend(dist_rings)
    line_colors.extend([dist_color] * len(dist_rings))

    dst_names_rings = parse_boundary_lines_only(DST_NAMES_PATH)  # no dash_m -- undotted, see DST_NAMES_COLOR_BGR_STR
    lines.extend(dst_names_rings)
    line_colors.extend([dst_names_color] * len(dst_names_rings))
    glyph_fill_polygons = parse_boundary_fill_polygons(DST_NAMES_PATH)

    return lines, labels, line_colors, glyph_fill_polygons


def flight_chainage_range(records):
    """Min/max "Chainage Km: X.XXX" value among labels this flight's render
    would actually draw: either strictly within the flight's own lat/lon
    bounding box (no slack at the start), or within LABEL_MAX_DISTANCE_M
    (haversine, not a rectangular approximation of it) of the LAST frame --
    the same radius render_video() itself uses to decide whether a label
    gets drawn at all, applied only past the end, not the start.

    Kept for manual_calibration/ (save_chainages_only.py, batch_render.py),
    which still derives chainage this way. roma_dashboard no longer calls
    this -- render_video()'s chainage_text is passed in explicitly instead
    (see chainage_text_from). NOTE: the regex below already doesn't match
    BRIDGES_POINTS_PATH's current label format ("CH: X+XXX.XXX", not
    "Chainage Km: X.XXX"), so this has likely been returning None with
    today's data regardless -- left as-is, not in scope to fix here."""
    if not BRIDGES_POINTS_PATH:
        return None

    frames = sorted(records.keys())
    end = records[frames[-1]]

    lats = np.array([r['lat'] for r in records.values()])
    lons = np.array([r['lon'] for r in records.values()])
    lat_min, lat_max = lats.min(), lats.max()
    lon_min, lon_max = lons.min(), lons.max()

    _, labels, _ = parse_chainage_geojson(BRIDGES_POINTS_PATH)
    km_values = []
    for name, lo, la in labels:
        m = re.search(r'Chainage\s*Km:\s*([\d.]+)', name)
        if not m:
            continue
        in_bbox = lon_min <= lo <= lon_max and lat_min <= la <= lat_max
        near_end = haversine(end['lat'], end['lon'], la, lo) <= LABEL_MAX_DISTANCE_M
        if in_bbox or near_end:
            km_values.append(float(m.group(1)))
    return (min(km_values), max(km_values)) if km_values else None


def format_chainage(km):
    """12.345 -> '12+345' (standard railway chainage notation: km + meters)."""
    whole = int(km)
    meters = round((km - whole) * 1000)
    if meters == 1000:
        whole, meters = whole + 1, 0
    return f"{whole}+{meters:03d}"


def chainage_text_for(records):
    """'157+528 to 159+666', or '' if no chainage-labeled point is nearby.
    Kept for manual_calibration/ -- see flight_chainage_range's docstring."""
    r = flight_chainage_range(records)
    return f"{format_chainage(r[0])} to {format_chainage(r[1])}" if r else ""


def chainage_text_from(start_km, end_km):
    """(15.2, 17.2) -> '15+200 to 17+200'. Chainage is no longer derived from
    the geojson labels -- callers pass the flight's start/end chainage
    (e.g. from holy_csv.csv's Start_Chg/End_Chg columns) directly.
    Returns '' if either value is missing/unparseable."""
    if start_km is None or end_km is None:
        return ""
    try:
        return f"{format_chainage(float(start_km))} to {format_chainage(float(end_km))}"
    except (TypeError, ValueError):
        return ""


def title_lines_for(start_twn, end_twn):
    """Per-video intro title, e.g. start_twn="Kharagpur", end_twn="Dankuni" ->
    ["DFC East West Corridor", "Kharagpur Dankuni Section",
    "Alignment Video Walkthrough"] -- same 3-line template as
    INTRO_TITLE_LINES, with the corridor/section name's middle line built
    from this video's own start/end town instead of the fixed constant.
    Falls back to INTRO_TITLE_LINES unchanged if either town is blank."""
    start_twn, end_twn = (start_twn or "").strip(), (end_twn or "").strip()
    if not start_twn or not end_twn:
        return INTRO_TITLE_LINES
    return ["DFC East West Corridor", f"{start_twn} {end_twn} Section", "Alignment Video Walkthrough"]


# --------------------------------------------------------------------------
# Intro title card -- composited over the first INTRO_SECONDS of every video
# --------------------------------------------------------------------------

def _intro_font(name, size):
    return ImageFont.truetype(str(INTRO_FONT_DIR / name), size)


def _paste_logo(card, logo_path, box_w, box_h, x, y, align="left"):
    """Pastes logo_path (RGBA) scaled to fit within box_w x box_h (aspect
    preserved), anchored at (x, y). align='right' anchors x to the box's
    right edge instead of its left."""
    logo = Image.open(logo_path).convert("RGBA")
    scale = min(box_w / logo.width, box_h / logo.height)
    logo = logo.resize((max(1, round(logo.width * scale)), max(1, round(logo.height * scale))), Image.LANCZOS)
    px = x - logo.width if align == "right" else x
    card.paste(logo, (px, y), logo)


def _outlined_text(draw, xy, text, font, fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), outline_w=3):
    draw.text(xy, text, font=font, fill=fill, stroke_width=outline_w, stroke_fill=outline)


def build_intro_overlay(width, height, chainage_text, date_text=INTRO_DATE_TEXT, title_lines=None):
    """RGBA overlay: 50%-opacity black backdrop everywhere, fully opaque
    aarvee/DFCCIL logos and outlined white title/chainage/date text on top.
    Alpha-compositing this over a frame dims the video to a 50/50 black
    blend behind the card without hiding it outright. Returns (bgr, alpha)
    -- alpha is (H, W, 1) in 0..1, ready for `frame*(1-a) + bgr*a`.

    title_lines: overrides INTRO_TITLE_LINES (the corridor/section title,
    e.g. the middle line naming this video's own start/end town) -- defaults
    to the module-wide constant when not given."""
    if title_lines is None:
        title_lines = INTRO_TITLE_LINES
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 128))
    draw = ImageDraw.Draw(overlay)

    margin_x, margin_y = round(width * 0.015), round(height * 0.015)
    _paste_logo(overlay, AARVEE_LOGO_PATH, round(width * 0.22), round(height * 0.09), margin_x, margin_y, align="left")
    _paste_logo(overlay, DFCCIL_LOGO_PATH, round(width * 0.14), round(height * 0.13), width - margin_x, margin_y, align="right")

    def centered(text, font, y):
        bbox = draw.textbbox((0, 0), text, font=font, stroke_width=3)
        w = bbox[2] - bbox[0]
        _outlined_text(draw, ((width - w) / 2, y), text, font)

    title_font = _intro_font("LiberationSans-Bold.ttf", round(height * 0.048))
    chainage_font = _intro_font("LiberationSans-Regular.ttf", round(height * 0.026))

    line_gap = round(height * 0.065)
    y0 = round(height * 0.33)
    for i, line in enumerate(title_lines):
        centered(line, title_font, y0 + i * line_gap)
    if chainage_text:
        centered(f"Chainage : {chainage_text}", chainage_font,
                 y0 + len(title_lines) * line_gap + round(height * 0.02))

    _outlined_text(draw, (margin_x, height - round(height * 0.07)), date_text, chainage_font, outline_w=2)

    rgba = np.array(overlay).astype(np.float32)
    overlay_bgr = rgba[:, :, 2::-1]  # RGB -> BGR
    alpha = rgba[:, :, 3:4] / 255.0  # (H, W, 1), 0..1
    return overlay_bgr, alpha


def composite_intro(canvas, frame_idx, fps, overlay_bgr, alpha):
    """Alpha-blends the intro overlay onto `canvas` if frame_idx falls within
    INTRO_SECONDS of the start, else returns canvas unchanged."""
    if frame_idx >= round(INTRO_SECONDS * fps):
        return canvas
    return (canvas.astype(np.float32) * (1 - alpha) + overlay_bgr * alpha).astype(np.uint8)


# --------------------------------------------------------------------------
# Position-only fallback (no gimbal orientation in the SRT)
# --------------------------------------------------------------------------

def render_position_only(video_path, srt_records, output_path, output_height=OUTPUT_HEIGHT,
                         max_duration_s=None, chainage_text="", title_lines=None, log=print):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    max_frames = total_frames
    if max_duration_s:
        max_frames = min(total_frames, int(max_duration_s * fps))

    log(f"Video: {width}x{height} @ {fps:.2f}fps, {max_frames} frames (position-only telemetry)")
    if max_duration_s:
        log(f"  (clipped to {max_duration_s}s for testing)")

    out_w, out_h = width, height
    if output_height and output_height != height:
        out_w, out_h = round(width * output_height / height), output_height

    intro_overlay_bgr, intro_alpha = build_intro_overlay(width, height, chainage_text, title_lines=title_lines)

    fourcc, codec_name = _get_video_writer_codec(log)
    log(f"Using codec: {codec_name}")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))
    frame_idx, processed = 0, 0
    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        srt_key = frame_idx + 1
        drone = srt_records.get(srt_key) or srt_records[min(srt_records.keys(), key=lambda k: abs(k - srt_key))]

        canvas = frame.copy()
        draw_disclaimer(canvas, width, height, text=POSITION_ONLY_TEXT)
        if SHOW_TELEMETRY_HUD:
            draw_telemetry_hud(canvas, drone, width, height)
        canvas = composite_intro(canvas, frame_idx, fps, intro_overlay_bgr, intro_alpha)

        out.write(canvas if (out_w, out_h) == (width, height)
                  else cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_AREA))
        processed += 1; frame_idx += 1
        if processed % 300 == 0:
            log(f"  processed {processed} frames ({frame_idx}/{total_frames})...")

    cap.release(); out.release()
    log(f"Done (position-only mode). Output: {output_path}")


# --------------------------------------------------------------------------
# Full render
# --------------------------------------------------------------------------

def render_video(video_path, srt_path, output_path, correction=(0, 0, 0, 0, 0, 0),
                  correction_by_frame=None,
                  output_height=OUTPUT_HEIGHT, use_dem=USE_DEM, max_duration_s=None,
                  chainage_text="", title_lines=None, log=print):
    """Renders the complete overlay video with the given constant 6-DOF pose
    correction applied to every frame, and the same intro title card (see
    build_intro_overlay) composited over the first INTRO_SECONDS of every
    video this is called on. Mirrors overlay_chainage_on_video_copy.py's
    main() render loop exactly, minus the CLI-only tuning knobs this dashboard
    never exposed (frame stride, start/duration clipping, srt-offset-frames).

    correction_by_frame: optional callable(srt_frame_num) -> (dyaw,dpitch,droll,de,dn,du),
    applied per-record INSTEAD of the constant `correction` tuple when given --
    e.g. a linear interpolation between several keyframes' own solved
    corrections, for a smoothly-varying pose fix across the video rather than
    one bulk shift. `correction` is ignored entirely when this is set.

    chainage_text: e.g. "15+200 to 17+200", shown on the intro card. No
    longer derived from the geojson labels -- pass chainage_text_from(...)
    with the flight's own start/end chainage (e.g. from holy_csv.csv's
    Start_Chg/End_Chg columns). Omitted entirely from the card if blank.

    title_lines: overrides the intro card's title (see build_intro_overlay);
    defaults to INTRO_TITLE_LINES when not given.

    max_duration_s: if set, only renders the first N seconds (for testing)."""
    log(f"Parsing SRT: {srt_path}")
    srt_records = parse_srt(str(srt_path))
    if not srt_records:
        raise RuntimeError(f"No parseable telemetry frames found in {srt_path}")
    log(f"  {len(srt_records)} SRT frames loaded")
    if max_duration_s:
        log(f"  (test mode: will render first {max_duration_s}s only)")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    if not has_orientation(srt_records):
        log("  This SRT has no gimbal yaw/pitch/roll -- position-only telemetry. "
            "Chainage/RoW overlay skipped for this video.")
        render_position_only(video_path, srt_records, output_path, output_height,
                             chainage_text=chainage_text, title_lines=title_lines, log=log)
        return

    if SMOOTH_WINDOW > 1:
        srt_records = smooth_srt_records(srt_records, SMOOTH_WINDOW)
        log(f"  telemetry smoothed over {SMOOTH_WINDOW}-frame window")

    if correction_by_frame is not None:
        log("  applying per-frame interpolated correction")
        for frame_num, r in srt_records.items():
            dyaw, dpitch, droll, de, dn, du = correction_by_frame(frame_num)
            r['pitch'] += dpitch; r['yaw'] += dyaw; r['roll'] += droll
            r['lat'] += dn / 111320.0
            r['lon'] += de / (111320.0 * math.cos(math.radians(r['lat'])))
            r['abs_alt'] += du; r['rel_alt'] += du
    else:
        dyaw, dpitch, droll, de, dn, du = correction
        if dpitch or dyaw or droll or de or dn or du:
            for r in srt_records.values():
                r['pitch'] += dpitch; r['yaw'] += dyaw; r['roll'] += droll
                r['lat'] += dn / 111320.0
                r['lon'] += de / (111320.0 * math.cos(math.radians(r['lat'])))
                r['abs_alt'] += du; r['rel_alt'] += du

    log("Loading overlay geometry...")
    lines, labels, line_colors, glyph_fill_polygons = load_geometry_sources()
    log(f"  {len(lines)} polylines, {len(labels)} named waypoints")
    # NOTE: the production script also has a WORLD-space anchor shift for
    # "structure" (bridge) labels, and a sort-by-position stacking pass to
    # keep nearby bridge boxes from overlapping. Both only ever apply to a
    # separately-tagged --bridge layer, which this dashboard's CONFIG never
    # uses -- every label here renders as plain floating text (multi-line for
    # BRIDGES_POINTS_PATH, single-line for MASTER_POINTS_PATH -- see
    # load_geometry_sources), so neither step is reachable and both are dropped.

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    max_frames = total_frames
    if max_duration_s:
        max_frames = min(total_frames, int(max_duration_s * fps))

    log(f"Video: {width}x{height} @ {fps:.2f}fps, {max_frames} frames" +
        (f" (clipped from {total_frames})" if max_frames < total_frames else ""))

    out_w, out_h = width, height
    if output_height and output_height != height:
        out_w, out_h = round(width * output_height / height), output_height
    log(f"Output: {out_w}x{out_h}" + (" (downscaled)" if (out_w, out_h) != (width, height) else ""))

    fourcc, codec_name = _get_video_writer_codec(log)
    log(f"Using codec: {codec_name}")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))
    intro_overlay_bgr, intro_alpha = build_intro_overlay(width, height, chainage_text, title_lines=title_lines)

    s_lon1, s_lat1, s_lon2, s_lat2, s_line = build_segment_index(lines)

    # Auto-crop to this flight's area (+10% pad) so a corridor-wide master
    # geojson costs nothing per-frame for geometry this video can never see.
    trk_lats = np.array([r['lat'] for r in srt_records.values()])
    trk_lons = np.array([r['lon'] for r in srt_records.values()])
    pad_m = MAX_DISTANCE_M * 1.1
    pad_lat = pad_m / 111320.0
    pad_lon = pad_m / (111320.0 * math.cos(math.radians(float(trk_lats.mean()))))
    lat_min, lat_max = trk_lats.min() - pad_lat, trk_lats.max() + pad_lat
    lon_min, lon_max = trk_lons.min() - pad_lon, trk_lons.max() + pad_lon

    keep = ((np.maximum(s_lat1, s_lat2) >= lat_min) & (np.minimum(s_lat1, s_lat2) <= lat_max) &
            (np.maximum(s_lon1, s_lon2) >= lon_min) & (np.minimum(s_lon1, s_lon2) <= lon_max))
    s_lon1, s_lat1, s_lon2, s_lat2, s_line = (a[keep] for a in (s_lon1, s_lat1, s_lon2, s_lat2, s_line))
    labels = [(n, lo, la, ml, mk) for n, lo, la, ml, mk in labels
              if lon_min <= lo <= lon_max and lat_min <= la <= lat_max]

    def glyph_bbox_overlaps_flight(rings):
        lons = [lo for ring in rings for lo, la in ring]
        lats = [la for ring in rings for lo, la in ring]
        return (max(lons) >= lon_min and min(lons) <= lon_max and
                max(lats) >= lat_min and min(lats) <= lat_max)

    glyph_fill_polygons = [g for g in glyph_fill_polygons if glyph_bbox_overlaps_flight(g)]
    log(f"Auto-crop to flight area: kept {len(s_lon1)} segments, {len(labels)} labels, "
        f"{len(glyph_fill_polygons)} name glyph(s)")

    # Structure labels sit next to the red centerline/structures layer, so
    # side-detection (see label_point_side) is checked against THAT layer's
    # segments specifically, not every layer -- a per-segment mask into the
    # (already auto-cropped) s_line array, resolved once here since
    # line_colors doesn't change per-frame.
    red_bgr = tuple(int(x) for x in BRIDGES_LINE_COLOR_BGR_STR.split(","))
    s_is_red_line = np.array([line_colors[lid] == red_bgr for lid in s_line], dtype=bool)

    dst_names_fill_color = tuple(int(x) for x in DST_NAMES_FILL_COLOR_BGR_STR.split(","))
    dst_names_outline_color = tuple(int(x) for x in DST_NAMES_COLOR_BGR_STR.split(","))

    s_elev1 = s_elev2 = label_elev = None
    if use_dem and len(s_lon1):
        coords = (list(zip(s_lat1, s_lon1)) + list(zip(s_lat2, s_lon2)) +
                  [(la, lo) for _, lo, la, _, _ in labels])
        log(f"Looking up DEM elevations for {len(coords)} vertices...")
        coords.append((float(trk_lats[0]), float(trk_lons[0])))
        try:
            elev_map = fetch_dem_elevations(coords)
            takeoff_elev = float(np.mean([r['abs_alt'] - r['rel_alt'] for r in srt_records.values()]))

            def elev_of(lat, lon):
                v = elev_map.get(_dem_key(lat, lon))
                return v if v is not None else takeoff_elev

            # DJI abs_alt and SRTM use different vertical datums (can differ
            # by tens of meters) -- anchor the DEM to the drone's own takeoff
            # measurement so both agree at frame 1.
            datum_shift = takeoff_elev - elev_of(float(trk_lats[0]), float(trk_lons[0]))
            s_elev1 = np.array([elev_of(la, lo) for la, lo in zip(s_lat1, s_lon1)]) + datum_shift
            s_elev2 = np.array([elev_of(la, lo) for la, lo in zip(s_lat2, s_lon2)]) + datum_shift
            label_elev = [elev_of(la, lo) + datum_shift for _, lo, la, _, _ in labels]
            log(f"  DEM datum shift (DJI abs_alt vs SRTM): {datum_shift:+.1f} m")
        except Exception as e:
            log(f"  WARNING: DEM lookup failed ({e}); falling back to flat plane at takeoff elevation")
            s_elev1 = s_elev2 = label_elev = None

    # Each label's left/right side is decided ONCE, from the first frame it
    # becomes visible in (rather than re-checked every frame) -- populated
    # lazily below as each label is first encountered, then reused for every
    # later frame it still appears in. Keyed by label index j.
    label_side_cache = {}

    frame_idx, processed = 0, 0
    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        srt_key = frame_idx + 1
        drone = srt_records.get(srt_key) or srt_records[min(srt_records.keys(), key=lambda k: abs(k - srt_key))]
        terrain_elev = drone['abs_alt'] - drone['rel_alt'] + TERRAIN_OFFSET_M
        canvas = frame.copy()

        m_per_deg_lat = 111320.0
        m_per_deg_lon = 111320.0 * math.cos(math.radians(drone['lat']))
        e1 = (s_lon1 - drone['lon']) * m_per_deg_lon
        n1 = (s_lat1 - drone['lat']) * m_per_deg_lat
        e2 = (s_lon2 - drone['lon']) * m_per_deg_lon
        n2 = (s_lat2 - drone['lat']) * m_per_deg_lat
        dx, dy = e2 - e1, n2 - n1
        t = np.clip(-(e1 * dx + n1 * dy) / np.maximum(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
        seg_dist = np.hypot(e1 + t * dx, n1 + t * dy)

        cam = make_camera(drone, width, height, SENSOR_WIDTH_MM)
        up = terrain_elev - drone['abs_alt']
        if s_elev1 is not None:
            up1 = s_elev1 + TERRAIN_OFFSET_M - drone['abs_alt']
            up2 = s_elev2 + TERRAIN_OFFSET_M - drone['abs_alt']
        frame_rect = (0, 0, width, height)

        near_idx = np.nonzero(seg_dist <= MAX_DISTANCE_M)[0]
        # Visible red-centerline segments' screen coords this frame, for
        # per-label side detection below -- labels overlap THIS layer in
        # practice, so side is checked against it specifically, not every
        # layer. Empty by default; filled in below only if any exist.
        red_px1 = red_py1 = red_px2 = red_py2 = np.empty(0)
        if len(near_idx):
            if s_elev1 is not None:
                z1_arr, z2_arr = up1[near_idx], up2[near_idx]
            else:
                z1_arr = z2_arr = np.full(len(near_idx), up)
            P1 = np.stack([e1[near_idx], n1[near_idx], z1_arr], axis=1)
            P2 = np.stack([e2[near_idx], n2[near_idx], z2_arr], axis=1)
            visible, px1, py1, px2, py2 = project_segments_batch(cam, P1, P2)
            vis_idx = np.nonzero(visible)[0]
            # Only rint/cast the visible subset -- invisible rows can carry
            # inf/nan (division by a near-zero clipped z), which errors on
            # cast to int; the scalar version never computed pixels for them
            # at all, so this preserves that behavior instead of just
            # silencing the warning.
            px1r = np.rint(px1[vis_idx]).astype(np.int32)
            py1r = np.rint(py1[vis_idx]).astype(np.int32)
            px2r = np.rint(px2[vis_idx]).astype(np.int32)
            py2r = np.rint(py2[vis_idx]).astype(np.int32)
            for k, i in enumerate(vis_idx):
                inside, pt1, pt2 = cv2.clipLine(frame_rect, (int(px1r[k]), int(py1r[k])), (int(px2r[k]), int(py2r[k])))
                if inside:
                    cv2.line(canvas, pt1, pt2, line_colors[int(s_line[near_idx[i]])], LINE_THICKNESS, cv2.LINE_AA)

            red_mask = s_is_red_line[near_idx[vis_idx]]
            red_px1, red_py1 = px1[vis_idx][red_mask], py1[vis_idx][red_mask]
            red_px2, red_py2 = px2[vis_idx][red_mask], py2[vis_idx][red_mask]

        for j, (name, lon, lat, multi_line, marker_kind) in enumerate(labels):
            if haversine(drone['lat'], drone['lon'], lat, lon) > LABEL_MAX_DISTANCE_M:
                continue
            ground = (label_elev[j] + TERRAIN_OFFSET_M if label_elev is not None else terrain_elev)
            result = project_point(drone, lon, lat, ground, width, height, SENSOR_WIDTH_MM)
            if result is None:
                continue
            x, y = result
            px = int(x + LABEL_PULL_TO_CENTER * (width / 2.0 - x))
            py = int(y + LABEL_PULL_TO_CENTER * (height / 2.0 - y))
            if j not in label_side_cache:
                label_side_cache[j] = label_point_side(px, py, red_px1, red_py1, red_px2, red_py2)
            label_on_right = label_side_cache[j]
            lx, ly = px + LABEL_HORIZONTAL_GAP_PX, py - LABEL_POINT_GAP_PX
            if 0 <= px <= width and 0 <= py <= height:
                draw_point_marker(canvas, px, py, marker_kind=marker_kind)
            if 0 <= lx <= width and 0 <= ly <= height:
                text_color = EHT_LABEL_TEXT_COLOR_BGR if marker_kind == "tower" else (255, 255, 255)
                draw_label(canvas, name, lx, ly, width, height, label_on_right=label_on_right, multi_line=multi_line,
                          text_color_bgr=text_color)

        draw_glyph_fills(canvas, drone, glyph_fill_polygons, terrain_elev, width, height, SENSOR_WIDTH_MM,
                         dst_names_fill_color, DST_NAMES_FILL_ALPHA, dst_names_outline_color)

        draw_disclaimer(canvas, width, height)
        draw_legend(canvas, width, height)
        if SHOW_TELEMETRY_HUD:
            draw_telemetry_hud(canvas, drone, width, height)

        canvas = composite_intro(canvas, frame_idx, fps, intro_overlay_bgr, intro_alpha)

        out.write(canvas if (out_w, out_h) == (width, height)
                  else cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_AREA))
        processed += 1; frame_idx += 1
        if processed % 300 == 0:
            log(f"  processed {processed} frames ({frame_idx}/{max_frames})...")

    cap.release(); out.release()
    log(f"Done. Output: {output_path}")
