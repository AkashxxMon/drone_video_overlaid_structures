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

import json
import math
import re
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

CHAINAGE_PATH = str(Path(GEOJSON_DIR) / "land_boundary_exg_line.geojson")  # existing RoW boundary (magenta)
ADDITIONAL_LAYERS = [
    (str(Path(GEOJSON_DIR) / "land_boundary_prop_line.geojson"), COLOR_CYAN),   # proposed RoW boundary
    (str(Path(GEOJSON_DIR) / "structure_locations_lines.geojson"), COLOR_RED),  # centerline / structures
]
STRUCTURE_LABELS_PATH = str(Path(GEOJSON_DIR) / "structure_locations_points.geojson")
LINE_COLOR_BGR = COLOR_MAGENTA

MAX_DISTANCE_M = 2000.0     # only consider chainage segments passing within this many meters of the drone
SENSOR_WIDTH_MM = 36.0      # assumed equivalent full-frame sensor width, for focal_len-to-pixel conversion
LINE_THICKNESS = 4
SMOOTH_WINDOW = 15          # frames (~0.5s) of telemetry smoothing to kill quantization jitter

LABEL_FONT_SCALE = 1.2
LABEL_MAX_DISTANCE_M = 700.0
LABEL_PULL_TO_CENTER = 0.0
LABEL_POINT_GAP_PX = 18
POINT_MARKER_RADIUS_PX = 6
POINT_MARKER_OUTLINE_PX = 2
POINT_MARKER_COLOR_BGR = (255, 255, 255)
POINT_MARKER_OUTLINE_BGR = (0, 0, 0)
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
    ("Existing Boundary", LINE_COLOR_BGR),
    ("Proposed Boundary", COLOR_CYAN),
    ("Centerline / Structures", COLOR_RED),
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

OUTPUT_BASE_DIR = Path(r"\\145.145.51.51\2923 - EWDFC DPR Updation\03.Report\05. Drone Videography\01. Andal - Dankuni")  # network output directory

# DEM: per-vertex ground elevation from SRTM (30m), so the overlay follows
# real terrain instead of one flat plane. Cache lives INSIDE this folder now
# (self-contained) rather than next to the original script.
USE_DEM = False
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
INTRO_TITLE_LINES = ["DFC East West Corridor", "Andal Dankuni Section", "Alignment Video Walkthrough"]
INTRO_DATE_TEXT = "July 2026"
INTRO_FONT_DIR = Path("/usr/share/fonts/truetype/liberation")

# --------------------------------------------------------------------------
# GPU-accelerated video writing
# --------------------------------------------------------------------------

def _get_video_writer_codec(log=print):
    """Returns (fourcc_code, codec_name) tuple for video encoding."""
    log("Using OpenCV software H.264 encoding (mp4v)")
    return cv2.VideoWriter_fourcc(*"mp4v"), "Software mp4v"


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


def parse_chainage_geojson(path):
    """LineString/MultiLineString features -> polylines; named Point features
    (e.g. "CH: 496+500") -> (name, lon, lat) label tuples."""
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    lines, labels = [], []

    def add_line(coords):
        pts = [(float(c[0]), float(c[1])) for c in coords
               if len(c) >= 2 and c[0] != 0 and c[1] != 0]
        if len(pts) >= 2:
            lines.append(pts)

    for feat in data.get('features', []):
        geom = feat.get('geometry') or {}
        gtype = geom.get('type')
        coords = geom.get('coordinates')
        if not coords:
            continue
        if gtype == 'LineString':
            add_line(coords)
        elif gtype == 'MultiLineString':
            for part in coords:
                add_line(part)
        elif gtype == 'Point':
            props = feat.get('properties') or {}
            name = props.get('name') or props.get('Name')
            if name and len(coords) >= 2:
                labels.append((_clean_label_text(str(name)), float(coords[0]), float(coords[1])))

    return lines, labels


# --------------------------------------------------------------------------
# DEM elevation lookup (SRTM via web API, cached locally)
# --------------------------------------------------------------------------

def _dem_key(lat, lon):
    return f"{lat:.4f},{lon:.4f}"  # ~11m grid, finer than SRTM's 30m posting


def fetch_dem_elevations(coords, cache_path=DEM_CACHE_PATH, api_url=DEM_API_URL):
    """Returns {key -> elevation_m or None}. Only points missing from the
    local cache are queried (100/request, rate-limited to 1 req/s)."""
    cache = {}
    cpath = Path(cache_path)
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
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            for key, res in zip(batch, data['results']):
                elev = res.get('elevation')
                cache[key] = float(elev) if elev is not None else None
            if b + BATCH < len(todo):
                time.sleep(1.1)
        cpath.write_text(json.dumps(cache), encoding='utf-8')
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


def split_label_lines(name):
    """'Chainage Km: 16.982 Minor Bridge NO:-29' -> two lines; anything else
    stays one line."""
    m = re.match(r'(Chainage\s*Km:\s*[\d.]+)\s+(.+)$', name)
    if m:
        desc = ' '.join(m.group(2).split())
        return [m.group(1)] + _wrap_text(desc, LABEL_WRAP_CHARS)
    return [name]


def draw_point_marker(canvas, x, y):
    cv2.circle(canvas, (x, y), POINT_MARKER_RADIUS_PX + POINT_MARKER_OUTLINE_PX,
               POINT_MARKER_OUTLINE_BGR, -1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), POINT_MARKER_RADIUS_PX, POINT_MARKER_COLOR_BGR, -1, cv2.LINE_AA)


def draw_label(canvas, name, lx, ly, frame_w, frame_h, placed=None):
    """`placed`: per-frame list of already-drawn structure-label rects; a new
    box that would overlap one is pushed straight down until it clears."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_lines = split_label_lines(name)
    sizes = [cv2.getTextSize(t, font, LABEL_FONT_SCALE, 2) for t in text_lines]
    th_max = max(th for (_, th), _ in sizes)
    bl_max = max(bl for _, bl in sizes)
    line_h = th_max + bl_max + 6
    box_w = max(tw for (tw, _), _ in sizes)
    box_pad = 8

    if len(text_lines) > 1:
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
        cv2.putText(canvas, t, (lx, ly + i * line_h), font, LABEL_FONT_SCALE, (255, 255, 255), 2, cv2.LINE_AA)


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
    if not LEGEND_ENTRIES:
        return
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, LEGEND_FONT_SCALE, 1
    margin = max(24, frame_w // 80)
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


# --------------------------------------------------------------------------
# Geometry loading (shared by preview.py and render_video)
# --------------------------------------------------------------------------

def load_geometry_sources():
    """Chainage/boundary/structure-label polylines + labels + per-line BGR
    color tuples, from the CONFIG paths above."""
    line_color = tuple(int(x) for x in LINE_COLOR_BGR.split(","))
    sources = [(CHAINAGE_PATH, line_color)]
    sources += [(p, tuple(int(x) for x in c.split(","))) for p, c in ADDITIONAL_LAYERS]
    if STRUCTURE_LABELS_PATH:
        # tagged same as CHAINAGE_PATH (not "bridge"): its Point labels render
        # as plain floating text, not offset-anchored structure labels
        sources.append((STRUCTURE_LABELS_PATH, line_color))

    lines, labels, line_colors = [], [], []
    for path, color in sources:
        src_lines, src_labels = parse_chainage_geojson(path)
        lines.extend(src_lines)
        line_colors.extend([color] * len(src_lines))
        labels.extend((n, lo, la) for n, lo, la in src_labels)

    return lines, labels, line_colors


def flight_chainage_range(records):
    """Min/max "Chainage Km: X.XXX" value among labels this flight's render
    would actually draw: either strictly within the flight's own lat/lon
    bounding box (no slack at the start), or within LABEL_MAX_DISTANCE_M
    (haversine, not a rectangular approximation of it) of the LAST frame --
    the same radius render_video() itself uses to decide whether a label
    gets drawn at all, applied only past the end, not the start."""
    if not STRUCTURE_LABELS_PATH:
        return None

    frames = sorted(records.keys())
    end = records[frames[-1]]

    lats = np.array([r['lat'] for r in records.values()])
    lons = np.array([r['lon'] for r in records.values()])
    lat_min, lat_max = lats.min(), lats.max()
    lon_min, lon_max = lons.min(), lons.max()

    _, labels = parse_chainage_geojson(STRUCTURE_LABELS_PATH)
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
    """'157+528 to 159+666', or '' if no chainage-labeled point is nearby."""
    r = flight_chainage_range(records)
    return f"{format_chainage(r[0])} to {format_chainage(r[1])}" if r else ""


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


def build_intro_overlay(width, height, chainage_text, date_text=INTRO_DATE_TEXT):
    """RGBA overlay: 50%-opacity black backdrop everywhere, fully opaque
    aarvee/DFCCIL logos and outlined white title/chainage/date text on top.
    Alpha-compositing this over a frame dims the video to a 50/50 black
    blend behind the card without hiding it outright. Returns (bgr, alpha)
    -- alpha is (H, W, 1) in 0..1, ready for `frame*(1-a) + bgr*a`."""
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
    for i, line in enumerate(INTRO_TITLE_LINES):
        centered(line, title_font, y0 + i * line_gap)
    if chainage_text:
        centered(f"Chainage : {chainage_text}", chainage_font,
                 y0 + len(INTRO_TITLE_LINES) * line_gap + round(height * 0.02))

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

def render_position_only(video_path, srt_records, output_path, output_height=OUTPUT_HEIGHT, max_duration_s=None, log=print):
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

    intro_overlay_bgr, intro_alpha = build_intro_overlay(width, height, chainage_text_for(srt_records))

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
                  output_height=OUTPUT_HEIGHT, use_dem=USE_DEM, max_duration_s=None, log=print):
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
        render_position_only(video_path, srt_records, output_path, output_height, log)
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
    lines, labels, line_colors = load_geometry_sources()
    log(f"  {len(lines)} polylines, {len(labels)} named waypoints")
    # NOTE: the production script also has a WORLD-space anchor shift for
    # "structure" (bridge) labels, and a sort-by-position stacking pass to
    # keep nearby bridge boxes from overlapping. Both only ever apply to a
    # separately-tagged --bridge layer, which this dashboard's CONFIG never
    # uses -- every label here (including STRUCTURE_LABELS_PATH) renders as
    # plain floating text, so neither step is reachable and both are dropped.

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
    intro_overlay_bgr, intro_alpha = build_intro_overlay(width, height, chainage_text_for(srt_records))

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
    labels = [(n, lo, la) for n, lo, la in labels if lon_min <= lo <= lon_max and lat_min <= la <= lat_max]
    log(f"Auto-crop to flight area: kept {len(s_lon1)} segments, {len(labels)} labels")

    s_elev1 = s_elev2 = label_elev = None
    if use_dem and len(s_lon1):
        coords = (list(zip(s_lat1, s_lon1)) + list(zip(s_lat2, s_lon2)) + [(la, lo) for _, lo, la in labels])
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
            label_elev = [elev_of(la, lo) + datum_shift for _, lo, la in labels]
            log(f"  DEM datum shift (DJI abs_alt vs SRTM): {datum_shift:+.1f} m")
        except Exception as e:
            log(f"  WARNING: DEM lookup failed ({e}); falling back to flat plane at takeoff elevation")
            s_elev1 = s_elev2 = label_elev = None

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

        for i in np.nonzero(seg_dist <= MAX_DISTANCE_M)[0]:
            z1 = up1[i] if s_elev1 is not None else up
            z2 = up2[i] if s_elev1 is not None else up
            seg = project_segment(cam, np.array([e1[i], n1[i], z1]), np.array([e2[i], n2[i], z2]))
            if seg is None:
                continue
            (x1, y1), (x2, y2) = seg
            inside, pt1, pt2 = cv2.clipLine(frame_rect, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))))
            if inside:
                cv2.line(canvas, pt1, pt2, line_colors[int(s_line[i])], LINE_THICKNESS, cv2.LINE_AA)

        for j, (name, lon, lat) in enumerate(labels):
            if haversine(drone['lat'], drone['lon'], lat, lon) > LABEL_MAX_DISTANCE_M:
                continue
            ground = (label_elev[j] + TERRAIN_OFFSET_M if label_elev is not None else terrain_elev)
            result = project_point(drone, lon, lat, ground, width, height, SENSOR_WIDTH_MM)
            if result is None:
                continue
            x, y = result
            px = int(x + LABEL_PULL_TO_CENTER * (width / 2.0 - x))
            py = int(y + LABEL_PULL_TO_CENTER * (height / 2.0 - y))
            lx, ly = px + 8, py - LABEL_POINT_GAP_PX
            if 0 <= px <= width and 0 <= py <= height:
                draw_point_marker(canvas, px, py)
            if 0 <= lx <= width and 0 <= ly <= height:
                draw_label(canvas, name, lx, ly, width, height)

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
