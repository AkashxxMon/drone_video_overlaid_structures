"""
Live single-frame overlay preview.

Draws the chainage/boundary/structure-label layers with the same projection
primitives render_core.render_video() uses for the real deliverable (project_segment,
project_point, draw_point_marker, draw_label), but for exactly one frame at a
time and on a flat ground plane (no DEM network lookups -- those belong to
the real render, not something that should fire on every keystroke/scrub).
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
import render_core as rc  # noqa: E402

_geo = None  # lazy-loaded: lines/labels/segment-index, built once per process


def _geometry():
    global _geo
    if _geo is None:
        lines, labels, line_colors, _ = rc.load_geometry_sources()
        s_lon1, s_lat1, s_lon2, s_lat2, s_line = rc.build_segment_index(lines)
        _geo = {
            'labels': labels, 'line_colors': line_colors,
            's_lon1': s_lon1, 's_lat1': s_lat1, 's_lon2': s_lon2, 's_lat2': s_lat2, 's_line': s_line,
        }
    return _geo


def render_frame(frame_bgr, drone, img_w, img_h, sensor_w_mm=None):
    """
    Returns a COPY of frame_bgr with the chainage/boundary/structure-label
    overlay drawn on top, for one already-corrected drone pose (i.e. call
    render_core.apply_correction() on the SRT record first).
    """
    geo = _geometry()
    sensor_w_mm = sensor_w_mm or rc.SENSOR_WIDTH_MM
    canvas = frame_bgr.copy()

    terrain_elev = drone['abs_alt'] - drone['rel_alt']
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(drone['lat']))

    e1 = (geo['s_lon1'] - drone['lon']) * m_per_deg_lon
    n1 = (geo['s_lat1'] - drone['lat']) * m_per_deg_lat
    e2 = (geo['s_lon2'] - drone['lon']) * m_per_deg_lon
    n2 = (geo['s_lat2'] - drone['lat']) * m_per_deg_lat
    dx, dy = e2 - e1, n2 - n1
    t = np.clip(-(e1 * dx + n1 * dy) / np.maximum(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
    seg_dist = np.hypot(e1 + t * dx, n1 + t * dy)

    cam = rc.make_camera(drone, img_w, img_h, sensor_w_mm)
    up = terrain_elev - drone['abs_alt']
    frame_rect = (0, 0, img_w, img_h)

    for i in np.nonzero(seg_dist <= rc.MAX_DISTANCE_M)[0]:
        seg = rc.project_segment(cam, np.array([e1[i], n1[i], up]), np.array([e2[i], n2[i], up]))
        if seg is None:
            continue
        (x1, y1), (x2, y2) = seg
        inside, pt1, pt2 = cv2.clipLine(frame_rect, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))))
        if inside:
            cv2.line(canvas, pt1, pt2, geo['line_colors'][int(geo['s_line'][i])], rc.LINE_THICKNESS, cv2.LINE_AA)

    for name, lon, lat, multi_line, marker_kind in geo['labels']:
        if rc.haversine(drone['lat'], drone['lon'], lat, lon) > rc.LABEL_MAX_DISTANCE_M:
            continue
        result = rc.project_point(drone, lon, lat, terrain_elev, img_w, img_h, sensor_w_mm)
        if result is None:
            continue
        x, y = result
        px = int(x + rc.LABEL_PULL_TO_CENTER * (img_w / 2.0 - x))
        py = int(y + rc.LABEL_PULL_TO_CENTER * (img_h / 2.0 - y))
        lx, ly = px + 8, py - rc.LABEL_POINT_GAP_PX
        if 0 <= px <= img_w and 0 <= py <= img_h:
            rc.draw_point_marker(canvas, px, py, marker_kind=marker_kind)
        if 0 <= lx <= img_w and 0 <= ly <= img_h:
            text_color = rc.EHT_LABEL_TEXT_COLOR_BGR if marker_kind == "tower" else (255, 255, 255)
            rc.draw_label(canvas, name, lx, ly, img_w, img_h, multi_line=multi_line, text_color_bgr=text_color)

    return canvas
