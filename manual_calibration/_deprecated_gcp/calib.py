"""
GCP-based camera calibration for the chainage overlay pipeline.

The overlay script's calibration knobs (YAW_OFFSET_DEG, PITCH_OFFSET_DEG,
ROLL_OFFSET_DEG, POS_OFFSET_EAST/NORTH/UP_M) are each a SINGLE constant
applied to every frame of the flight -- not a per-frame pose. So rather than
solving a full 6-DOF camera pose per tagged frame (which needs >=4 points
on that ONE frame -- rarely how people actually tag GCPs; more naturally
you tag one distinctive feature per frame across several frames), this
solves ONE JOINT least-squares fit: find the single shared correction that,
applied to every point's own frame's SRT-reported pose, best explains ALL
the tagged pixel positions at once -- regardless of how they're spread
across frames. As few as 1-2 points per frame is fine as long as the total
is >=4 (6+ recommended).

This is also a BETTER-conditioned problem than single-frame PnP: from one
heading, a position offset and a yaw offset can look similar in the image;
across frames with genuinely different headings (normal for a corridor
survey), they pull apart, so multi-frame data actually helps identifiability.

All camera-model conventions (ENU frame, camera_basis yaw/pitch/roll
composition, focal-length-to-pixels conversion, project_point itself) are
imported from the overlay script so the two can never disagree.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

OVERLAY_SCRIPT = Path(r"D:\video_generation\Andal_Dankuni_13-07-26\overlay_chainage_on_video_copy.py")

_spec = importlib.util.spec_from_file_location('overlay_mod', OVERLAY_SCRIPT)
overlay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(overlay)

CORRECTION_KEYS = ('yaw_offset_deg', 'pitch_offset_deg', 'roll_offset_deg',
                   'pos_offset_east_m', 'pos_offset_north_m', 'pos_offset_up_m')


def _srt_lookup(records, frame, srt_offset_frames=0):
    """Same video-frame -> SRT FrameCnt convention as the render loop's +1."""
    key = int(frame) + 1 + srt_offset_frames
    return records.get(key) or records[min(records, key=lambda k: abs(k - key))]


def _apply_correction(rec, correction):
    """Returns a corrected copy of an SRT record, using the EXACT same
    formulas as the overlay script's --yaw/pitch/roll-offset-deg and
    --pos-offset-east/north/up-m flags (main()'s offset-application block)."""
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


def _predict_pixel(rec, correction, lon, lat, h, img_w, img_h, sensor_w_mm):
    r2 = _apply_correction(rec, correction)
    terrain_elev = r2['abs_alt'] - r2['rel_alt']
    return overlay.project_point(r2, lon, lat, terrain_elev + h, img_w, img_h, sensor_w_mm)


def solve_all(records, pairs, img_w, img_h, sensor_w_mm=36.0, srt_offset_frames=0):
    """
    Joint fit across every tagged GCP, however they're spread across frames.
    Returns the shared correction, before/after reprojection RMS, and a
    per-point breakdown (frame, pixel, predicted pixel, individual error)
    for every single one of the input points.
    """
    if len(pairs) < 4:
        raise ValueError(f"need at least 4 GCPs total (across any number of frames), got {len(pairs)}")

    obs = []  # (rec, lon, lat, h, px, py, frame)
    for p in pairs:
        rec = _srt_lookup(records, p['frame'], srt_offset_frames)
        obs.append((rec, p['lon'], p['lat'], float(p.get('h') or 0.0), p['px'], p['py'], int(p['frame'])))

    def residuals(x):
        out = np.empty(2 * len(obs))
        for i, (rec, lon, lat, h, px, py, _f) in enumerate(obs):
            pred = _predict_pixel(rec, x, lon, lat, h, img_w, img_h, sensor_w_mm)
            if pred is None:
                out[2 * i:2 * i + 2] = 1e4  # point fell behind the camera under this guess
            else:
                out[2 * i], out[2 * i + 1] = pred[0] - px, pred[1] - py
        return out

    x0 = np.zeros(6)
    r0 = residuals(x0)
    fit = least_squares(residuals, x0, method='lm', max_nfev=2000)
    x = fit.x
    r1 = residuals(x)

    def rms(r):
        return float(np.sqrt((r ** 2).mean()))

    points = []
    for i, (rec, lon, lat, h, px, py, frame) in enumerate(obs):
        pred0 = _predict_pixel(rec, x0, lon, lat, h, img_w, img_h, sensor_w_mm)
        pred1 = _predict_pixel(rec, x, lon, lat, h, img_w, img_h, sensor_w_mm)
        err0 = math.hypot(*(r0[2 * i:2 * i + 2]))
        err1 = math.hypot(*(r1[2 * i:2 * i + 2]))
        points.append({
            'index': i + 1, 'frame': frame, 'px': px, 'py': py, 'h': h,
            'pred_px_before': None if pred0 is None else round(pred0[0], 1),
            'pred_py_before': None if pred0 is None else round(pred0[1], 1),
            'error_before_px': round(err0, 1),
            'pred_px_after': None if pred1 is None else round(pred1[0], 1),
            'pred_py_after': None if pred1 is None else round(pred1[1], 1),
            'error_after_px': round(err1, 1),
        })

    correction = {k: round(float(v), 3) for k, v in zip(CORRECTION_KEYS, x)}
    return {
        'n_points': len(obs),
        'n_frames': len(set(o[6] for o in obs)),
        'correction': correction,
        'rms_px_before': round(rms(r0), 1),
        'rms_px_after': round(rms(r1), 1),
        'points': points,
        'converged': bool(fit.success),
    }
