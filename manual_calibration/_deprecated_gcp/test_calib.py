"""
Synthetic ground-truth test for calib.solve_all (joint multi-frame fit).

Take real SRT records, apply a KNOWN correction, project GCPs through the
PERTURBED pose at several DIFFERENT frames (spread 1-3 points per frame --
the actual, broken-before scenario: no single frame has >=4 points), then
hand the UNPERTURBED records + those pixels to solve_all and check it
recovers the injected correction from the pooled fit.
"""

import math
import numpy as np

import calib
from calib import overlay

SRT = r"D:\video_generation\Andal_Dankuni_13-07-26\DJI_20260709103913_0001_V.SRT"
W, H = 3840, 2160

records = overlay.parse_srt(SRT)

TRUE = {'yaw_offset_deg': +0.8, 'pitch_offset_deg': -0.5, 'roll_offset_deg': +0.3,
        'pos_offset_east_m': +2.0, 'pos_offset_north_m': -3.0, 'pos_offset_up_m': +1.5}
X_TRUE = np.array([TRUE[k] for k in calib.CORRECTION_KEYS])

# spread across 4 DIFFERENT frames, 1-2 points each -- exactly what was
# broken before (no frame has the old >=4-per-frame minimum). Mixing NEAR
# and FAR distances (not just near) is what actually separates pitch from
# altitude and roll from position -- see the ill-conditioned run below.
FRAME_POINTS = {
    1500: [(60, -40), (350, 60)],
    2200: [(400, -70)],
    3100: [(50, 80), (320, -60)],
    4000: [(380, 40)],
}


def make_pairs(noise_px, rng):
    pairs = []
    for frame, offsets in FRAME_POINTS.items():
        rec = dict(records[frame + 1])
        true_rec = calib._apply_correction(rec, X_TRUE)
        terrain = true_rec['abs_alt'] - true_rec['rel_alt']
        D, U, R = overlay.camera_basis(true_rec['yaw'], true_rec['pitch'], true_rec['roll'])
        fwd_h = np.array([D[0], D[1], 0.0]); fwd_h /= np.linalg.norm(fwd_h)
        right_h = np.array([fwd_h[1], -fwd_h[0], 0.0])
        m_lon = 111320.0 * math.cos(math.radians(true_rec['lat']))
        for dist, side in offsets:
            e, n = (dist * fwd_h + side * right_h)[:2]
            lat = true_rec['lat'] + n / 111320.0
            lon = true_rec['lon'] + e / m_lon
            px = overlay.project_point(true_rec, lon, lat, terrain, W, H, 36.0)
            if px is None or not (0 <= px[0] <= W and 0 <= px[1] <= H):
                continue
            pairs.append({'frame': frame, 'px': px[0] + rng.normal(0, noise_px),
                          'py': px[1] + rng.normal(0, noise_px), 'lat': lat, 'lon': lon, 'h': 0.0})
    return pairs


def check(label, noise_px, tol_deg, tol_m, seed=42):
    rng = np.random.default_rng(seed)
    pairs = make_pairs(noise_px, rng)
    frames_used = sorted(set(p['frame'] for p in pairs))
    print(f"\n--- {label}: {len(pairs)} GCPs across frames {frames_used} "
          f"(max {max(len(v) for v in FRAME_POINTS.values())} per frame), noise sigma={noise_px}px ---")
    res = calib.solve_all(records, pairs, W, H)
    c = res['correction']
    ok = True
    for key in calib.CORRECTION_KEYS:
        want, got = TRUE[key], c[key]
        tol = tol_deg if 'deg' in key else tol_m
        mark = 'OK ' if abs(got - want) <= tol else 'FAIL'
        ok = ok and mark == 'OK '
        print(f"  {mark} {key:22s} injected={want:+7.3f}  recovered={got:+7.3f}")
    print(f"  reprojection RMS: before={res['rms_px_before']}px  after={res['rms_px_after']}px "
          f"(n_points={res['n_points']}, n_frames={res['n_frames']}, converged={res['converged']})")
    print("  per-point breakdown:")
    for pt in res['points']:
        print(f"    #{pt['index']} frame={pt['frame']}  err_before={pt['error_before_px']}px "
              f"-> err_after={pt['error_after_px']}px")
    return ok


ok1 = check("EXACT (validates conventions + multi-frame model)", 0.0, 0.01, 0.05)
ok2 = check("REALISTIC (human clicks, multi-frame)", 1.5, 0.35, 1.5)

# also confirm the previously-crashing scenario no longer raises/returns nulls
try:
    sparse = [{'frame': f, 'px': 100.0, 'py': 100.0, 'lat': records[f + 1]['lat'],
               'lon': records[f + 1]['lon'], 'h': 0.0} for f in list(FRAME_POINTS)[:3]]
    r = calib.solve_all(records, sparse, W, H)
    print(f"\nsparse (1 pt/frame x3) no longer crashes: got correction dict = {r['correction'] is not None}")
except ValueError as e:
    print(f"\nsparse (1 pt/frame x3, only 3 total) correctly rejected: {e}")

print("\nALL CHECKS PASSED" if (ok1 and ok2) else "\nSOME CHECKS FAILED")
