"""
PnP-based pose-correction solver: given 2D-3D correspondences between a real
video frame and its synthetic render (synth_render.py's world-coordinate
side-car array), solves for the (dyaw,dpitch,droll,de,dn,du) correction that
explains the real frame better than the SRT-claimed pose.

This is the highest-risk correctness point in the whole prototype -- getting
the ENU<->OpenCV-camera-frame convention or a sign wrong here would silently
produce confidently-wrong corrections, exactly the failure mode the project's
two prior automatic-calibration attempts suffered from. Hence `--selftest`:
inject a known offset into a fabricated pose, verify solvePnPRansac +
decomposition recovers it, BEFORE this is ever used on real video data.

Derivation (see module docstring comments inline for the exact algebra): object
points are expressed in the SRT-CLAIMED camera's own OpenCV-style frame
(X-right, Y-down, Z-forward) via M_claimed = [[R],[-U],[D]] (rows), where
(D,U,R) = render_core.camera_basis(claimed_yaw, claimed_pitch, claimed_roll).
cv2.solvePnPRansac then returns (R_solve, t_solve) such that
    P_true_cam = R_solve @ P_obj + t_solve
Since P_obj = M_claimed @ P_enu (P_enu = ENU offset from claimed camera to the
world point), and the true camera's own frame matrix is M_true, algebra gives:
    M_true = R_solve @ M_claimed
    correction_offset_enu = -(M_true.T @ t_solve)
M_true's rows are (R_true, -U_true, D_true) by the same convention as
M_claimed, so it decomposes back into (yaw_true, pitch_true, roll_true) via
camera_basis's own construction, and diffing against the claimed pose's
(yaw, pitch, roll) gives (dyaw, dpitch, droll).
"""

import argparse
import math
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
import render_core as rc  # noqa: E402

PNP_RANSAC_TIMEOUT_S = 30.0


def _ang_diff_deg(a, b):
    """a - b, wrapped to (-180, 180]."""
    return (a - b + 180.0) % 360.0 - 180.0


def _camera_frame_matrix(yaw_deg, pitch_deg, roll_deg):
    D, U, R = rc.camera_basis(yaw_deg, pitch_deg, roll_deg)
    return np.array([R, -U, D])  # rows: Xc, Yc, Zc (OpenCV convention)


def _decompose_camera_matrix(M):
    """Inverse of _camera_frame_matrix: given a camera-frame matrix (rows
    Xc,Yc,Zc = R,-U,D in ENU), recover (yaw_deg, pitch_deg, roll_deg)."""
    R_true, U_true, D_true = M[0], -M[1], M[2]
    pitch = math.degrees(math.asin(np.clip(D_true[2], -1.0, 1.0)))
    yaw = math.degrees(math.atan2(D_true[0], D_true[1]))
    # Pre-roll (yaw,pitch)-only basis, to isolate roll as the rotation of R
    # about D from R0 to R_true (matches camera_basis's own roll formula).
    D0, U0, R0 = rc.camera_basis(yaw, pitch, 0.0)
    C = np.cross(D0, R0)
    cos_roll = float(np.dot(R_true, R0))
    sin_roll = float(np.dot(R_true, C))
    roll = math.degrees(math.atan2(sin_roll, cos_roll))
    return yaw, pitch, roll


def solve_pose_correction(drone, world_latlonelev, pixels_xy, img_w, img_h,
                           sensor_w_mm=rc.SENSOR_WIDTH_MM, reproj_threshold_px=4.0, min_points=8):
    """
    drone: SRT-claimed pose record (lat/lon/abs_alt/yaw/pitch/roll/focal_len/dzoom_ratio).
    world_latlonelev: (N,3) array of matched points' (lat, lon, elev) -- from
      synth_render's side-car array, indexed at the synthetic image's match pixels.
    pixels_xy: (N,2) array of the corresponding REAL-frame (u,v) pixel coords.
    Returns None if too few points or RANSAC fails; otherwise a dict with
    dyaw/dpitch/droll (deg), de/dn/du (m), n_inliers, n_matches, rms_px.
    """
    world_latlonelev = np.asarray(world_latlonelev, dtype=np.float64)
    pixels_xy = np.asarray(pixels_xy, dtype=np.float64)
    if len(world_latlonelev) < min_points:
        return None

    lat0, lon0 = drone['lat'], drone['lon']
    east = (world_latlonelev[:, 1] - lon0) * 111320.0 * math.cos(math.radians(lat0))
    north = (world_latlonelev[:, 0] - lat0) * 111320.0
    up = world_latlonelev[:, 2] - drone['abs_alt']
    pts_enu = np.stack([east, north, up], axis=-1)

    M_claimed = _camera_frame_matrix(drone['yaw'], drone['pitch'], drone['roll'])
    obj_pts = (pts_enu @ M_claimed.T).astype(np.float64)
    img_pts = pixels_xy.astype(np.float64)

    eff_focal = drone['focal_len'] * drone['dzoom_ratio']
    fx = fy = (img_w * eff_focal) / sensor_w_mm
    cx, cy = img_w / 2.0, img_h / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros(4)

    # Nearly-degenerate point geometry (e.g. a keyframe looking straight down
    # a long, textureless rail corridor) can make solvePnPRansac's 5000
    # allowed trials -- each an iterative LM refinement -- pathologically
    # slow (minutes+) despite being technically bounded. Run it in a
    # daemon thread with a wall-clock timeout so one bad keyframe can't
    # stall an entire batch; solvePnPRansac releases the GIL during its C++
    # work, so the timing thread and this call genuinely run concurrently.
    # On timeout the worker thread is abandoned (daemon=True, no API to
    # cancel a C++ call in progress) and this keyframe is treated the same
    # as any other PnP failure -- caller already handles that (falls back to
    # all-zero correction if every keyframe ends up this way).
    pnp_result = {}

    def _run_pnp():
        pnp_result['value'] = cv2.solvePnPRansac(
            obj_pts, img_pts, K, dist,
            reprojectionError=reproj_threshold_px, confidence=0.999, iterationsCount=5000,
            flags=cv2.SOLVEPNP_ITERATIVE)

    worker = threading.Thread(target=_run_pnp, daemon=True)
    worker.start()
    worker.join(PNP_RANSAC_TIMEOUT_S)
    if worker.is_alive() or 'value' not in pnp_result:
        return None
    ok, rvec, tvec, inliers = pnp_result['value']
    if not ok or inliers is None or len(inliers) < min_points:
        return None
    inliers = inliers.ravel()

    R_solve, _ = cv2.Rodrigues(rvec)
    t_solve = tvec.ravel()
    M_true = R_solve @ M_claimed
    correction_offset = -(M_true.T @ t_solve)  # ENU (de, dn, du)
    yaw_true, pitch_true, roll_true = _decompose_camera_matrix(M_true)

    reproj, _ = cv2.projectPoints(obj_pts[inliers], rvec, tvec, K, dist)
    reproj = reproj.reshape(-1, 2)
    rms_px = float(np.sqrt(np.mean(np.sum((reproj - img_pts[inliers]) ** 2, axis=1))))

    de, dn, du = (float(x) for x in correction_offset)
    return {
        'dyaw': _ang_diff_deg(yaw_true, drone['yaw']),
        'dpitch': pitch_true - drone['pitch'],
        'droll': _ang_diff_deg(roll_true, drone['roll']),
        'de': de, 'dn': dn, 'du': du,
        'n_matches': len(obj_pts), 'n_inliers': int(len(inliers)), 'rms_px': rms_px,
        'inlier_idx': inliers,  # indices into the input world_latlonelev/pixels_xy arrays
    }


def _enu_to_latlon(lat0, lon0, east, north):
    lat = lat0 + north / 111320.0
    lon = lon0 + east / (111320.0 * math.cos(math.radians(lat0)))
    return lat, lon


def _selftest(n_points=200, pixel_noise_px=0.0, n_outliers=0, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    claimed = {'lat': 21.0, 'lon': 79.07, 'abs_alt': 379.0, 'rel_alt': 161.0,
               'yaw': 136.5, 'pitch': -43.0, 'roll': 0.0, 'focal_len': 24.0, 'dzoom_ratio': 1.0}
    injected = (1.5, -0.8, 0.3, 5.0, -3.0, 2.0)  # dyaw, dpitch, droll, de, dn, du
    true = rc.apply_correction(claimed, injected)

    img_w, img_h = 1280, 720
    sensor_w_mm = rc.SENSOR_WIDTH_MM
    eff_focal = true['focal_len'] * true['dzoom_ratio']
    fx = fy = (img_w * eff_focal) / sensor_w_mm
    cx, cy = img_w / 2.0, img_h / 2.0

    D_true, U_true, R_true = rc.camera_basis(true['yaw'], true['pitch'], true['roll'])
    depths = rng.uniform(50.0, 300.0, n_points)
    a = rng.uniform(-0.35, 0.35, n_points)
    b = rng.uniform(-0.2, 0.2, n_points)
    P = depths[:, None] * (D_true[None] + a[:, None] * R_true[None] + b[:, None] * U_true[None])

    world_lat, world_lon = _enu_to_latlon(true['lat'], true['lon'], P[:, 0], P[:, 1])
    world_elev = true['abs_alt'] + P[:, 2]
    world_latlonelev = np.stack([world_lat, world_lon, world_elev], axis=-1)

    pixels = np.stack([cx + fx * a, cy - fy * b], axis=-1)
    if pixel_noise_px > 0:
        pixels = pixels + rng.normal(0, pixel_noise_px, pixels.shape)
    if n_outliers > 0:
        idx = rng.choice(n_points, n_outliers, replace=False)
        pixels[idx] += rng.uniform(-200, 200, (n_outliers, 2))

    result = solve_pose_correction(claimed, world_latlonelev, pixels, img_w, img_h, sensor_w_mm)
    if result is None:
        print("SELFTEST FAILED: solve_pose_correction returned None")
        return False

    labels = ('dyaw', 'dpitch', 'droll', 'de', 'dn', 'du')
    tol = 0.5 if (pixel_noise_px > 0 or n_outliers > 0) else 1e-2
    ok = True
    for label, expected, got in zip(labels, injected, (result['dyaw'], result['dpitch'], result['droll'],
                                                        result['de'], result['dn'], result['du'])):
        err = abs(got - expected)
        status = "OK" if err <= tol else "FAIL"
        if err > tol:
            ok = False
        if verbose:
            print(f"  {label}: injected={expected:+.4f} recovered={got:+.4f} err={err:.4f} [{status}]")
    if verbose:
        print(f"  n_matches={result['n_matches']} n_inliers={result['n_inliers']} rms_px={result['rms_px']:.4f}")
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()

    if args.selftest:
        print("Self-test 1/3: exact, noiseless, no outliers (recovers correction to ~1e-2 tolerance)")
        r1 = _selftest(pixel_noise_px=0.0, n_outliers=0)
        print("Self-test 2/3: 0.5px gaussian pixel noise, no outliers")
        r2 = _selftest(pixel_noise_px=0.5, n_outliers=0)
        print("Self-test 3/3: 0.5px pixel noise + 15% outliers (tests RANSAC rejection)")
        r3 = _selftest(pixel_noise_px=0.5, n_outliers=30)
        if r1 and r2 and r3:
            print("ALL SELFTESTS PASSED")
        else:
            print("SELFTEST FAILURE -- do not proceed to real video data until this is fixed")
            raise SystemExit(1)
    else:
        parser.print_help()
