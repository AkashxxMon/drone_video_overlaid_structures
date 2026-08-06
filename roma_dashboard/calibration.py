"""
Core calibration engine, shared by the RoMa parameter-tuning dashboard
(server.py) and the CLI pipeline (render_averaged_calibration.py).

Design notes:
- Keyframes are distributed across [START_FRAME, last_frame], never before
  START_FRAME (the first ~500 frames tend to cover takeoff/orientation, which
  produced a severe outlier keyframe in earlier runs).
- Points fed to the PnP solve are a literal top-K by RoMa's own certainty
  score (deterministic sort + slice), not RoMa's certainty-WEIGHTED RANDOM
  sample -- "best confidence points", tunable down to a handful.
- Every keyframe's full (unmasked, ungated) 6-DOF result is always solved and
  stored; which of the 6 parameters count toward the final correction, and
  which keyframes pass the sanity gate, is decided by the caller (the
  dashboard does it live/client-side; the CLI scripts take an --exclude flag)
  so those controls don't require re-running RoMa.
"""

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

APP_DIR = Path(__file__).parent
PARENT_DIR = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(PARENT_DIR / "shared"))

torch.hub.set_dir(str(APP_DIR / "model_cache"))

import ortho_tiles as ot  # noqa: E402
import pose_solve as ps  # noqa: E402
import render_core as rc  # noqa: E402
import synth_render as sr  # noqa: E402

RUNS_DIR = APP_DIR / "runs"
START_FRAME = 500
CORRECTION_LABELS = ('dyaw', 'dpitch', 'droll', 'de', 'dn', 'du')
PITCH_CAP_DEG = 20.0  # reject keyframes whose SRT-claimed pitch falls inside
                      # [-PITCH_CAP_DEG, +PITCH_CAP_DEG] -- pitch near 0 means
                      # the gimbal is near-level/looking at the horizon rather
                      # than steeply down (DJI convention: -90 = straight
                      # down), which makes synth_render.py's ray-cast
                      # degenerate for near-horizontal pixels (ground
                      # intersection shoots out to a huge, sometimes
                      # continental-scale distance) and can hang the DEM
                      # fetch. Checked before any DEM fetch/ortho-mosaic work
                      # for that keyframe, not just before rendering.

# Auto-detected once at import time: RoMa (the GPU-accelerable part -- model
# inference + tie-point matching) uses CUDA if available, else falls back to
# CPU. Rendering (render_core.render_video, plain OpenCV) never touches this
# -- it's always CPU regardless, which is what lets it run concurrently with
# RoMa calibration for the next video in batch_roma_calibration.py.
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def keyframe_indices(total_frames, n_keyframes, start_frame=START_FRAME):
    """n_keyframes (>=3) points evenly spaced across [start_frame, last
    frame] -- never before start_frame, regardless of n_keyframes."""
    n_keyframes = max(3, int(n_keyframes))
    start = start_frame if total_frames > start_frame + n_keyframes else 0
    end = total_frames - 1
    if end <= start:
        return [start]
    idx = sorted({round(start + i * (end - start) / (n_keyframes - 1)) for i in range(n_keyframes)})
    return idx


def shifted_start_frame(total_frames, n_keyframes, start_frame=START_FRAME):
    """start_frame offset by half the keyframe spacing keyframe_indices()
    would use for this (total_frames, n_keyframes) -- gives a retry attempt
    a genuinely different set of frame indices (same count, same spacing,
    shifted) rather than re-deriving the identical positions. Used by
    calibrate_video()'s retry-on-zero-sane-keyframes fallback (see
    render_averaged_calibration.py)."""
    n_keyframes = max(3, int(n_keyframes))
    start = start_frame if total_frames > start_frame + n_keyframes else 0
    end = total_frames - 1
    if end <= start:
        return start
    spacing = (end - start) / (n_keyframes - 1)
    return round(start + spacing / 2)


def verify_seek_reliable(video_path, fps, test_idx=300, tol=5.0):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, test_idx)
    ok1, f1 = cap.read()
    cap.release()
    cap = cv2.VideoCapture(str(video_path))
    for _ in range(test_idx + 1):
        ok2, f2 = cap.read()
        if not ok2:
            break
    cap.release()
    if not (ok1 and ok2):
        return False
    diff = float(np.mean(np.abs(f1.astype(np.int16) - f2.astype(np.int16))))
    return diff <= tol


class RomaTopKMatcher:
    """RoMa dense matcher, but returns a literal top-K by certainty score
    (deterministic) instead of RoMa's own certainty-weighted random sample."""

    _instance = None
    _lock = threading.Lock()
    # Serializes the actual GPU forward pass (match_lock), separate from
    # _lock (which only guards one-time singleton construction in get()).
    # romatch's RegressionMatcher.match() is NOT safe to call concurrently
    # from multiple threads on one shared model instance: every call does
    # self.train(False) (mutates .training on every submodule in the tree),
    # CNNandDinov2.forward() can mutate self.dinov2_vitl14[0] in place, and
    # with the default upsample_preds=True it calls torch.cuda.empty_cache()
    # MID-forward-pass -- a process-wide CUDA allocator operation that can
    # stall or corrupt a different thread's in-flight forward pass. Holding
    # match_lock for the whole body caps concurrency on this step to one
    # physical forward pass at a time (across however many videos are being
    # calibrated concurrently), which also keeps GPU memory usage flat at
    # "one calibration's worth" instead of scaling with thread count.
    match_lock = threading.Lock()

    # Filenames torch.hub.load_state_dict_from_url() caches weights under
    # (its basename-of-URL default) -- used only to log whether this call is
    # about to download ~1.7GB or just load what's already on disk; if
    # romatch ever changes these URLs this check just stops firing and the
    # download happens silently as before, so it's advisory, not load-bearing.
    _WEIGHT_FILENAMES = ("roma_outdoor.pth", "dinov2_vitl14_pretrain.pth")

    @classmethod
    def _weights_cached(cls):
        checkpoints_dir = Path(torch.hub.get_dir()) / "checkpoints"
        return all((checkpoints_dir / name).exists() for name in cls._WEIGHT_FILENAMES)

    @classmethod
    def get(cls, device='cpu', log=print):
        with cls._lock:
            if cls._instance is None:
                if not cls._weights_cached():
                    log("RoMa/DINOv2 weights not found in model_cache/ -- "
                        "downloading now (~1.7GB total, needs internet, one-time only)...")
                else:
                    log("Loading cached RoMa/DINOv2 weights from model_cache/...")
                import torch.hub as hub
                torch.hub._validate_not_a_forked_repo = lambda *a, **k: True
                hub._check_repo_is_trusted = lambda *a, **k: True
                from romatch import roma_outdoor
                # use_custom_corr=True needs the compiled `local_corr` CUDA
                # extension, which isn't built/installed in this env; the
                # pure-PyTorch fallback works fine, just somewhat slower.
                cls._instance = cls(roma_outdoor(device=device, use_custom_corr=False), device)
                log("RoMa model ready.")
            return cls._instance

    def __init__(self, model, device):
        self.model = model
        self.device = device

    def match(self, real_bgr, synth_bgr, work_w, work_h, k):
        im_real = Image.fromarray(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB))
        im_synth = Image.fromarray(cv2.cvtColor(synth_bgr, cv2.COLOR_BGR2RGB))
        with self.match_lock:
            warp, certainty = self.model.match(im_real, im_synth, device=self.device)
            matches = warp.reshape(-1, 4)
            cert = certainty.reshape(-1)
            k = min(int(k), matches.shape[0])
            top_cert, top_idx = torch.topk(cert, k)
            top_matches = matches[top_idx]
            kpts_real, kpts_synth = self.model.to_pixel_coordinates(top_matches, work_h, work_w, work_h, work_w)
            return kpts_real.cpu().numpy(), kpts_synth.cpu().numpy(), top_cert.cpu().numpy()


def draw_matches(real_img, synth_img, pts_real, pts_synth, inlier_mask):
    h = max(real_img.shape[0], synth_img.shape[0])
    canvas = np.zeros((h, real_img.shape[1] + synth_img.shape[1], 3), dtype=np.uint8)
    canvas[:real_img.shape[0], :real_img.shape[1]] = real_img
    canvas[:synth_img.shape[0], real_img.shape[1]:] = synth_img
    x_off = real_img.shape[1]
    for i, (pr, ps_) in enumerate(zip(pts_real, pts_synth)):
        color = (0, 200, 0) if (inlier_mask is not None and inlier_mask[i]) else (0, 0, 220)
        p1 = (int(round(pr[0])), int(round(pr[1])))
        p2 = (int(round(ps_[0])) + x_off, int(round(ps_[1])))
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 3, color, -1, cv2.LINE_AA)
    return canvas


def process_keyframe(idx, t_s, drone, cap, mosaic, datum_shift, takeoff_elev,
                      matcher, tie_points, work_w, work_h, out_dir, log):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, real_native = cap.read()
    if not ret:
        return {'frame': idx, 't_s': t_s, 'status': 'video_ended'}
    real = cv2.resize(real_native, (work_w, work_h), interpolation=cv2.INTER_AREA)

    t0 = time.time()
    synth, world, valid = sr.render_synthetic(drone, work_w, work_h, mosaic, datum_shift, takeoff_elev, log=log)
    render_s = time.time() - t0
    if not valid.any():
        return {'frame': idx, 't_s': t_s, 'status': 'no_ground_hit', 'render_s': round(render_s, 2)}

    t0 = time.time()
    pts_real, pts_synth, cert = matcher.match(real, synth, work_w, work_h, tie_points)
    match_s = time.time() - t0

    xs = np.clip(np.round(pts_synth[:, 0]).astype(int), 0, work_w - 1)
    ys = np.clip(np.round(pts_synth[:, 1]).astype(int), 0, work_h - 1)
    world_pts = world[ys, xs]
    keep = ~np.isnan(world_pts).any(axis=1)
    world_pts, pts_real_k, pts_synth_k = world_pts[keep], pts_real[keep], pts_synth[keep]
    n_valid = len(world_pts)

    record = {'frame': int(idx), 't_s': round(t_s, 2), 'n_tie_points': int(len(pts_real)),
              'n_valid': int(n_valid), 'render_s': round(render_s, 2), 'match_s': round(match_s, 2)}

    # PnP needs points >= min_points; floor at 4 (cv2's practical minimum for
    # SOLVEPNP_ITERATIVE) but never demand more than what tie_points supplies.
    min_points = max(4, min(6, n_valid))
    result = ps.solve_pose_correction(drone, world_pts, pts_real_k, work_w, work_h,
                                       min_points=min_points) if n_valid >= min_points else None

    keyframe_dir = out_dir / f"keyframe_{idx}"
    keyframe_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(keyframe_dir / "real.jpg"), real)
    cv2.imwrite(str(keyframe_dir / "synth.jpg"), synth)
    inlier_mask = None
    if result is not None:
        inlier_mask = np.zeros(n_valid, dtype=bool)
        inlier_mask[result['inlier_idx']] = True
    cv2.imwrite(str(keyframe_dir / "matches.jpg"), draw_matches(real, synth, pts_real_k, pts_synth_k, inlier_mask))

    if result is None:
        record['status'] = 'pnp_failed'
        return record

    record.update({'status': 'ok', 'n_inliers': result['n_inliers'], 'rms_px': round(result['rms_px'], 3),
                   **{k: round(result[k], 4) for k in CORRECTION_LABELS}})
    return record


def run_calibration(video_path, srt_path, row_idx, n_keyframes, tie_points, state, state_lock, stop_event, log,
                     start_frame=START_FRAME):
    """Runs in a background thread; writes progress into `state` (dict) under
    `state_lock` as each keyframe completes, so /api/status can poll it.

    start_frame: overrides START_FRAME as the floor of the evenly-spaced
    keyframe range -- used by calibrate_video()'s retry-with-shifted-keyframes
    fallback (see render_averaged_calibration.py) to get a genuinely
    different set of frame indices than a prior failed attempt, without
    changing n_keyframes/spacing itself."""
    try:
        out_dir = RUNS_DIR / str(row_idx)
        if out_dir.exists():
            import shutil
            shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        log("Parsing SRT...")
        records = rc.parse_srt(str(srt_path))
        if not rc.has_orientation(records):
            raise RuntimeError("SRT has no gimbal orientation -- this tool requires full yaw/pitch/roll telemetry")
        smoothed = rc.smooth_srt_records(records, rc.SMOOTH_WINDOW)

        log("Building/loading ortho mosaic...")
        lat_min, lat_max, lon_min, lon_max = ot.bbox_from_records(records)
        mosaic = ot.build_mosaic(lat_min, lat_max, lon_min, lon_max,
                                  cache_dir=str(APP_DIR / "testing" / "ortho_cache"),
                                  mosaic_cache_dir=str(APP_DIR / "testing" / "ortho"), log=log)

        log("Computing DEM datum shift...")
        datum_shift, takeoff_elev = sr.compute_datum_shift(records, log=log)

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        native_w, native_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        work_w, work_h = sr.working_resolution(native_w, native_h)

        indices = keyframe_indices(total_frames, n_keyframes, start_frame=start_frame)
        log(f"{len(indices)} keyframes distributed across frames [{indices[0]}, {indices[-1]}] "
            f"(of {total_frames} total, start floor={start_frame})")

        log(f"RoMa device: {DEVICE}" + (" (no GPU detected, using CPU)" if DEVICE == 'cpu' else ""))
        matcher = RomaTopKMatcher.get(device=DEVICE, log=log)

        with state_lock:
            state['status'] = 'running'
            state['total_keyframes'] = len(indices)
            state['total_frames'] = total_frames
            state['current'] = 0
            state['keyframes'] = []

        for n, idx in enumerate(indices):
            if stop_event.is_set():
                with state_lock:
                    state['status'] = 'stopped'
                log("Stopped by user.")
                cap.release()
                return
            drone = rc.srt_lookup(smoothed, idx)
            if abs(drone['pitch']) < PITCH_CAP_DEG:
                rec = {'frame': idx, 't_s': round(idx / fps, 2), 'status': 'pitch_near_horizon',
                       'pitch': round(drone['pitch'], 2)}
            else:
                rec = process_keyframe(idx, idx / fps, drone, cap, mosaic, datum_shift, takeoff_elev,
                                        matcher, tie_points, work_w, work_h, out_dir, log)
            with state_lock:
                state['keyframes'].append(rec)
                state['current'] = n + 1
            log(f"[{n + 1}/{len(indices)}] frame {idx} ({idx / fps:.1f}s): {rec['status']}")

        cap.release()
        with state_lock:
            state['status'] = 'done'
        log("Calibration run complete.")
    except Exception as e:
        with state_lock:
            state['status'] = 'error'
            state['error'] = str(e)
        log(f"ERROR: {e}")
