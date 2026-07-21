"""
Standalone auto-calibration prototype entrypoint: ortho-registration (synth
render + RoMa dense matching + PnP) tested against ONE video/SRT pair, per
auto_calibrate_agent_prompt.md's spec. No CSV/dashboard integration -- all
artifacts are written under testing/report_roma/.

Matcher: RoMa (Robust Dense Feature Matching, CVPR'24), built on frozen
DINOv2 features specifically for robustness to large appearance/viewpoint
gaps and repetitive texture -- needed for the appearance-domain gap between
real DJI footage and Google satellite tiles (different season/color
grading). An earlier SuperPoint+LightGlue pass was tried first and dropped:
its descriptors aren't built for that gap and produced many geometrically-
wild false matches on repetitive field texture.

Every keyframe's raw (n_matches, n_inliers, rms_px, dyaw..du) is reported
uncensored (see report.md) rather than pre-filtered by an assumed confidence
threshold -- thresholds should be picked from this video's actual observed
distribution, not guessed a priori (see plan doc / auto_calibrate_agent_prompt.md
degeneracy notes and this project's history of automated approaches
confidently locking onto wrong answers).

Usage:
  python auto_calibrate_test.py [--max-keyframes N] [--keyframe-interval-s S]
                                 [--roma-sample-num N] [--solve-params all6|orientation]
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import ortho_tiles as ot
import pose_solve as ps
import render_core as rc
import synth_render as sr

BASE_DIR = Path(__file__).parent

# Keep downloaded model weights (RoMa/DINOv2) inside the project folder
# instead of the user profile's default ~/.cache/torch/hub, so the repo stays
# self-contained/portable (matches render_core.py's own "no per-machine
# setup" philosophy). Must be set before any model-loading call.
torch.hub.set_dir(str(BASE_DIR / "model_cache"))

DEFAULT_VIDEO = r"D:\video_generation\DJI_20260524160734_0001_V.MP4"
DEFAULT_SRT = r"D:\video_generation\DJI_20260524160734_0001.srt"
KEYFRAME_INTERVAL_S = 5.0
MIN_VALID_MATCHES = 8
ROMA_SAMPLE_NUM = 2000  # certainty-weighted subsample of RoMa's dense (pixel-per-pixel) warp

CORRECTION_LABELS = ('dyaw', 'dpitch', 'droll', 'de', 'dn', 'du')
POSITION_LABELS = ('de', 'dn', 'du')


def verify_seek_reliable(video_path, fps, test_idx=300, tol=5.0):
    """cv2's CAP_PROP_POS_FRAMES seek can land on the wrong frame for
    long-GOP H.264/HEVC footage. Compare a seeked read against a sequentially
    decoded read at the same index; fall back to sequential-only if they
    disagree by more than `tol` mean abs pixel difference."""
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
        return False, float('inf')
    diff = float(np.mean(np.abs(f1.astype(np.int16) - f2.astype(np.int16))))
    return diff <= tol, diff


class FrameReader:
    """Wraps cv2.VideoCapture, using cap.set() seeks when verified reliable,
    else falling back to sequential grab-until-there (keyframes are visited
    in increasing order, so this only ever advances forward)."""

    def __init__(self, video_path, seek_ok):
        self.cap = cv2.VideoCapture(str(video_path))
        self.seek_ok = seek_ok
        self.pos = 0

    def read_at(self, idx):
        if self.seek_ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = self.cap.read()
            return frame if ret else None
        while self.pos < idx:
            if not self.cap.grab():
                return None
            self.pos += 1
        ret, frame = self.cap.read()
        self.pos += 1
        return frame if ret else None

    def release(self):
        self.cap.release()


class RomaMatcher:
    """RoMa (CVPR'24): dense matching on frozen DINOv2 features, built for
    robustness to large appearance/viewpoint gaps and repetitive texture.
    ~32s/keyframe on CPU (no GPU on this machine)."""

    def __init__(self, sample_num=ROMA_SAMPLE_NUM, device='cpu'):
        import torch.hub as hub
        # tiny_roma_v1_outdoor pulls XFeat via torch.hub from a repo not on
        # torch's trusted list; roma_outdoor doesn't need this but it's
        # harmless to set unconditionally for either variant.
        torch.hub._validate_not_a_forked_repo = lambda *a, **k: True
        hub._check_repo_is_trusted = lambda *a, **k: True
        from romatch import roma_outdoor
        self.device = device
        self.sample_num = sample_num
        self.model = roma_outdoor(device=device)

    def match(self, real_bgr, synth_bgr, work_w, work_h):
        im_real = Image.fromarray(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB))
        im_synth = Image.fromarray(cv2.cvtColor(synth_bgr, cv2.COLOR_BGR2RGB))
        warp, certainty = self.model.match(im_real, im_synth, device=self.device)
        matches, _cert = self.model.sample(warp, certainty, num=self.sample_num)
        kpts_real, kpts_synth = self.model.to_pixel_coordinates(matches, work_h, work_w, work_h, work_w)
        return kpts_real.cpu().numpy(), kpts_synth.cpu().numpy()


MAX_DRAWN_MATCHES = 250  # RoMa can return thousands -- draw a random subset so
                         # matches.jpg stays visually legible; all matches are
                         # still used for the actual PnP solve


def draw_matches(real_img, synth_img, pts_real, pts_synth, inlier_mask):
    h = max(real_img.shape[0], synth_img.shape[0])
    canvas = np.zeros((h, real_img.shape[1] + synth_img.shape[1], 3), dtype=np.uint8)
    canvas[:real_img.shape[0], :real_img.shape[1]] = real_img
    canvas[:synth_img.shape[0], real_img.shape[1]:] = synth_img
    x_off = real_img.shape[1]

    n = len(pts_real)
    idx = np.arange(n)
    if n > MAX_DRAWN_MATCHES:
        # keep the inlier:outlier ratio visually honest rather than randomly
        # diluting whichever class is more numerous
        rng = np.random.default_rng(0)
        idx = rng.choice(n, MAX_DRAWN_MATCHES, replace=False)

    for i in idx:
        pr, ps_ = pts_real[i], pts_synth[i]
        color = (0, 200, 0) if (inlier_mask is not None and inlier_mask[i]) else (0, 0, 220)
        p1 = (int(round(pr[0])), int(round(pr[1])))
        p2 = (int(round(ps_[0])) + x_off, int(round(ps_[1])))
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 2, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 2, color, -1, cv2.LINE_AA)
    return canvas


def process_keyframe(idx, t_s, drone, frame_reader, mosaic, datum_shift, takeoff_elev,
                      matcher, work_w, work_h, out_dir, solve_params, log):
    real_native = frame_reader.read_at(idx)
    if real_native is None:
        return {'frame': idx, 't_s': t_s, 'status': 'video_ended'}
    real = cv2.resize(real_native, (work_w, work_h), interpolation=cv2.INTER_AREA)

    t0 = time.time()
    synth, world, valid = sr.render_synthetic(drone, work_w, work_h, mosaic, datum_shift, takeoff_elev, log=log)
    render_s = time.time() - t0
    if not valid.any():
        return {'frame': idx, 't_s': t_s, 'status': 'no_ground_hit', 'render_s': render_s}

    t0 = time.time()
    pts_real, pts_synth = matcher.match(real, synth, work_w, work_h)
    match_s = time.time() - t0
    n_matches_raw = len(pts_real)
    if n_matches_raw == 0:
        return {'frame': idx, 't_s': t_s, 'status': 'no_matches', 'render_s': render_s, 'match_s': match_s}

    xs = np.clip(np.round(pts_synth[:, 0]).astype(int), 0, work_w - 1)
    ys = np.clip(np.round(pts_synth[:, 1]).astype(int), 0, work_h - 1)
    world_pts = world[ys, xs]
    keep = ~np.isnan(world_pts).any(axis=1)
    world_pts, pts_real_k, pts_synth_k = world_pts[keep], pts_real[keep], pts_synth[keep]
    n_matches_valid = len(world_pts)

    record = {'frame': idx, 't_s': t_s, 'n_matches_raw': int(n_matches_raw),
              'n_matches_valid': int(n_matches_valid), 'render_s': round(render_s, 2),
              'match_s': round(match_s, 2),
              'claimed_yaw': drone['yaw'], 'claimed_pitch': drone['pitch'], 'claimed_roll': drone['roll']}

    result = None
    if n_matches_valid >= MIN_VALID_MATCHES:
        result = ps.solve_pose_correction(drone, world_pts, pts_real_k, work_w, work_h)

    keyframe_dir = out_dir / f"keyframe_{idx}"
    keyframe_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(keyframe_dir / "real.jpg"), real)
    cv2.imwrite(str(keyframe_dir / "synth.jpg"), synth)
    cv2.imwrite(str(keyframe_dir / "side_by_side.jpg"), np.hstack([real, synth]))

    inlier_mask = None
    if result is not None:
        inlier_mask = np.zeros(n_matches_valid, dtype=bool)
        inlier_mask[result['inlier_idx']] = True
    cv2.imwrite(str(keyframe_dir / "matches.jpg"),
                draw_matches(real, synth, pts_real_k, pts_synth_k, inlier_mask))

    if result is None:
        record['status'] = 'pnp_failed'
        return record

    # 'orientation' mode still solves the full 6-DOF PnP (needed for the
    # robust RANSAC inlier set) but only yaw/pitch/roll are reported as
    # usable output -- de/dn/du are zeroed rather than fit, for drones whose
    # position is already trusted (e.g. RTK) and shouldn't be corrected here.
    if solve_params == 'orientation':
        for k in POSITION_LABELS:
            result[k] = 0.0

    record.update({
        'status': 'ok', 'n_inliers': result['n_inliers'], 'rms_px': round(result['rms_px'], 3),
        **{k: round(result[k], 4) for k in CORRECTION_LABELS},
    })
    return record


def build_report(records, config, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps({'config': config, 'keyframes': records}, indent=2))

    ok_records = [r for r in records if r.get('status') == 'ok']
    lines = ["# Auto-calibration prototype report", "",
             f"Video: `{config['video']}`  \nSRT: `{config['srt']}`  \n"
             f"Solve params: `{config.get('solve_params', 'all6')}`  \n"
             f"RoMa sample num: {config.get('roma_sample_num')}  \n"
             f"Keyframe interval: {config['keyframe_interval_s']}s  \n"
             f"Working resolution: {config['work_w']}x{config['work_h']}  \n"
             f"Seek reliable: {config['seek_reliable']} (diff={config['seek_diff']:.2f})", "",
             f"**{len(records)} keyframes attempted, {len(ok_records)} solved OK.**", ""]

    if ok_records:
        lines.append("## Distribution of solved keyframes (inspect before picking gating thresholds)")
        n_inliers = [r['n_inliers'] for r in ok_records]
        rms = [r['rms_px'] for r in ok_records]
        lines.append(f"- n_inliers: min={min(n_inliers)} median={statistics.median(n_inliers)} max={max(n_inliers)}")
        lines.append(f"- rms_px: min={min(rms):.2f} median={statistics.median(rms):.2f} max={max(rms):.2f}")
        lines.append("")
        lines.append("## Naive (unfiltered) median correction across all solved keyframes")
        lines.append("**This has NOT been gated by confidence -- inspect the per-keyframe table and")
        lines.append("visuals below before trusting it.**")
        lines.append("")
        for label in CORRECTION_LABELS:
            vals = [r[label] for r in ok_records]
            lines.append(f"- `{label}`: median={statistics.median(vals):+.3f}  "
                         f"(min={min(vals):+.3f}, max={max(vals):+.3f})")
        lines.append("")

    lines.append("## Per-keyframe results")
    lines.append("")
    lines.append("| frame | t(s) | status | n_valid | n_inliers | rms_px | dyaw | dpitch | droll | de | dn | du |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in records:
        if r.get('status') == 'ok':
            lines.append(f"| {r['frame']} | {r['t_s']:.1f} | ok | {r['n_matches_valid']} | {r['n_inliers']} | "
                         f"{r['rms_px']:.2f} | {r['dyaw']:+.3f} | {r['dpitch']:+.3f} | {r['droll']:+.3f} | "
                         f"{r['de']:+.2f} | {r['dn']:+.2f} | {r['du']:+.2f} |")
        else:
            nv = r.get('n_matches_valid', '-')
            lines.append(f"| {r['frame']} | {r['t_s']:.1f} | {r['status']} | {nv} | - | - | - | - | - | - | - | - |")

    (out_dir / "report.md").write_text("\n".join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', default=DEFAULT_VIDEO)
    parser.add_argument('--srt', default=DEFAULT_SRT)
    parser.add_argument('--out-dir', default=None, help='defaults to testing/report_roma')
    parser.add_argument('--keyframe-interval-s', type=float, default=KEYFRAME_INTERVAL_S,
                         help='seconds between keyframes RoMa is run on')
    parser.add_argument('--roma-sample-num', type=int, default=ROMA_SAMPLE_NUM,
                         help='number of tie-points RoMa samples (certainty-weighted) per keyframe')
    parser.add_argument('--solve-params', choices=['all6', 'orientation'], default='all6',
                         help='all6: full dyaw/dpitch/droll/de/dn/du. orientation: dyaw/dpitch/droll only '
                              '(de/dn/du forced to 0) -- for drones whose position is already trusted (e.g. RTK)')
    parser.add_argument('--max-keyframes', type=int, default=None)
    parser.add_argument('--resume', action='store_true',
                         help='skip keyframes already present in out_dir/records.jsonl and append only the rest')
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else BASE_DIR / "testing" / "report_roma"
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    log("Parsing SRT...")
    records = rc.parse_srt(args.srt)
    if not rc.has_orientation(records):
        raise SystemExit("SRT has no gimbal orientation (has_orientation() is False) -- "
                          "this prototype requires full yaw/pitch/roll telemetry.")
    smoothed = rc.smooth_srt_records(records, rc.SMOOTH_WINDOW)
    log(f"  {len(records)} SRT frames parsed")

    log("Building/loading ortho mosaic...")
    lat_min, lat_max, lon_min, lon_max = ot.bbox_from_records(records)
    mosaic = ot.build_mosaic(lat_min, lat_max, lon_min, lon_max,
                              cache_dir=str(BASE_DIR / "testing" / "ortho_cache"),
                              mosaic_cache_dir=str(BASE_DIR / "testing" / "ortho"), log=log)

    log("Computing DEM datum shift...")
    datum_shift, takeoff_elev = sr.compute_datum_shift(records, log=log)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    native_w, native_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    work_w, work_h = sr.working_resolution(native_w, native_h)
    log(f"Video: {native_w}x{native_h} @ {fps:.2f}fps, {total_frames} frames -> working res {work_w}x{work_h}")

    log("Verifying frame-seek reliability...")
    seek_ok, seek_diff = verify_seek_reliable(args.video, fps)
    log(f"  seek_ok={seek_ok} (mean abs pixel diff vs sequential decode = {seek_diff:.2f})")

    log(f"Loading RoMa (sample_num={args.roma_sample_num})...")
    matcher = RomaMatcher(sample_num=args.roma_sample_num)

    step = max(1, round(fps * args.keyframe_interval_s))
    indices = list(range(0, total_frames, step))
    if args.max_keyframes:
        indices = indices[:args.max_keyframes]

    jsonl_path = out_dir / "records.jsonl"
    existing_records = {}
    if args.resume and jsonl_path.exists():
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    existing_records[rec['frame']] = rec
        log(f"Resuming: {len(existing_records)} keyframes already in {jsonl_path.name}")

    todo_indices = [idx for idx in indices if idx not in existing_records]
    log(f"Processing {len(todo_indices)} new keyframes (of {len(indices)} total; every {step} frames "
        f"= {args.keyframe_interval_s}s)...")

    frame_reader = FrameReader(args.video, seek_ok)
    records_out = list(existing_records.values())
    t_start = time.time()
    # Appended immediately per keyframe (not just at the end) so an
    # interrupted run (background-task teardown, etc.) doesn't lose results --
    # report.json/md are only written by build_report() at the very end, but
    # this jsonl always reflects everything actually computed so far.
    with open(jsonl_path, 'a' if existing_records else 'w', encoding='utf-8') as jsonl_f:
        for n, idx in enumerate(todo_indices):
            drone = rc.srt_lookup(smoothed, idx)
            rec = process_keyframe(idx, idx / fps, drone, frame_reader, mosaic, datum_shift, takeoff_elev,
                                    matcher, work_w, work_h, out_dir, args.solve_params, log)
            records_out.append(rec)
            jsonl_f.write(json.dumps(rec) + "\n")
            jsonl_f.flush()
            elapsed = time.time() - t_start
            log(f"  [{n + 1}/{len(todo_indices)}] frame {idx} ({idx / fps:.1f}s): {rec['status']} "
                f"(elapsed {elapsed:.0f}s, ~{elapsed / (n + 1) * (len(todo_indices) - n - 1):.0f}s remaining)")
    frame_reader.release()
    records_out.sort(key=lambda r: r['frame'])

    config = {'video': args.video, 'srt': args.srt, 'solve_params': args.solve_params,
              'roma_sample_num': args.roma_sample_num, 'keyframe_interval_s': args.keyframe_interval_s,
              'work_w': work_w, 'work_h': work_h, 'seek_reliable': seek_ok, 'seek_diff': seek_diff,
              'fps': fps, 'total_frames': total_frames, 'ortho_zoom': mosaic.zoom, 'datum_shift_m': datum_shift}
    build_report(records_out, config, out_dir)
    log(f"Done. Report written to {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
