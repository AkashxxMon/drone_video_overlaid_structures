"""
End-to-end pipeline for ONE real corridor video from Dankuni_Andal_video_filelist.csv:

  1. Derive a RoMa-based pose correction by comparing the real footage against
     a Google-tile ortho render of its SRT-claimed pose (auto_calibrate_test.py's
     synth_render + RoMa + pose_solve machinery, unmodified).
  2. Apply that correction to render_core.render_video() -- the actual
     production pipeline -- so the real chainage/RoW/structure GeoJSON layers
     get draped onto the real video using the corrected pose. Google Earth
     imagery is never modified; only the drone's assumed pose is corrected,
     exactly like the dashboard's manual-slider workflow, just automated.

This does NOT touch the CSV (no write-back of the derived correction) --
purely produces a side-by-side-comparable deliverable video for review
against this row's existing MANUAL correction, which stays untouched.

Usage:
  python run_roma_calibration_pipeline.py --name DJI_20260618131611_0001_V.MP4
  python run_roma_calibration_pipeline.py --name DJI_20260618131611_0001_V.MP4 --max-keyframes 5  # quick smoke test
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import csv_rows
import render_core as rc

BASE_DIR = Path(__file__).parent
CORRECTION_LABELS = ('dyaw', 'dpitch', 'droll', 'de', 'dn', 'du')


def find_row(name):
    rows = csv_rows.load_rows()
    for r in rows:
        if r['Name'] == name:
            return r
    raise SystemExit(f"{name!r} not found in {csv_rows.CSV_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True, help='Name column value from Dankuni_Andal_video_filelist.csv')
    parser.add_argument('--keyframe-interval-s', type=float, default=5.0,
                         help='seconds between keyframes RoMa is run on')
    parser.add_argument('--roma-sample-num', type=int, default=2000,
                         help='number of tie-points RoMa samples (certainty-weighted) per keyframe')
    parser.add_argument('--solve-params', choices=['all6', 'orientation'], default='all6',
                         help='all6: full dyaw/dpitch/droll/de/dn/du. orientation: dyaw/dpitch/droll only '
                              '(de/dn/du forced to 0) -- for drones whose position is already trusted (e.g. RTK)')
    parser.add_argument('--sane-angle-deg', type=float, default=20.0,
                         help='sanity-gate threshold on |dyaw|/|dpitch|/|droll| (deg) -- rejects degenerate/'
                              'mirror-flip keyframe solves before aggregating')
    parser.add_argument('--sane-pos-m', type=float, default=100.0,
                         help='sanity-gate threshold on |de|/|dn|/|du| (m)')
    parser.add_argument('--max-keyframes', type=int, default=None, help='cap for a quick smoke test')
    parser.add_argument('--use-dem', action='store_true', help='enable DEM draping in the final render (off by default, matching production)')
    parser.add_argument('--max-duration-s', type=float, default=None, help='cap the final rendered video length (test-clip mode)')
    parser.add_argument('--skip-calibration', action='store_true',
                         help='reuse an existing report.json instead of re-running RoMa (for iterating on the render step)')
    args = parser.parse_args()

    row = find_row(args.name)
    video_path = row['FullName']
    srt_path = csv_rows.resolve_srt(row)
    if not Path(video_path).exists():
        raise SystemExit(f"video not reachable: {video_path}")
    if srt_path is None or not srt_path.exists():
        raise SystemExit(f"SRT not resolvable/reachable for row {args.name!r}")

    existing_manual = dict(zip(rc.CORRECTION_KEYS, csv_rows.row_correction(row)))
    print(f"Video: {video_path}")
    print(f"SRT:   {srt_path}")
    print(f"Existing MANUAL correction in CSV (for comparison only, untouched): {existing_manual}")
    print(f"Chainage range: {row.get('starting_chainage')} - {row.get('ending_chainage')}")

    stem = Path(args.name).stem
    corridor_dir = BASE_DIR / "testing" / "corridor" / stem
    report_dir = corridor_dir / "report_roma"
    report_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_calibration:
        cmd = [sys.executable, str(BASE_DIR / "auto_calibrate_test.py"),
               "--video", video_path, "--srt", str(srt_path),
               "--out-dir", str(report_dir), "--keyframe-interval-s", str(args.keyframe_interval_s),
               "--roma-sample-num", str(args.roma_sample_num), "--solve-params", args.solve_params,
               "--resume"]
        if args.max_keyframes:
            cmd += ["--max-keyframes", str(args.max_keyframes)]
        print("\n=== Stage 1: RoMa calibration ===")
        print(" ".join(f'"{c}"' if " " in c else c for c in cmd))
        subprocess.run(cmd, check=True)
    else:
        print("\n=== Stage 1: skipped (--skip-calibration), reusing existing report.json ===")

    report_path = report_dir / "report.json"
    if not report_path.exists():
        raise SystemExit(f"no report.json at {report_path} -- calibration did not complete")
    report = json.loads(report_path.read_text())
    ok = [r for r in report['keyframes'] if r.get('status') == 'ok']
    if not ok:
        raise SystemExit("no keyframes solved OK -- cannot derive a correction, inspect report_roma/ for why")

    # Sanity gate: on a real corridor with long straight/symmetric track
    # sections, RoMa+PnP can lock onto a mirror/~180-degree-flip solution that
    # still looks confident (decent inlier count, low RMS) but is nonsense --
    # seen empirically on DJI_20260618131611_0001_V (49/101 keyframes were
    # off by 100+ degrees / hundreds of meters, concentrated in one contiguous
    # flight segment, not randomly scattered). A plain median is not reliably
    # robust once contamination approaches ~50%, so reject implausible
    # per-flight-bias values before aggregating rather than trusting the
    # median to paper over them.
    SANE_ANGLE_DEG = args.sane_angle_deg
    SANE_POS_M = args.sane_pos_m

    def is_sane(r):
        return (abs(r['dyaw']) < SANE_ANGLE_DEG and abs(r['dpitch']) < SANE_ANGLE_DEG and
                abs(r['droll']) < SANE_ANGLE_DEG and abs(r['de']) < SANE_POS_M and
                abs(r['dn']) < SANE_POS_M and abs(r['du']) < SANE_POS_M)

    sane = [r for r in ok if is_sane(r)]
    rejected = len(ok) - len(sane)
    naive_median = {k: statistics.median(r[k] for r in ok) for k in CORRECTION_LABELS}
    print(f"\n{len(ok)}/{len(report['keyframes'])} keyframes solved OK; "
          f"{rejected}/{len(ok)} rejected by the sanity gate (|angle|>{SANE_ANGLE_DEG}deg or |pos|>{SANE_POS_M}m).")
    if rejected:
        print(f"  NAIVE median (contaminated by rejected keyframes, NOT used): "
              f"dyaw={naive_median['dyaw']:+.3f} dpitch={naive_median['dpitch']:+.3f} "
              f"droll={naive_median['droll']:+.3f} de={naive_median['de']:+.2f} "
              f"dn={naive_median['dn']:+.2f} du={naive_median['du']:+.2f}")
    if rejected / len(ok) > 0.3:
        print(f"  WARNING: {rejected}/{len(ok)} keyframes rejected (>30%) -- inspect report_roma/report.md's "
              f"per-keyframe table for how these cluster in time before trusting the result below.")
    if len(sane) < 10:
        print(f"  WARNING: only {len(sane)} sane keyframes remain -- falling back to the naive median, "
              f"but treat this correction as low-confidence.")
        median = naive_median
    else:
        median = {k: statistics.median(r[k] for r in sane) for k in CORRECTION_LABELS}

    print(f"Derived RoMa median correction (gated, n={len(sane)}): "
          f"dyaw={median['dyaw']:+.3f} dpitch={median['dpitch']:+.3f} droll={median['droll']:+.3f} "
          f"de={median['de']:+.2f} dn={median['dn']:+.2f} du={median['du']:+.2f}")
    print(f"Existing manual (for comparison): "
          f"yaw={existing_manual['yaw_offset_deg']:+.3f} pitch={existing_manual['pitch_offset_deg']:+.3f} "
          f"roll={existing_manual['roll_offset_deg']:+.3f} east={existing_manual['pos_offset_east_m']:+.2f} "
          f"north={existing_manual['pos_offset_north_m']:+.2f} up={existing_manual['pos_offset_up_m']:+.2f}")

    correction = (median['dyaw'], median['dpitch'], median['droll'], median['de'], median['dn'], median['du'])
    output_path = corridor_dir / f"{stem}_roma_corrected.mp4"
    print(f"\n=== Stage 2: production render (real GeoJSON draped with the corrected pose) ===")
    print(f"-> {output_path}")
    rc.render_video(video_path, str(srt_path), str(output_path), correction=correction,
                     use_dem=args.use_dem, max_duration_s=args.max_duration_s, log=print)
    print("\nDone.")


if __name__ == "__main__":
    main()
