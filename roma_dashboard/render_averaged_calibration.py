"""
General, reusable CLI pipeline consolidating everything built this session:
  1. RoMa-calibrate a video from the CSV (roma_dashboard/calibration.py's
     engine -- keyframes distributed from frame 500 to the end, top-K tie-
     points by certainty, full 6-DOF solved per keyframe for robust RANSAC
     inlier detection).
  2. Any subset of the 6 correction parameters can be excluded entirely via
     --exclude -- excluded params are forced to 0 in the result AND skipped
     by the sanity gate (an extreme value in an excluded param shouldn't
     disqualify an otherwise-good keyframe for the params you ARE using).
  3. Aggregate the gated keyframes' included parameters by MEDIAN (robust to
     the outlier/mirror-flip keyframes seen throughout this project) into one
     constant correction for the whole video.
  4. Save the result to roma_dashboard/roma_calibration_results_test.csv
     (same file/schema the dashboard's Save button writes).
  5. Render the video with that single constant correction via
     render_core.render_video() -- the real production GeoJSON overlay.

Usage (--name is the `stem` column in final_list_2000km_with_chainage.csv,
e.g. "DJI_20260602155646_0001" -- NOT the video filename; that column does
not include the file extension or, in some rows, the trailing "_V" the
actual .MP4/.SRT filenames have):
  python render_averaged_calibration.py --name DJI_20260602155646_0001
  python render_averaged_calibration.py --name <stem> --exclude roll,east,north \\
      --n-keyframes 13 --tie-points 2000 --sane-angle-deg 20 --sane-pos-m 100
"""

import argparse
import csv
import shutil
import statistics
import sys
import threading
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).parent          # roma_dashboard/
PROJECT_ROOT = BASE_DIR.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "shared"))

import calibration as cal  # noqa: E402
import roma_csv_rows as csv_rows  # noqa: E402
import render_core as rc  # noqa: E402

CORRECTION_LABELS = ('dyaw', 'dpitch', 'droll', 'de', 'dn', 'du')
ANGLE_LABELS = ('dyaw', 'dpitch', 'droll')
POS_LABELS = ('de', 'dn', 'du')
LABEL_ALIASES = {'yaw': 'dyaw', 'pitch': 'dpitch', 'roll': 'droll',
                 'east': 'de', 'north': 'dn', 'up': 'du'}

RESULTS_CSV = BASE_DIR / "roma_calibration_results_test.csv"
RESULTS_FIELDS = ["Name", "timestamp", *CORRECTION_LABELS, "params_active",
                  "n_keyframes", "tie_points", "sane_angle_deg", "sane_pos_m", "n_ok", "n_sane",
                  "calibrated"]


def find_row(name):
    rows = csv_rows.load_rows()
    for i, r in enumerate(rows):
        if r['Name'] == name:
            return i, r
    raise SystemExit(f"{name!r} not found in {csv_rows.CSV_PATH}")


def output_stem_for(row):
    """"Sr-No"_"start_twn"_"end_twn"_"start_chg"_"end_chg" (Sr-No zero-padded
    3 digits, chainage in railway notation e.g. "1449+400"), e.g.
    "001_Kharagpur_Dankuni_1449+400_1451+700" -- omits town/chainage parts
    that are blank in the CSV, collapsing to just the Sr-No (or the video's
    own stem if Sr-No is also blank) rather than an empty/all-underscore
    name."""
    parts = []
    sr_no = (row.get('SrNo') or '').strip()
    if sr_no:
        try:
            parts.append(f"{int(sr_no):03d}")
        except ValueError:
            parts.append(sr_no)

    start_twn, end_twn = (row.get('start_twn') or '').strip(), (row.get('end_twn') or '').strip()
    if start_twn and end_twn:
        parts.append(f"{start_twn}_{end_twn}")

    start_raw, end_raw = row.get('start_chg'), row.get('end_chg')
    if start_raw and end_raw:
        try:
            parts.append(f"{rc.format_chainage(float(start_raw))}_{rc.format_chainage(float(end_raw))}")
        except ValueError:
            pass

    return "_".join(parts) if parts else Path(row['Name']).stem


def parse_exclude(exclude_str):
    out = set()
    for tok in (exclude_str or '').split(','):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok in LABEL_ALIASES:
            out.add(LABEL_ALIASES[tok])
        elif tok in CORRECTION_LABELS:
            out.add(tok)
        else:
            raise SystemExit(f"unknown parameter to exclude: {tok!r} "
                              f"(use yaw/pitch/roll/east/north/up)")
    return out


def save_result_row(name, correction, active_labels, meta):
    """Writes/replaces this video's row in roma_calibration_results_test.csv,
    always with calibrated="calibrated" -- this row is only ever written
    here, in one shot, after calibrate_video() has already fully returned
    (success OR the no-sane-keyframes all-zero fallback), so there is no
    partial/in-progress state to represent; "row exists" and "calibrated
    column says calibrated" are equivalent by construction. The explicit
    column exists so callers (row_calibrated) don't need to special-case
    reading the CSV to infer this."""
    rows = []
    if RESULTS_CSV.exists():
        with open(RESULTS_CSV, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
    rows = [r for r in rows if r.get('Name') != name]  # replace any prior entry for this video
    row = {"Name": name, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "params_active": ",".join(active_labels), "calibrated": "calibrated", **meta}
    for k in CORRECTION_LABELS:
        row[k] = correction[k]
    rows.append(row)
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_FIELDS)
        w.writeheader()
        w.writerows(rows)


def load_results():
    """{Name -> result row dict}, or {} if roma_calibration_results_test.csv
    doesn't exist yet."""
    if not RESULTS_CSV.exists():
        return {}
    with open(RESULTS_CSV, encoding='utf-8-sig', newline='') as f:
        return {r['Name']: r for r in csv.DictReader(f) if r.get('Name')}


def row_calibrated(name, results=None):
    """True if `name` has a calibrated="calibrated" row in
    roma_calibration_results_test.csv. Pass `results` (load_results()'s return)
    to check many names without re-reading the file each time."""
    if results is None:
        results = load_results()
    r = results.get(name)
    return bool(r) and (r.get('calibrated') or '').strip().lower() == 'calibrated'


def calibrate_video(video_path, srt_path, row_idx, n_keyframes, tie_points,
                     exclude_str, sane_angle_deg, sane_pos_m, log):
    """The reusable core: calibrate one video, gate, median-aggregate. Used by
    both this script's CLI and batch_roma_calibration.py. Returns
    (correction_dict, active_labels, meta_dict). Raises ValueError if every
    correction parameter was excluded, or RuntimeError if calibration itself
    couldn't complete (bad video/SRT, etc) -- caller decides whether that
    should abort a whole batch. Does NOT raise when every keyframe fails the
    sanity gate: that case returns an all-zero correction (meta['n_sane']
    will be 0) so the video still renders, just without a RoMa pose fix."""
    excluded = parse_exclude(exclude_str)
    active = [k for k in CORRECTION_LABELS if k not in excluded]
    if not active:
        raise ValueError("all 6 parameters excluded -- nothing to calibrate")

    log(f"Active params: {active}  |  Excluded (forced to 0, not gated): {sorted(excluded) or 'none'}")
    log(f"{n_keyframes} keyframes (from frame {cal.START_FRAME} to end), "
        f"{tie_points} tie-points/keyframe")

    state = {'status': 'idle', 'total_keyframes': 0, 'current': 0, 'keyframes': [], 'error': None}
    state_lock = threading.Lock()
    stop_event = threading.Event()
    cal.run_calibration(video_path, srt_path, row_idx, n_keyframes, tie_points,
                        state, state_lock, stop_event, log)
    if state['status'] != 'done':
        raise RuntimeError(f"calibration did not complete: {state.get('error')}")

    # Per-keyframe debug images (real/synth/matches.jpg) have already served
    # their purpose -- everything useful from them is logged above/below.
    # They're only needed live for server.py's manual per-row dashboard,
    # which this automated CLI/batch pipeline doesn't touch, so clean up
    # immediately rather than letting runs/<row_idx>/ accumulate across
    # every video ever calibrated (910MB+ from just the videos in this
    # project so far).
    run_dir = cal.RUNS_DIR / str(row_idx)
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)

    ok = [r for r in state['keyframes'] if r.get('status') == 'ok']

    def is_sane(rec):
        for k in ANGLE_LABELS:
            if k in active and abs(rec[k]) >= sane_angle_deg:
                return False
        for k in POS_LABELS:
            if k in active and abs(rec[k]) >= sane_pos_m:
                return False
        return True

    sane = [r for r in ok if is_sane(r)]
    log(f"\n{len(ok)}/{len(state['keyframes'])} keyframes solved OK; {len(sane)}/{len(ok)} passed "
        f"the sanity gate (checked only: {active}).")

    if not sane:
        # No keyframe survived gating -- rather than abort the video
        # entirely, fall back to a zero (no-calibration) correction so it
        # still renders, just without a RoMa-derived pose fix. n_sane=0 in
        # the saved CSV row is the permanent record that this happened.
        # Still log every OK keyframe's actual (rejected) values here --
        # terminal-only, not saved anywhere -- so it's visible WHY/how badly
        # they missed the gate instead of them just vanishing silently.
        log("  No sane keyframes -- rendering WITHOUT RoMa calibration (all-zero correction).")
        if ok:
            log(f"  ({len(ok)} keyframe(s) solved OK but failed the sanity gate "
                f"[angle>={sane_angle_deg} or pos>={sane_pos_m}] -- raw values below:")
            for r in sorted(ok, key=lambda r: r['frame']):
                vals = " ".join(f"{k}={r[k]:+.3f}" for k in active)
                log(f"    frame {r['frame']:6d} (t={r['t_s']:6.1f}s): {vals}  "
                    f"(inliers={r['n_inliers']}, rms={r['rms_px']:.2f})")
        correction = {k: 0.0 for k in CORRECTION_LABELS}
        meta = {"n_keyframes": n_keyframes, "tie_points": tie_points,
                "sane_angle_deg": sane_angle_deg, "sane_pos_m": sane_pos_m,
                "n_ok": len(ok), "n_sane": 0}
        return correction, active, meta

    for r in sorted(sane, key=lambda r: r['frame']):
        vals = " ".join(f"{k}={r[k]:+.3f}" for k in active)
        log(f"  frame {r['frame']:6d} (t={r['t_s']:6.1f}s): {vals}  "
            f"(inliers={r['n_inliers']}, rms={r['rms_px']:.2f})")

    correction = {k: (statistics.median([r[k] for r in sane]) if k in active else 0.0)
                  for k in CORRECTION_LABELS}
    log("\nMedian correction across sane keyframes: " +
        " ".join(f"{k}={correction[k]:+.3f}" for k in CORRECTION_LABELS))

    meta = {"n_keyframes": n_keyframes, "tie_points": tie_points,
            "sane_angle_deg": sane_angle_deg, "sane_pos_m": sane_pos_m,
            "n_ok": len(ok), "n_sane": len(sane)}
    return correction, active, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True,
                         help='the `stem` column value in final_list_2000km_with_chainage.csv, '
                              'not the video filename')
    parser.add_argument('--n-keyframes', type=int, default=15)
    parser.add_argument('--tie-points', type=int, default=2000)
    parser.add_argument('--exclude', default='',
                         help='comma-separated params to exclude entirely, e.g. "roll,east,north"')
    parser.add_argument('--sane-angle-deg', type=float, default=10.0)
    parser.add_argument('--sane-pos-m', type=float, default=20.0)
    parser.add_argument('--skip-render', action='store_true', help='calibrate + save only, no final render')
    args = parser.parse_args()

    row_idx, row = find_row(args.name)
    video_path = Path(row['FullName'])
    srt_path = csv_rows.resolve_srt(row)
    if not video_path.exists() or srt_path is None:
        raise SystemExit(f"video/SRT not reachable for {args.name!r}")

    def log(msg):
        print(msg, flush=True)

    log(f"Video: {video_path}\nSRT: {srt_path}")

    try:
        correction, active, meta = calibrate_video(
            video_path, srt_path, row_idx, args.n_keyframes, args.tie_points,
            args.exclude, args.sane_angle_deg, args.sane_pos_m, log)
    except (RuntimeError, ValueError) as e:
        raise SystemExit(str(e))

    save_result_row(args.name, correction, active, meta)
    log(f"Saved result to {RESULTS_CSV}")

    if args.skip_render:
        log("Skipping render (--skip-render).")
        return

    correction_tuple = tuple(correction[k] for k in CORRECTION_LABELS)
    chainage_text = rc.chainage_text_from(row.get('start_chg'), row.get('end_chg'))
    title_lines = rc.title_lines_for(row.get('start_twn'), row.get('end_twn'))
    output_path = BASE_DIR / "rendered" / f"{output_stem_for(row)}.mp4"
    log(f"\nRendering with constant (median) correction -> {output_path}")
    rc.render_video(str(video_path), str(srt_path), str(output_path), correction=correction_tuple,
                    chainage_text=chainage_text, title_lines=title_lines, log=log)
    csv_rows.mark_rendered(row['Name'])
    log("Done.")


if __name__ == "__main__":
    main()
