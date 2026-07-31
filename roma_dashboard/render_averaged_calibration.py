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
  4. Save the result directly into this video's OWN row in
     shared/holy_csv.csv (see
     roma_csv_rows.save_calibration_result) -- there is no separate results
     file any more; the video list and its calibration result live in one
     row, one file.
  5. Render the video with that single constant correction via
     render_core.render_video() -- the real production GeoJSON overlay.

Usage (--name is the `stem` column in holy_csv.csv, e.g.
"DJI_20260602155646_0001" -- NOT the video filename; that column does
not include the file extension or, in some rows, the trailing "_V" the
actual .MP4/.SRT filenames have):
  python render_averaged_calibration.py --name DJI_20260602155646_0001
  python render_averaged_calibration.py --name <stem> --exclude roll,east,north \\
      --n-keyframes 13 --tie-points 2000 --sane-angle-deg 20 --sane-pos-m 100
"""

import argparse
import shutil
import statistics
import sys
import threading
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


def find_row(vid_id):
    """vid_id is the only column guaranteed unique per row -- `stem` is NOT
    unique, several older bare-filename videos like "DJI_0002" appear at
    multiple vid_ids from different flights/folders, so matching by stem
    would silently pick whichever one happens to come first."""
    rows = csv_rows.load_rows()
    for i, r in enumerate(rows):
        if r['SrNo'] == vid_id:
            return i, r
    raise SystemExit(f"vid_id {vid_id!r} not found in {csv_rows.CSV_PATH}")


def output_stem_for(row):
    """"vid_id"_"start_twn"_"end_twn"_"start_chg"_"end_chg"_"spur_line"
    (vid_id zero-padded 3 digits, chainage in railway notation e.g.
    "1449+400"), e.g. "001_Kharagpur_Dankuni_1449+400_1451+700_Main_Line"
    -- omits any part that's blank in the CSV, collapsing to just the
    vid_id (or the video's own stem if vid_id is also blank) rather than an
    empty/all-underscore name."""
    parts = []
    vid_id = (row.get('SrNo') or '').strip()
    if vid_id:
        try:
            parts.append(f"{int(vid_id):03d}")
        except ValueError:
            parts.append(vid_id)

    start_twn, end_twn = (row.get('start_twn') or '').strip(), (row.get('end_twn') or '').strip()
    if start_twn and end_twn:
        parts.append(f"{start_twn}_{end_twn}")

    start_raw, end_raw = row.get('start_chg'), row.get('end_chg')
    if start_raw and end_raw:
        try:
            parts.append(f"{rc.format_chainage(float(start_raw))}_{rc.format_chainage(float(end_raw))}")
        except ValueError:
            pass

    spur_line = (row.get('spur_line') or '').strip()
    if spur_line:
        parts.append(spur_line)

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


def save_result_row(vid_id, correction, active_labels, meta):
    """Writes this video's RoMa calibration result directly into its OWN row
    (matched by vid_id, the only column guaranteed unique per row -- `stem`
    is NOT unique, several older bare-filename videos like "DJI_0002" appear
    at multiple vid_ids from different flights/folders) in
    shared/holy_csv.csv (see
    roma_csv_rows.save_calibration_result) -- always with
    calibrated="calibrated". This row is only ever written here, in one
    shot, after calibrate_video() has already fully returned (success OR the
    no-sane-keyframes all-zero fallback), so there is no partial/in-progress
    state to represent; "row exists and calibrated" is equivalent by
    construction to "this video has been through calibrate_video() at least
    once". No separate results file exists any more -- there is one CSV,
    and this writes straight into it (read-modify-write of the WHOLE file,
    but only this one row's columns actually change -- see
    roma_csv_rows._set_columns_for_vid_id)."""
    csv_rows.save_calibration_result(vid_id, correction, active_labels, meta)


def load_results():
    """{SrNo (vid_id) -> row dict} for every row currently in
    shared/holy_csv.csv -- same rows load_rows() returns,
    keyed by vid_id (the only column guaranteed unique per row; NOT Name/
    stem, which several rows share -- see save_result_row). Kept as a
    separate entry point so existing callers (e.g. batch_roma_calibration.py,
    which re-reads this once per batch to pick up calibration-only
    pre-runs) don't need to change."""
    return {r['SrNo']: r for r in csv_rows.load_rows() if r.get('SrNo')}


def row_calibrated(vid_id, results=None):
    """True if the row matching `vid_id` has calibrated="calibrated" in
    shared/holy_csv.csv. Pass `results` (load_results()'s
    return) to check many vid_ids without re-reading the file each time."""
    if results is None:
        results = load_results()
    r = results.get(vid_id)
    return bool(r) and csv_rows.row_calibrated(r)


def _run_and_gate(video_path, srt_path, row_idx, n_keyframes, tie_points, active,
                   sane_angle_deg, sane_pos_m, log, start_frame=cal.START_FRAME):
    """Runs cal.run_calibration() once at the given start_frame, then splits
    its keyframes into (ok, sane) via the same gate calibrate_video() has
    always used. Returns (ok, sane) -- pulled out of calibrate_video() so it
    can be called a second time with a shifted start_frame if the first
    attempt's `sane` list comes back empty (see calibrate_video)."""
    state = {'status': 'idle', 'total_keyframes': 0, 'current': 0, 'keyframes': [], 'error': None}
    state_lock = threading.Lock()
    stop_event = threading.Event()
    cal.run_calibration(video_path, srt_path, row_idx, n_keyframes, tie_points,
                        state, state_lock, stop_event, log, start_frame=start_frame)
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
    return state, ok, sane


def calibrate_video(video_path, srt_path, row_idx, n_keyframes, tie_points,
                     exclude_str, sane_angle_deg, sane_pos_m, log):
    """The reusable core: calibrate one video, gate, median-aggregate. Used by
    both this script's CLI and batch_roma_calibration.py. Returns
    (correction_dict, active_labels, meta_dict). Raises ValueError if every
    correction parameter was excluded, or RuntimeError if calibration itself
    couldn't complete (bad video/SRT, etc) -- caller decides whether that
    should abort a whole batch. Does NOT raise when every keyframe fails the
    sanity gate: that case returns an all-zero correction (meta['n_sane']
    will be 0) so the video still renders, just without a RoMa pose fix.

    If the FIRST attempt's keyframes (evenly spaced from cal.START_FRAME)
    come back with zero sane keyframes, this retries ONCE with the same
    n_keyframes/spacing but shifted by half a keyframe-interval (see
    cal.shifted_start_frame) -- a different set of frame positions than the
    first attempt, in case the originals happened to land on a stretch with
    bad reference imagery (e.g. a seam between two differently-dated
    satellite tiles) or otherwise unmatchable ground. Only retried once --
    if the shifted attempt ALSO comes back with zero sane keyframes, falls
    back to the all-zero correction as before, now reporting whichever
    attempt (first or retry) had more solved-OK keyframes."""
    excluded = parse_exclude(exclude_str)
    active = [k for k in CORRECTION_LABELS if k not in excluded]
    if not active:
        raise ValueError("all 6 parameters excluded -- nothing to calibrate")

    log(f"Active params: {active}  |  Excluded (forced to 0, not gated): {sorted(excluded) or 'none'}")
    log(f"{n_keyframes} keyframes (from frame {cal.START_FRAME} to end), "
        f"{tie_points} tie-points/keyframe")

    state, ok, sane = _run_and_gate(video_path, srt_path, row_idx, n_keyframes, tie_points, active,
                                     sane_angle_deg, sane_pos_m, log)

    if not sane:
        total_frames = state.get('total_frames')
        if total_frames:
            retry_start = cal.shifted_start_frame(total_frames, n_keyframes)
            log(f"\n  No sane keyframes at the original keyframe positions -- retrying ONCE with "
                f"keyframes shifted to start at frame {retry_start} (half a keyframe-interval later), "
                f"in case the originals landed on unmatchable ground (e.g. a satellite-tile seam).")
            retry_state, retry_ok, retry_sane = _run_and_gate(
                video_path, srt_path, row_idx, n_keyframes, tie_points, active,
                sane_angle_deg, sane_pos_m, log, start_frame=retry_start)
            if retry_sane:
                log("  Retry succeeded -- using the shifted attempt's keyframes.")
                state, ok, sane = retry_state, retry_ok, retry_sane
            else:
                log("  Retry also found no sane keyframes -- falling back to all-zero correction.")
                if len(retry_ok) > len(ok):
                    ok = retry_ok  # report whichever attempt solved more keyframes OK

    if not sane:
        # No keyframe survived gating in either attempt -- rather than abort
        # the video entirely, fall back to a zero (no-calibration)
        # correction so it still renders, just without a RoMa-derived pose
        # fix. n_sane=0 in the saved CSV row is the permanent record that
        # this happened. Still log every OK keyframe's actual (rejected)
        # values here -- terminal-only, not saved anywhere -- so it's
        # visible WHY/how badly they missed the gate instead of them just
        # vanishing silently.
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
                         help='the `vid_id` column value in holy_csv.csv '
                              '(e.g. 42) -- NOT the stem/video filename, since stem is not '
                              'guaranteed unique across rows')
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

    save_result_row(row['SrNo'], correction, active, meta)
    log(f"Saved result to {csv_rows.CSV_PATH}")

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
    csv_rows.mark_rendered(row['SrNo'])
    log("Done.")


if __name__ == "__main__":
    main()
