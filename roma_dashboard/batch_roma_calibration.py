"""
Batch RoMa calibration + render across every loadable video in
Dankuni_Andal_video_filelist.csv (the only source of videos this reads from
-- via shared/csv_rows.py, same file the manual dashboard uses).

Pipelined, not "calibrate everything then render everything": each video is
calibrated, then its render is kicked off as a background subprocess, and the
script immediately moves on to calibrating the NEXT video while that render
is still running. Only one render runs at a time (the loop waits for the
previous one right before starting the next), but from the second video
onward, calibration and rendering are always overlapping:

    video 1: calibrate ---------------------------
    video 2:                calibrate ------------          render(1) ------
    video 3:                             calibrate ------    render(2) ------
    ...

Calibration (RoMa matching + tie-point selection + PnP) auto-uses CUDA if
available, else CPU (see calibration.DEVICE). Rendering (render_core.render_video,
plain OpenCV) is always CPU and always runs in its own subprocess (render_one.py)
-- the two genuinely run in parallel OS processes, not just threads, so there's
no GIL contention between them.

Resumable: skips any video that already has BOTH a saved result row (in
roma_calibration_results.csv) and a rendered output file, unless --force.

Usage:
  python batch_roma_calibration.py
  python batch_roma_calibration.py --exclude roll,east,north --n-keyframes 13 --tie-points 2000
  python batch_roma_calibration.py --max-duration-s 20 --n-keyframes 3 --tie-points 50  # quick smoke test
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import torch

APP_DIR = Path(__file__).parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(APP_DIR.parent / "shared"))

import calibration as cal  # noqa: E402
import csv_rows  # noqa: E402
import render_averaged_calibration as rac  # noqa: E402

RENDERED_DIR = APP_DIR / "rendered"


def already_done(name):
    out_path = RENDERED_DIR / f"{Path(name).stem}_roma_averaged.mp4"
    if not out_path.exists():
        return False
    if not rac.RESULTS_CSV.exists():
        return False
    with open(rac.RESULTS_CSV, encoding='utf-8-sig', newline='') as f:
        return any(r.get('Name') == name for r in csv.DictReader(f))


def start_render(video_path, srt_path, output_path, correction_tuple, use_dem, max_duration_s, log_path):
    cmd = [sys.executable, str(APP_DIR / "render_one.py"),
           "--video", str(video_path), "--srt", str(srt_path), "--output", str(output_path),
           "--correction", *[str(c) for c in correction_tuple]]
    if use_dem:
        cmd.append("--use-dem")
    if max_duration_s:
        cmd += ["--max-duration-s", str(max_duration_s)]
    log_file = open(log_path, 'w', encoding='utf-8')
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    return proc, log_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-keyframes', type=int, default=13)
    parser.add_argument('--tie-points', type=int, default=2000)
    parser.add_argument('--exclude', default='',
                         help='comma-separated params to exclude entirely, e.g. "roll,east,north"')
    parser.add_argument('--sane-angle-deg', type=float, default=20.0)
    parser.add_argument('--sane-pos-m', type=float, default=100.0)
    parser.add_argument('--use-dem', action='store_true')
    parser.add_argument('--max-duration-s', type=float, default=None, help='cap render length (test mode)')
    parser.add_argument('--force', action='store_true', help='recalibrate/re-render even if already done')
    parser.add_argument('--limit', type=int, default=None, help='cap how many videos to process (test mode)')
    args = parser.parse_args()

    def log(msg):
        print(msg, flush=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    log(f"RoMa calibration device: {device}" + ("  (no GPU detected, using CPU)" if device == 'cpu' else ""))
    log("Rendering always runs on CPU, in its own subprocess, one at a time.")
    assert cal.DEVICE == device  # calibration.py auto-detects the same way; sanity-check they agree

    rows = csv_rows.load_rows()
    todo = [(i, r) for i, r in enumerate(rows) if csv_rows.row_loadable(r)]
    log(f"{len(todo)}/{len(rows)} rows in {csv_rows.CSV_PATH.name} have both a video and a resolvable SRT.")
    if args.limit:
        todo = todo[:args.limit]

    RENDERED_DIR.mkdir(parents=True, exist_ok=True)
    pending = None  # (proc, log_file, name, output_path)
    n_calibrated = n_skipped = n_failed = 0

    for i, row in todo:
        name = row['Name']
        if not args.force and already_done(name):
            log(f"\n[{name}] already calibrated + rendered -- skipping (--force to redo)")
            n_skipped += 1
            continue

        video_path = Path(row['FullName'])
        srt_path = csv_rows.resolve_srt(row)

        log(f"\n=== [{i}] Calibrating {name} (device={device}) ===")
        try:
            correction, active, meta = rac.calibrate_video(
                video_path, srt_path, i, args.n_keyframes, args.tie_points,
                args.exclude, args.sane_angle_deg, args.sane_pos_m, log)
        except (RuntimeError, ValueError) as e:
            log(f"[{name}] calibration FAILED: {e} -- skipping this video entirely")
            n_failed += 1
            continue

        rac.save_result_row(name, correction, active, meta)
        log(f"[{name}] saved result to {rac.RESULTS_CSV}")
        n_calibrated += 1

        # Only one render subprocess runs at a time -- wait for whichever
        # video's render is still in flight before starting the next one.
        # This is the only synchronization point; calibration for `name` just
        # ran fully concurrently with the PREVIOUS video's render above.
        if pending is not None:
            proc, log_file, prev_name, prev_out = pending
            log(f"Waiting for {prev_name}'s render to finish before starting {name}'s render...")
            ret = proc.wait()
            log_file.close()
            log(f"[{prev_name}] render finished (exit {ret}) -> {prev_out}")

        correction_tuple = tuple(correction[k] for k in rac.CORRECTION_LABELS)
        out_path = RENDERED_DIR / f"{Path(name).stem}_roma_averaged.mp4"
        log_path = RENDERED_DIR / f"{Path(name).stem}_render_log.txt"
        log(f"[{name}] starting render in background (CPU) -- moving on to calibrate the next video now")
        proc, log_file = start_render(video_path, srt_path, out_path, correction_tuple,
                                       args.use_dem, args.max_duration_s, log_path)
        pending = (proc, log_file, name, out_path)

    if pending is not None:
        proc, log_file, prev_name, prev_out = pending
        log(f"\nWaiting for final render ({prev_name})...")
        ret = proc.wait()
        log_file.close()
        log(f"[{prev_name}] render finished (exit {ret}) -> {prev_out}")

    log(f"\nBatch complete. calibrated={n_calibrated} skipped={n_skipped} failed={n_failed} "
        f"(of {len(todo)} candidates).")


if __name__ == "__main__":
    main()
