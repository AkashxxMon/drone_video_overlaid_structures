"""
Batch RoMa calibration + render across every loadable video in
final_list_2000km_with_chainage.csv (the single project-wide video list --
via shared/roma_csv_rows.py).

BATCH pipeline, GPU and CPU on genuinely separate threads so GPU calibration
NEVER waits on CPU rendering -- only the reverse (a new render batch waits
for its OWN calibration batch to finish; it does NOT wait on any other
batch's renders beyond that).

  - A background thread ("calibrator") runs through every batch's worth of
    videos, one at a time, calibrating each on GPU, then pushes the whole
    batch's (row, correction) results onto a queue the instant that batch is
    done -- it never looks at render state at all and moves straight to the
    next batch's first video.
  - The main thread ("renderer") pulls one finished batch off that queue at
    a time. For each batch it pulls: wait for the PREVIOUS render batch to
    finish (a real CPU resource constraint -- only one batch's worth of
    render subprocesses ever runs at once), then launch this batch's
    renders together (up to --batch-size concurrent subprocesses).

    calibrator: batch0(1..N) -> batch1(N+1..2N) -> batch2(2N+1..3N) -> ...   (never blocks on CPU)
    renderer:              render(batch0) ------- render(batch1) ------- render(batch2) ---
                           (waits for batch0's renders    (waits for batch1's renders
                            only if batch1 is ready         only if batch2 is ready
                            before they finish)              before they finish)

In practice the calibrator thread runs far enough ahead that the renderer is
rarely waiting on calibration -- it's almost always waiting (briefly) on the
previous render batch, if anything.

Calibration (RoMa matching + tie-point selection + PnP) auto-uses CUDA if
available, else CPU (see calibration.DEVICE). Rendering is always CPU and
always runs in its own subprocess (render_one.py) -- genuinely parallel OS
processes, not just threads, so there's no GIL contention between them or
each other. Each render subprocess caps its own OpenCV/TBB thread pool (see
render_one.py's --cv-threads) so a batch's concurrent renders don't each try
to claim every core for their (mostly unhelpful, given the per-frame ops
here are lightweight) internal parallelism and thrash each other.

Resumable: skips any video whose `rendered` column in
final_list_2000km_with_chainage.csv already says "rendered" -- set ONLY
after that video's render subprocess exits with code 0 (see _reap_finished),
never from the output .mp4 merely existing (a killed-mid-render process can
leave a truncated-but-existing file behind). So an interrupted batch always
picks back up on exactly the videos that were left unrendered or
half-rendered, overwriting any incomplete leftover file. Pass --force to
redo everything regardless.

Usage:
  python batch_roma_calibration.py --batch-size 16
  python batch_roma_calibration.py --batch-size 24 --exclude roll,east,north --n-keyframes 13
  python batch_roma_calibration.py --batch-size 4 --max-duration-s 20 --n-keyframes 3 --tie-points 50  # smoke test
"""

import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import torch

APP_DIR = Path(__file__).parent
PROJECT_ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "shared"))

import calibration as cal  # noqa: E402
import roma_csv_rows as csv_rows  # noqa: E402
import render_averaged_calibration as rac  # noqa: E402
import render_core as rc  # noqa: E402

# Top-level output folder for this batch pipeline's rendered videos + logs --
# lives at the project root (not inside roma_dashboard/) so it's visible
# alongside the other top-level project folders.
RENDERED_DIR = PROJECT_ROOT / "batch_render"

# DJI_0001 style (no embedded timestamp) → skip RoMa, use zero corrections.
# DJI_20260624160303_0001 style (14-digit timestamp) → full RoMa calibration.
_SHORT_NAME_RE = re.compile(r'^DJI_\d{1,4}$', re.IGNORECASE)


def _is_short_name(name):
    """Returns True for bare sequence-number filenames like DJI_0001 that have
    no embedded timestamp and should bypass RoMa calibration."""
    return bool(_SHORT_NAME_RE.match(Path(name).stem))


def already_done(row):
    """The `rendered` column is the only source of truth (see
    roma_csv_rows.row_rendered's docstring for why) -- not whether the
    output .mp4 happens to exist."""
    return csv_rows.row_rendered(row)


def start_render(video_path, srt_path, output_path, correction_tuple, use_dem, max_duration_s,
                 chainage_text, title_lines, cv_threads, log_path):
    cmd = [sys.executable, str(APP_DIR / "render_one.py"),
           "--video", str(video_path), "--srt", str(srt_path), "--output", str(output_path),
           "--correction", *[str(c) for c in correction_tuple]]
    if use_dem:
        cmd.append("--use-dem")
    if max_duration_s:
        cmd += ["--max-duration-s", str(max_duration_s)]
    if chainage_text:
        cmd += ["--chainage-text", chainage_text]
    if title_lines:
        for line in title_lines:
            cmd += ["--title-line", line]
    if cv_threads:
        cmd += ["--cv-threads", str(cv_threads)]
    log_file = open(log_path, 'w', encoding='utf-8')
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    return proc, log_file


def _reap_finished(pending, log):
    """Polls all pending processes once, removing+logging any that have
    completed. Marks `rendered` in final_list_2000km_with_chainage.csv ONLY
    on exit code 0 -- this is the single point in the whole pipeline where a render's
    actual success/failure becomes known, so it's the only place this
    should be written (never on subprocess launch, never from the output
    file merely existing). Returns how many were reaped this pass."""
    reaped = 0
    for i in range(len(pending) - 1, -1, -1):
        proc, log_file, name, out_path = pending[i]
        ret = proc.poll()
        if ret is not None:
            log_file.close()
            log(f"[{name}] render finished (exit {ret}) -> {out_path}")
            if ret == 0:
                csv_rows.mark_rendered(name)
            else:
                log(f"[{name}] WARNING: render exited non-zero -- NOT marked rendered, "
                    "will retry on next run")
            pending.pop(i)
            reaped += 1
    return reaped


def drain_all(pending, log):
    """Waits for every remaining pending process to finish, in any order."""
    while pending:
        if _reap_finished(pending, log) == 0:
            time.sleep(1.0)


def run_calibration_only(todo, args, device, log):
    """--skip-render path: plain sequential GPU calibration, no batching, no
    render subprocesses, no threading -- there's nothing to render yet (the
    final geojsons aren't ready), so none of the batch/overlap machinery in
    main()'s normal path is relevant here. Every result is saved to
    roma_calibration_results_test.csv (with calibrated="calibrated") as it
    completes; later, once geojsons are ready, a separate batch-render run
    reads those saved corrections back out and renders everything at once."""
    results = rac.load_results()  # {Name -> row}; resume check uses the explicit `calibrated` column
    n_calibrated = n_skipped = n_failed = 0

    for i, row in todo:
        name = row['Name']
        if not args.force and rac.row_calibrated(name, results):
            log(f"\n[{name}] already calibrated -- skipping (--force to redo)")
            n_skipped += 1
            continue

        if _is_short_name(name):
            log(f"\n[{name}] short DJI name (no timestamp) -- skipping RoMa, saving zero correction")
            correction = {k: 0.0 for k in rac.CORRECTION_LABELS}
            active = list(rac.CORRECTION_LABELS)
            meta = {"n_keyframes": 0, "tie_points": 0, "sane_angle_deg": args.sane_angle_deg,
                    "sane_pos_m": args.sane_pos_m, "n_ok": 0, "n_sane": 0}
            rac.save_result_row(name, correction, active, meta)
            n_calibrated += 1
            continue

        log(f"\n=== [{i}] Calibrating {name} (device={device}) ===")
        video_path = Path(row['FullName'])
        srt_path = csv_rows.resolve_srt(row)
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

    log(f"\nCalibration-only run complete. calibrated={n_calibrated} skipped={n_skipped} "
        f"failed={n_failed} (of {len(todo)} candidates). No rendering was performed "
        f"(--skip-render) -- results are in {rac.RESULTS_CSV}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-keyframes', type=int, default=15)
    parser.add_argument('--tie-points', type=int, default=2000)
    parser.add_argument('--exclude', default='',
                         help='comma-separated params to exclude entirely, e.g. "roll,east,north"')
    parser.add_argument('--sane-angle-deg', type=float, default=10.0)
    parser.add_argument('--sane-pos-m', type=float, default=30.0)
    parser.add_argument('--use-dem', action='store_true')
    parser.add_argument('--max-duration-s', type=float, default=None, help='cap render length (test mode)')
    parser.add_argument('--force', action='store_true', help='recalibrate/re-render even if already done')
    parser.add_argument('--limit', type=int, default=None, help='cap how many videos to process (test mode)')
    parser.add_argument('--name', default=None,
                         help='render/calibrate only the single row whose `stem` column matches this '
                              '(e.g. DJI_20260523090620_0001), instead of the whole CSV. Combine with '
                              '--use-saved-calibration-only for a one-video "render from saved RoMa '
                              'result" run. --batch-size still applies but is irrelevant at n=1.')
    parser.add_argument('--batch-size', type=int, default=None,
                         help='videos per batch, e.g. 16/24/32 -- GPU calibrates a whole batch '
                              'sequentially, then that batch renders together on CPU (up to '
                              '--batch-size renders concurrent) while the NEXT batch calibrates. '
                              'Required unless --skip-render (calibration-only runs are not batched '
                              'at all -- there is nothing to render, so nothing to overlap).')
    parser.add_argument('--skip-calibration', action='store_true',
                         help='skip RoMa entirely and render every video with an all-zero correction -- '
                              'for testing the render/concurrency pipeline itself without paying for '
                              'RoMa matching+PnP on every video')
    parser.add_argument('--use-saved-calibration-only', action='store_true',
                         help='skip RoMa entirely (no GPU calibration is run at all, unlike '
                              '--skip-calibration which still renders with a zero correction) -- only '
                              'render videos that already have a saved row in roma_calibration_results_test.csv '
                              '(e.g. produced by a separate calibration run). Any video with no saved '
                              'row is marked render_status=aborted in final_list_2000km_with_chainage.csv '
                              'and skipped (not rendered), then the batch moves on to the next video -- '
                              'it does NOT stop the whole run. Use this when RoMa calibration for this '
                              'batch is being run separately/beforehand.')
    parser.add_argument('--skip-render', action='store_true',
                         help='calibrate every video and save to roma_calibration_results_test.csv only -- '
                              'no rendering at all, no batching/threading, --batch-size ignored. Use '
                              'this now (final geojsons not ready yet); apply the saved corrections '
                              'and batch-render everything later once they are.')
    args = parser.parse_args()
    if not args.skip_render and args.batch_size is None:
        parser.error('--batch-size is required unless --skip-render is set')
    if args.use_saved_calibration_only and args.skip_calibration:
        parser.error('--use-saved-calibration-only and --skip-calibration are mutually exclusive')
    if args.use_saved_calibration_only and args.skip_render:
        parser.error('--use-saved-calibration-only has nothing to do when --skip-render is set '
                      '(there is no rendering to skip calibration for)')

    RENDERED_DIR.mkdir(parents=True, exist_ok=True)
    batch_log_path = RENDERED_DIR / f"batch_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    batch_log_file = open(batch_log_path, 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        print(msg, file=batch_log_file, flush=True)

    log(f"Logging this run to {batch_log_path}")
    try:
        _main(args, log)
    finally:
        batch_log_file.close()


def _main(args, log):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    log(f"RoMa calibration device: {device}" + ("  (no GPU detected, using CPU)" if device == 'cpu' else ""))
    assert cal.DEVICE == device  # calibration.py auto-detects the same way; sanity-check they agree

    rows = csv_rows.load_rows()
    todo = [(i, r) for i, r in enumerate(rows) if csv_rows.row_loadable(r)]
    log(f"{len(todo)}/{len(rows)} rows in {csv_rows.CSV_PATH.name} have both a video and a resolvable SRT.")
    if args.name:
        todo = [(i, r) for i, r in todo if r['Name'] == args.name]
        if not todo:
            raise SystemExit(f"{args.name!r} not found among loadable rows in {csv_rows.CSV_PATH.name}")
    elif args.limit:
        todo = todo[:args.limit]

    if args.skip_render:
        run_calibration_only(todo, args, device, log)
        return

    if args.use_saved_calibration_only:
        # Every video's calibrated/not-calibrated status is already fully
        # known up front (roma_calibration_results_test.csv isn't being
        # written by anything else while this runs) -- so filter down to
        # just the renderable ones BEFORE chunking into batches, instead of
        # discovering the gaps one batch at a time. This is what lets each
        # batch of --batch-size actually contain that many real renders
        # (e.g. 105 renderable videos -> batches of 50/50/5, all cores busy
        # in the first two, instead of naively chunking the original
        # (uncalibrated-inclusive) list into 50/50/50/50 where each chunk
        # might only have 20-30 renderable videos in it and the rest of the
        # batch's cores/slots sit unused).
        results = rac.load_results()
        renderable, aborted = [], []
        for i, row in todo:
            name = row['Name']
            if already_done(row) or rac.row_calibrated(name, results):
                renderable.append((i, row))
            else:
                aborted.append((i, row))
        for i, row in aborted:
            name = row['Name']
            log(f"[{name}] no saved calibration in {rac.RESULTS_CSV.name} -- aborted "
                f"(marked render_status=aborted in {csv_rows.CSV_PATH.name})")
            csv_rows.mark_skipped(name, "aborted")
        log(f"{len(renderable)}/{len(todo)} videos have a saved calibration and will be rendered; "
            f"{len(aborted)} aborted (no saved calibration).")
        todo = renderable

    cpu_count = os.cpu_count() or 1
    cv_threads_per_render = max(1, cpu_count // max(1, args.batch_size))
    log(f"Batch size: {args.batch_size}  |  each render capped at {cv_threads_per_render} "
        f"OpenCV threads (of {cpu_count} cores total).")

    batches = [todo[b:b + args.batch_size] for b in range(0, len(todo), args.batch_size)]
    log(f"{len(todo)} videos in {len(batches)} batch(es) of up to {args.batch_size} "
        f"(last batch may be smaller).")

    counters = {'calibrated': 0, 'skipped': 0, 'failed': 0}
    counters_lock = threading.Lock()
    # Calibrator thread pushes one item per finished batch: a list of
    # (row, correction) for videos to render, possibly empty. A final None
    # sentinel tells the main thread there are no more batches coming.
    batch_queue = queue.Queue()

    def calibrator_thread_fn():
        """Runs entirely independently of render/CPU state -- never checks
        `pending` or waits on anything render-related. Calibrates every
        batch back-to-back as fast as the GPU allows, pushing each batch's
        results the instant that batch's LAST video is calibrated."""
        for batch_num, batch in enumerate(batches):
            log(f"\n########## Batch {batch_num + 1}/{len(batches)} -- calibrating "
                f"{len(batch)} video(s) on {device} ##########")
            results = rac.load_results()  # re-read once per batch; picks up any calibration-only pre-run
            calibrated_this_batch = []
            for i, row in batch:
                name = row['Name']
                if not args.force and already_done(row):
                    log(f"\n[{name}] already rendered -- skipping (--force to redo)")
                    with counters_lock:
                        counters['skipped'] += 1
                    continue

                if not args.force and rac.row_calibrated(name, results):
                    # Calibrated in an earlier --skip-render pass (or a
                    # previous run of this same batch script) -- reuse that
                    # saved correction instead of re-running RoMa for it.
                    log(f"\n[{name}] already calibrated -- reusing saved correction, rendering only")
                    saved = results[name]
                    correction = {k: float(saved[k]) for k in rac.CORRECTION_LABELS}
                    calibrated_this_batch.append((row, correction))
                    continue

                if args.use_saved_calibration_only:
                    # RoMa calibration is being run separately for this
                    # batch -- never call it from here. A video with no
                    # saved row (checked just above) simply has nothing to
                    # render with -- mark it "aborted" in the CSV as a
                    # permanent record and move on to the next video, rather
                    # than stopping the whole batch over one missing entry.
                    log(f"\n[{name}] no saved calibration in {rac.RESULTS_CSV.name} and "
                        f"--use-saved-calibration-only is set -- aborted (marked "
                        f"render_status=aborted in {csv_rows.CSV_PATH.name}), moving to next video")
                    csv_rows.mark_skipped(name, "aborted")
                    with counters_lock:
                        counters['skipped'] += 1
                    continue

                if _is_short_name(name):
                    log(f"\n=== [{i}] {name}: short DJI name (no timestamp) -- skipping RoMa, "
                        f"using zero correction ===")
                    correction = {k: 0.0 for k in rac.CORRECTION_LABELS}
                    active = list(rac.CORRECTION_LABELS)
                    meta = {"n_keyframes": 0, "tie_points": 0, "sane_angle_deg": args.sane_angle_deg,
                            "sane_pos_m": args.sane_pos_m, "n_ok": 0, "n_sane": 0}
                elif args.skip_calibration:
                    log(f"\n=== [{i}] {name}: --skip-calibration, using all-zero correction ===")
                    correction = {k: 0.0 for k in rac.CORRECTION_LABELS}
                    active = list(rac.CORRECTION_LABELS)
                    meta = {"n_keyframes": 0, "tie_points": 0, "sane_angle_deg": args.sane_angle_deg,
                            "sane_pos_m": args.sane_pos_m, "n_ok": 0, "n_sane": 0}
                else:
                    log(f"\n=== [{i}] Calibrating {name} (device={device}) ===")
                    video_path = Path(row['FullName'])
                    srt_path = csv_rows.resolve_srt(row)
                    try:
                        correction, active, meta = rac.calibrate_video(
                            video_path, srt_path, i, args.n_keyframes, args.tie_points,
                            args.exclude, args.sane_angle_deg, args.sane_pos_m, log)
                    except (RuntimeError, ValueError) as e:
                        log(f"[{name}] calibration FAILED: {e} -- skipping this video entirely")
                        with counters_lock:
                            counters['failed'] += 1
                        continue

                rac.save_result_row(name, correction, active, meta)
                log(f"[{name}] saved result to {rac.RESULTS_CSV}")
                with counters_lock:
                    counters['calibrated'] += 1
                calibrated_this_batch.append((row, correction))

            batch_queue.put(calibrated_this_batch)
        batch_queue.put(None)  # sentinel: no more batches

    calibrator = threading.Thread(target=calibrator_thread_fn, daemon=True)
    calibrator.start()

    # Main thread = renderer. Pulls one finished batch at a time; the ONLY
    # wait here is for the PREVIOUS render batch (a real CPU slot
    # constraint) -- it never waits on calibration beyond the blocking
    # queue.get() below, which returns the instant the calibrator thread has
    # a batch ready (often already waiting by the time we ask).
    prev_batch_pending = []
    batch_num = 0
    while True:
        calibrated_this_batch = batch_queue.get()
        if calibrated_this_batch is None:
            break

        if prev_batch_pending:
            log(f"\nWaiting for batch {batch_num}'s {len(prev_batch_pending)} render(s) to finish "
                f"before starting batch {batch_num + 1}'s renders...")
            drain_all(prev_batch_pending, log)

        log(f"\n---------- Batch {batch_num + 1}/{len(batches)}: starting "
            f"{len(calibrated_this_batch)} render(s) on CPU ----------")
        this_batch_pending = []
        for row, correction in calibrated_this_batch:
            name = row['Name']
            video_path = Path(row['FullName'])
            srt_path = csv_rows.resolve_srt(row)
            correction_tuple = tuple(correction[k] for k in rac.CORRECTION_LABELS)
            chainage_text = rc.chainage_text_from(row.get('start_chg'), row.get('end_chg'))
            title_lines = rc.title_lines_for(row.get('start_twn'), row.get('end_twn'))
            out_path = RENDERED_DIR / f"{rac.output_stem_for(row)}.mp4"
            log_path = RENDERED_DIR / f"{Path(name).stem}_render_log.txt"
            proc, log_file = start_render(video_path, srt_path, out_path, correction_tuple,
                                           args.use_dem, args.max_duration_s, chainage_text,
                                           title_lines, cv_threads_per_render, log_path)
            this_batch_pending.append((proc, log_file, name, out_path))
        log(f"[batch {batch_num + 1}] all {len(this_batch_pending)} render(s) launched")

        prev_batch_pending = this_batch_pending
        batch_num += 1

    calibrator.join()
    if prev_batch_pending:
        log(f"\nWaiting for the final batch's {len(prev_batch_pending)} render(s)...")
        drain_all(prev_batch_pending, log)

    log(f"\nBatch complete. calibrated={counters['calibrated']} skipped={counters['skipped']} "
        f"failed={counters['failed']} (of {len(todo)} candidates).")


if __name__ == "__main__":
    main()
