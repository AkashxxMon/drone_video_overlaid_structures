"""
Batch RoMa calibration + render across every loadable video in
holy_csv.csv (the SINGLE file for the whole project -- video
list AND calibration results live in the same row, via
shared/roma_csv_rows.py; there is no separate results CSV any more).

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
holy_csv.csv already says "rendered" -- set ONLY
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
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
# same network destination as manual_calibration's OUTPUT_BASE_DIR (see
# render_core.py), so both pipelines' final renders land in one place.
RENDERED_DIR = rc.OUTPUT_BASE_DIR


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
    completed. Marks `rendered` in holy_csv.csv ONLY
    on exit code 0 -- this is the single point in the whole pipeline where a render's
    actual success/failure becomes known, so it's the only place this
    should be written (never on subprocess launch, never from the output
    file merely existing). Returns how many were reaped this pass."""
    reaped = 0
    for i in range(len(pending) - 1, -1, -1):
        proc, log_file, name, vid_id, out_path = pending[i]
        ret = proc.poll()
        if ret is not None:
            log_file.close()
            log(f"[{name}] render finished (exit {ret}) -> {out_path}")
            if ret == 0:
                csv_rows.mark_rendered(vid_id)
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


CALIBRATION_WORKERS = 4  # concurrent videos in run_calibration_only's thread pool -- see
                          # its docstring for why this doesn't multiply GPU memory/compute


def run_calibration_only(todo, args, device, log):
    """--skip-render path: GPU calibration only, no render subprocesses.
    Every result is saved directly into that video's own row in
    holy_csv.csv (with calibrated="calibrated") as it
    completes; later, once geojsons are ready, a separate batch-render run
    reads those saved corrections back out and renders everything at once.

    Runs up to CALIBRATION_WORKERS videos' calibrate_video() concurrently
    in a thread pool -- previously this was a plain sequential loop, which
    left the GPU idle during every video's CPU-bound steps (ortho-mosaic
    build/tile fetch, DEM datum-shift lookup, PnP/RANSAC solve), all of
    which happen between RoMa's actual GPU forward passes. With several
    videos in flight at once, one video's CPU-bound work overlaps with
    another's GPU-bound RoMa match instead of leaving the GPU idle between
    them.

    This is safe only because of three things done alongside this change:
      - RomaTopKMatcher.match() (calibration.py) now holds match_lock for
        its whole body, so only one physical RoMa forward pass ever runs at
        a time regardless of how many videos are queued here -- concurrency
        overlaps each video's CPU-bound work, NOT the GPU compute itself.
        This also keeps peak GPU memory flat (one forward pass' worth),
        not multiplied by CALIBRATION_WORKERS.
      - ortho_tiles.build_mosaic()'s stitched-mosaic cache read/write and
        tile fetch are now atomic-write + per-cache-key-locked, so two
        videos covering the same/overlapping flight area don't race each
        other's cache files or duplicate the fetch+stitch work.
      - save_result_row() (render_averaged_calibration.py) delegates to
        roma_csv_rows.save_calibration_result(), which holds a lock for its
        whole read-modify-write of holy_csv.csv, so two
        videos finishing around the same time don't silently clobber each
        other's row.
    The already-calibrated check stays on the main thread before
    submission -- it's trivial/cheap and doesn't need a worker slot."""
    results = rac.load_results()  # {vid_id -> row}; resume check uses the explicit `calibrated` column
    n_calibrated = n_skipped = n_failed = 0
    counters_lock = threading.Lock()

    def calibrate_one(i, row):
        nonlocal n_calibrated, n_failed
        name = row['Name']
        vid_id = row['SrNo']
        log(f"\n=== [{i}] Calibrating {name} (vid_id={vid_id}, device={device}) ===")
        video_path = Path(row['FullName'])
        srt_path = csv_rows.resolve_srt(row)
        try:
            correction, active, meta = rac.calibrate_video(
                video_path, srt_path, i, args.n_keyframes, args.tie_points,
                args.exclude, args.sane_angle_deg, args.sane_pos_m, log)
        except (RuntimeError, ValueError) as e:
            log(f"[{name}] calibration FAILED: {e} -- skipping this video entirely")
            with counters_lock:
                n_failed += 1
            return

        rac.save_result_row(vid_id, correction, active, meta)
        log(f"[{name}] saved result to {csv_rows.CSV_PATH}")
        with counters_lock:
            n_calibrated += 1

    to_submit = []
    for i, row in todo:
        name = row['Name']
        vid_id = row['SrNo']
        if not args.force and rac.row_calibrated(vid_id, results):
            log(f"\n[{name}] already calibrated -- skipping (--force to redo)")
            n_skipped += 1
            continue

        to_submit.append((i, row))

    if to_submit:
        log(f"\nCalibrating {len(to_submit)} video(s), up to {CALIBRATION_WORKERS} concurrently...")
        with ThreadPoolExecutor(max_workers=CALIBRATION_WORKERS) as pool:
            futures = [pool.submit(calibrate_one, i, row) for i, row in to_submit]
            for f in as_completed(futures):
                f.result()  # re-raise anything calibrate_one itself didn't catch (a real bug), instead of losing it silently

    log(f"\nCalibration-only run complete. calibrated={n_calibrated} skipped={n_skipped} "
        f"failed={n_failed} (of {len(todo)} candidates). No rendering was performed "
        f"(--skip-render) -- results are in {csv_rows.CSV_PATH}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-keyframes', type=int, default=15)
    parser.add_argument('--tie-points', type=int, default=2000)
    parser.add_argument('--exclude', default='',
                         help='comma-separated params to exclude entirely, e.g. "roll,east,north"')
    parser.add_argument('--sane-angle-deg', type=float, default=20.0)
    parser.add_argument('--sane-pos-m', type=float, default=40.0)
    parser.add_argument('--use-dem', action='store_true')
    parser.add_argument('--max-duration-s', type=float, default=None, help='cap render length (test mode)')
    parser.add_argument('--force', action='store_true', help='recalibrate/re-render even if already done')
    parser.add_argument('--limit', type=int, default=None, help='cap how many videos to process (test mode)')
    parser.add_argument('--name', default=None,
                         help='render/calibrate only the single row whose `vid_id` column matches this '
                              '(e.g. 42), instead of the whole CSV. Combine with '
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
                              'render videos whose row in holy_csv.csv already says '
                              'calibrated="calibrated" (e.g. produced by a separate calibration run). '
                              'Any video with no saved calibration is marked render_status=aborted in '
                              'that same row and skipped (not rendered), then the batch moves on to the '
                              'next video -- it does NOT stop the whole run. Use this when RoMa '
                              'calibration for this batch is being run separately/beforehand.')
    parser.add_argument('--skip-render', action='store_true',
                         help='calibrate every video and save the result into its own row in '
                              'holy_csv.csv only -- no rendering at all, no '
                              'batching/threading, --batch-size ignored. Use this now (final geojsons '
                              
                              'not ready yet); apply the saved corrections and batch-render everything '
                              'later once they are.')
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
    log_lock = threading.Lock()

    def log(msg):
        # Locked so concurrent calibration threads (--skip-render's
        # thread-pool path, see run_calibration_only) never interleave their
        # stdout/file writes mid-message -- a print() call is individually
        # atomic, but two back-to-back prints (stdout then file) per log()
        # call are not, without this.
        with log_lock:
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
    todo = [(i, r) for i, r in enumerate(rows) if csv_rows.row_loadable(r) and not csv_rows.row_skipped(r)]
    log(f"{len(todo)}/{len(rows)} rows in {csv_rows.CSV_PATH.name} have both a video and a resolvable SRT "
        f"and are not marked Skip=yes.")
    if args.name:
        todo = [(i, r) for i, r in todo if r['SrNo'] == args.name]
        if not todo:
            raise SystemExit(f"vid_id {args.name!r} not found among loadable rows in {csv_rows.CSV_PATH.name}")
    elif args.limit:
        todo = todo[:args.limit]

    if args.skip_render:
        run_calibration_only(todo, args, device, log)
        return

    if args.use_saved_calibration_only:
        # Every video's calibrated/not-calibrated status is already fully
        # known up front (holy_csv.csv isn't being written
        # by anything else while this runs) -- so filter down to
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
            vid_id = row['SrNo']
            if already_done(row) or rac.row_calibrated(vid_id, results):
                renderable.append((i, row))
            else:
                aborted.append((i, row))
        for i, row in aborted:
            name = row['Name']
            vid_id = row['SrNo']
            log(f"[{name}] no saved calibration in {csv_rows.CSV_PATH.name} -- aborted "
                f"(marked render_status=aborted in {csv_rows.CSV_PATH.name})")
            csv_rows.mark_skipped(vid_id, "aborted")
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
                vid_id = row['SrNo']
                if not args.force and already_done(row):
                    log(f"\n[{name}] already rendered -- skipping (--force to redo)")
                    with counters_lock:
                        counters['skipped'] += 1
                    continue

                # --force means "redo work even if already done" -- it does
                # NOT mean "ignore a perfectly good saved calibration". Under
                # --use-saved-calibration-only there is no live-RoMa
                # fallback at all (see below), so reusing the saved
                # correction happens regardless of --force; --force only
                # skips this reuse in the normal (live-RoMa-capable) path,
                # where it means "recalibrate via RoMa even though a saved
                # correction already exists".
                if (args.use_saved_calibration_only or not args.force) and rac.row_calibrated(vid_id, results):
                    # Calibrated in an earlier --skip-render pass (or a
                    # previous run of this same batch script) -- reuse that
                    # saved correction instead of re-running RoMa for it.
                    log(f"\n[{name}] already calibrated -- reusing saved correction, rendering only")
                    saved = results[vid_id]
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
                    log(f"\n[{name}] no saved calibration in {csv_rows.CSV_PATH.name} and "
                        f"--use-saved-calibration-only is set -- aborted (marked "
                        f"render_status=aborted in {csv_rows.CSV_PATH.name}), moving to next video")
                    csv_rows.mark_skipped(vid_id, "aborted")
                    with counters_lock:
                        counters['skipped'] += 1
                    continue

                if args.skip_calibration:
                    log(f"\n=== [{i}] {name}: --skip-calibration, using all-zero correction ===")
                    correction = {k: 0.0 for k in rac.CORRECTION_LABELS}
                    active = list(rac.CORRECTION_LABELS)
                    meta = {"n_keyframes": 0, "tie_points": 0, "sane_angle_deg": args.sane_angle_deg,
                            "sane_pos_m": args.sane_pos_m, "n_ok": 0, "n_sane": 0}
                else:
                    log(f"\n=== [{i}] Calibrating {name} (vid_id={vid_id}, device={device}) ===")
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

                rac.save_result_row(vid_id, correction, active, meta)
                log(f"[{name}] saved result to {csv_rows.CSV_PATH}")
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
            vid_id = row['SrNo']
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
            this_batch_pending.append((proc, log_file, name, vid_id, out_path))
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
