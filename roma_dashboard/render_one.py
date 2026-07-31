"""
Renders exactly one video with a given constant 6-DOF correction, via
render_core.render_video(). Meant to be invoked as a SUBPROCESS (see
batch_roma_calibration.py) so rendering (CPU, plain OpenCV, no GPU/torch
dependency at all) runs in its own OS process -- fully independent of
whatever the calibration side is doing (RoMa on GPU-if-available) for the
next video, with no GIL or resource contention between the two.

Usage:
  python render_one.py --video V.mp4 --srt V.srt --output out.mp4 \
      --correction 0.9 -1.2 0.2 -10.2 10.7 -9.0
"""

import argparse
import sys
from pathlib import Path

import cv2

APP_DIR = Path(__file__).parent
sys.path.insert(0, str(APP_DIR.parent / "shared"))
import render_core as rc  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--srt', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--correction', type=float, nargs=6, required=True,
                         metavar=('dyaw', 'dpitch', 'droll', 'de', 'dn', 'du'))
    parser.add_argument('--use-dem', action='store_true')
    parser.add_argument('--max-duration-s', type=float, default=None)
    parser.add_argument('--chainage-text', default='',
                         help='e.g. "15+200 to 17+200", shown on the intro card')
    parser.add_argument('--title-line', dest='title_lines', action='append', default=None,
                         help='intro card title line -- pass 3 times (once per line) to override '
                              'render_core.INTRO_TITLE_LINES for this video, e.g. '
                              '--title-line "DFC East West Corridor" --title-line "Kharagpur Dankuni Section" '
                              '--title-line "Alignment Video Walkthrough"')
    parser.add_argument('--cv-threads', type=int, default=None,
                         help='cap OpenCV/TBB internal threads for this process -- when '
                              'batch_roma_calibration.py runs many render_one.py subprocesses '
                              'concurrently, each defaulting to ALL cores would thrash instead '
                              'of dividing them up cleanly.')
    args = parser.parse_args()

    if args.cv_threads:
        cv2.setNumThreads(args.cv_threads)

    def log(msg):
        print(msg, flush=True)

    rc.render_video(args.video, args.srt, args.output, correction=tuple(args.correction),
                     use_dem=args.use_dem, max_duration_s=args.max_duration_s,
                     chainage_text=args.chainage_text, title_lines=args.title_lines, log=log)
    rc.compress_video_nvenc(args.output, log=log)
    log(f"Done -> {args.output}")


if __name__ == "__main__":
    main()
