"""
One-off: renders DJI_20260709104302_0002_V.MP4 with its saved calibration
(yaw=-5.0 from the CSV). The intro title card (aarvee/DFCCIL logos, corridor
title, chainage range, date) is now built into render_core.render_video()
itself -- applied automatically to the first render_core.INTRO_SECONDS of
every video it renders -- so this script no longer builds or composites it
manually; it's kept around as a quick single-video runner.

Run:  py make_intro_video.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
import render_core as rc  # noqa: E402

VIDEO_PATH = Path(r"\\145.145.53.17\Survey_data\DFCC_Flying_Videos\Outputs\DANKUNI TO ANDAL(CH 0 TO 200)\Videos\DJI_20260709104302_0002_V.MP4")
SRT_PATH = Path(r"\\145.145.53.17\Survey_data\DFCC_Flying_Videos\Outputs\10-07-2026\DANKUNI TO ANDAL(CH 0 TO 200)\RAW\DJI_20260709104302_0002_V.SRT")
OUTPUT_PATH = VIDEO_PATH.parent / "overlaid_output" / f"{VIDEO_PATH.stem}_overlaid_1080p.mp4"
CORRECTION = (-5.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # this row's saved calibration (yaw only)


def main():
    rc.render_video(VIDEO_PATH, SRT_PATH, OUTPUT_PATH, CORRECTION, log=print)
    print(f"Done -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
