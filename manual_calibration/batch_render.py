r"""
Batch-renders every CSV row (video + resolved SRT + saved 6-DOF offset) into
its own overlaid output video, one at a time. Spawned as a subprocess by
server.py's /api/generate so progress streams live to the dashboard; can
also be run standalone: py batch_render.py [--test-clip 25] [--output-dir C:\local\path]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
import csv_rows  # noqa: E402
import render_core  # noqa: E402


def main(max_duration_s=None, output_dir=None):
    rows = csv_rows.load_rows()
    total = len(rows)
    done = skipped = failed = already_done = 0

    # Use specified output dir or default to local user directory
    if output_dir is None:
        output_dir = render_core.OUTPUT_BASE_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    for i, row in enumerate(rows):
        name = row.get("Name", f"row{i}")
        print(f"\n=== [{i + 1}/{total}] {name} ===")

        # Skip if already rendered (unless test mode)
        if not max_duration_s and csv_rows.is_row_rendered(row):
            print(f"  SKIP: already rendered")
            already_done += 1
            continue

        video_path = Path(row.get("FullName", ""))
        if not video_path.exists():
            print(f"  SKIP: video not found at {video_path}")
            skipped += 1
            continue
        srt_path = csv_rows.resolve_srt(row)
        if srt_path is None:
            print(f"  SKIP: no .SRT found in {row.get('SRT_paths') or '(empty)'}")
            skipped += 1
            continue

        correction = csv_rows.row_correction(row)
        if not csv_rows.row_has_offsets(row):
            print("  NOTE: no saved offsets for this row -- rendering with raw (uncorrected) telemetry")

        suffix = "_test_clip" if max_duration_s else "_overlaid_1080p"
        output = render_core.get_output_path(video_path, suffix=suffix, output_base_dir=output_dir)
        try:
            render_core.render_video(video_path, srt_path, output, correction, max_duration_s=max_duration_s, log=print)

            # Mark as rendered only for full videos (not test clips)
            if not max_duration_s:
                # Calculate chainage range
                srt_records = render_core.parse_srt(str(srt_path))
                chainage_range = render_core.flight_chainage_range(srt_records)
                if chainage_range:
                    start_km, end_km = chainage_range
                    row["starting_chainage"] = render_core.format_chainage(start_km)
                    row["ending_chainage"] = render_core.format_chainage(end_km)
                    print(f"  Chainage: {row['starting_chainage']} to {row['ending_chainage']}")
                else:
                    row["starting_chainage"] = ""
                    row["ending_chainage"] = ""

                row["render_status"] = "rendered"
                csv_rows.save_rows(rows)
                print(f"  ✓ Marked as rendered in CSV")

            done += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            failed += 1

    print(f"\n=== Batch complete: {done} done, {already_done} already rendered, {skipped} skipped, {failed} failed (of {total}) ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch render videos with optional test clip duration")
    parser.add_argument("--test-clip", type=float, default=None,
                        help="Render only first N seconds of each video (for testing)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for rendered videos (default: ~/drone_calibration_output)")
    args = parser.parse_args()
    main(max_duration_s=args.test_clip, output_dir=args.output_dir)
