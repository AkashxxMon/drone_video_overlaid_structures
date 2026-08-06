r"""
Batch-renders every CSV row (video + resolved SRT + saved 6-DOF offset) into
its own overlaid output video, one at a time. Spawned as a subprocess by
server.py's /api/generate so progress streams live to the dashboard; can
also be run standalone: py batch_render.py [--test-clip 25] [--output-dir C:\local\path]
[--vid-ids 12,47,103]

--vid-ids restricts the batch to just those rows (matched by the CSV's own
vid_id column) instead of every row -- omit it to render everything, same as
before this option existed.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
import csv_schema  # noqa: E402
import render_core  # noqa: E402


def main(max_duration_s=None, output_dir=None, vid_ids=None):
    rows = csv_schema.manual_load_rows()
    if vid_ids:
        wanted = {str(v).strip() for v in vid_ids}
        rows = [r for r in rows if str(r.get("vid_id", "")).strip() in wanted]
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
        vid_id = row.get("vid_id")
        print(f"\n=== [{i + 1}/{total}] {name} (vid_id={vid_id}) ===")

        if csv_schema.row_skipped(row):
            print(f"  SKIP: marked Skip=yes")
            skipped += 1
            continue

        # Skip if already rendered (unless test mode)
        if not max_duration_s and csv_schema.manual_is_row_rendered(row):
            print(f"  SKIP: already rendered")
            already_done += 1
            continue

        video_path = Path(row.get("FullName", ""))
        if not video_path.exists():
            print(f"  SKIP: video not found at {video_path}")
            skipped += 1
            continue
        srt_path = csv_schema.resolve_srt(row)
        if srt_path is None:
            print(f"  SKIP: no .SRT found in {row.get('SRT_paths') or '(empty)'}")
            skipped += 1
            continue

        correction = csv_schema.manual_row_correction(row)
        if not csv_schema.manual_row_has_offsets(row):
            print("  NOTE: no saved offsets for this row -- rendering with raw (uncorrected) telemetry")

        chainage_text = render_core.chainage_text_from(row.get("start_chg"), row.get("end_chg"))
        title_lines = render_core.title_lines_for(row.get("start_twn"), row.get("end_twn"))

        suffix = "_test_clip" if max_duration_s else "_overlaid_1080p"
        output = render_core.get_output_path(video_path, suffix=suffix, output_base_dir=output_dir)
        try:
            render_core.render_video(video_path, srt_path, output, correction, max_duration_s=max_duration_s,
                                     chainage_text=chainage_text, title_lines=title_lines, log=print)
            render_core.compress_video_nvenc(output, log=print)

            # Mark as rendered only for full videos (not test clips) -- CSV's
            # own start_chg/end_chg/start_twn/end_twn are authoritative
            # source data, never recomputed/overwritten here. Updates ONLY
            # this row's render_status column, not the whole CSV. Matched
            # by vid_id (the only column guaranteed unique per row).
            if not max_duration_s:
                csv_schema.manual_mark_rendered(vid_id)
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
    parser.add_argument("--vid-ids", type=str, default=None,
                        help="Comma-separated vid_id list to render just those rows (default: every row)")
    args = parser.parse_args()
    vid_ids = args.vid_ids.split(",") if args.vid_ids else None
    main(max_duration_s=args.test_clip, output_dir=args.output_dir, vid_ids=vid_ids)
