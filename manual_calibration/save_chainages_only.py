#!/usr/bin/env python3
"""Calculate and save chainage values for all videos without re-rendering."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
import csv_rows  # noqa: E402
import render_core  # noqa: E402

def main():
    rows = csv_rows.load_rows()
    total = len(rows)
    updated = 0

    print(f"Calculating chainage values for {total} videos...\n")

    for i, row in enumerate(rows):
        name = row.get("Name", f"row{i}")
        srt_path = csv_rows.resolve_srt(row)

        if srt_path is None:
            print(f"[{i+1}/{total}] {name}: No SRT found, skipping")
            continue

        try:
            # Parse SRT and calculate chainage
            srt_records = render_core.parse_srt(str(srt_path))
            chainage_range = render_core.flight_chainage_range(srt_records)

            if chainage_range:
                start_km, end_km = chainage_range
                row["starting_chainage"] = render_core.format_chainage(start_km)
                row["ending_chainage"] = render_core.format_chainage(end_km)
                print(f"[{i+1}/{total}] {name}: {row['starting_chainage']} to {row['ending_chainage']} ✓")
                updated += 1
            else:
                row["starting_chainage"] = ""
                row["ending_chainage"] = ""
                print(f"[{i+1}/{total}] {name}: No chainage data")

        except Exception as e:
            print(f"[{i+1}/{total}] {name}: ERROR - {e}")

    # Save all rows with chainage values
    csv_rows.save_rows(rows)
    print(f"\n✅ Done! Updated {updated}/{total} videos with chainage values")
    print(f"Saved to: {csv_rows.CSV_PATH}")

if __name__ == "__main__":
    main()
