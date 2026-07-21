"""
Shared CSV row helpers for the Dankuni-Andal batch video list -- used by both
server.py (per-row load/save from the dashboard) and batch_render.py (the
standalone batch-generation script), so the two never disagree about SRT
resolution or the offset-column schema.
"""

import csv
from pathlib import Path

import render_core

CSV_PATH = Path(__file__).parent / "Dankuni_Andal_video_filelist.csv"
OFFSET_COLUMNS = render_core.CORRECTION_KEYS
FIELDNAMES = ["Name", "FullName", "SRT_paths", *OFFSET_COLUMNS, "path_flipped", "starting_chainage", "ending_chainage", "render_status"]


def load_rows(csv_path=CSV_PATH):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in OFFSET_COLUMNS:
            r.setdefault(k, "")
    return rows


def save_rows(rows, csv_path=CSV_PATH):
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDNAMES})


def resolve_srt(row):
    """SRT_paths has been seen in two shapes in this CSV: a direct path to
    the .srt file itself, or a FOLDER containing an .srt sharing the video's
    filename stem. Handle both rather than assume one."""
    raw = (row.get("SRT_paths") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p
    if not p.is_dir():
        return None
    stem = Path(row["Name"]).stem
    for ext in (".srt", ".SRT", ".Srt"):
        cand = p / f"{stem}{ext}"
        if cand.exists():
            return cand
    try:
        for f in p.iterdir():
            if f.suffix.lower() == ".srt" and f.stem.lower() == stem.lower():
                return f
    except OSError:
        pass
    return None


def row_correction(row):
    return tuple(float(row[k]) if row.get(k) not in (None, "") else 0.0 for k in OFFSET_COLUMNS)


def row_offsets_dict(row):
    return {k: (float(row[k]) if row.get(k) not in (None, "") else 0.0) for k in OFFSET_COLUMNS}


def row_has_offsets(row):
    return any(row.get(k) not in (None, "") for k in OFFSET_COLUMNS)


def row_loadable(row):
    return Path(row.get("FullName", "")).exists() and resolve_srt(row) is not None


def is_row_rendered(row):
    """Check if this row's video has already been rendered."""
    return row.get("render_status", "").strip().lower() == "rendered"


def first_loadable_index(rows, start=0):
    for i in range(start, len(rows)):
        if row_loadable(rows[i]):
            return i
    return None
