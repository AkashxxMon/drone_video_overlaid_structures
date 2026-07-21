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

# The CSV stores Windows UNC paths (this project's data originates on Windows
# machines); on Linux the same share is reached through a local CIFS mount.
# Map known UNC server+share prefixes to their local mount point so every
# Path(...).exists() check downstream keeps working unmodified.
UNC_TO_LOCAL_MOUNTS = {
    r"\\145.145.53.17\Survey_data": "/home/geoint/network_storage",
}


def resolve_unc_path(raw):
    """Translate a Windows UNC path to its local mount equivalent, if known."""
    if not raw:
        return raw
    for unc_prefix, local_prefix in UNC_TO_LOCAL_MOUNTS.items():
        if raw.startswith(unc_prefix):
            return local_prefix + raw[len(unc_prefix):].replace("\\", "/")
    return raw


def unresolve_unc_path(local):
    """Inverse of resolve_unc_path -- so a load -> mutate -> save round trip
    always writes UNC paths back to the CSV, never the local mount path."""
    if not local:
        return local
    for unc_prefix, local_prefix in UNC_TO_LOCAL_MOUNTS.items():
        if local.startswith(local_prefix):
            return unc_prefix + local[len(local_prefix):].replace("/", "\\")
    return local


def load_rows(csv_path=CSV_PATH):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in OFFSET_COLUMNS:
            r.setdefault(k, "")
        r["FullName"] = resolve_unc_path(r.get("FullName", ""))
        r["SRT_paths"] = resolve_unc_path(r.get("SRT_paths", ""))
    return rows


def save_rows(rows, csv_path=CSV_PATH):
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        for r in rows:
            out = {k: r.get(k, "") for k in FIELDNAMES}
            out["FullName"] = unresolve_unc_path(out["FullName"])
            out["SRT_paths"] = unresolve_unc_path(out["SRT_paths"])
            w.writerow(out)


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
