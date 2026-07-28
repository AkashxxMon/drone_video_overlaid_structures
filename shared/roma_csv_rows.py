"""
CSV row helpers for roma_dashboard, reading final_list_2000km_with_chainage.csv
-- the SINGLE video list for the whole project now (supersedes
final_list_draft.csv / Video_final_list.csv / Dankuni_Andal_video_filelist.csv).

final_list_2000km_with_chainage.csv's schema is EXACTLY these columns:
    Sr-No, stem, folder, mp4_path, srt_path, kml_path, distance_m,
    duration_sec, duration_hms, start_twn, end_twn, start_chg, end_chg,
    rendered, render_status
(rendered/render_status are appended by this module -- see mark_rendered/
mark_skipped -- and won't exist in the file until first written.) This
module never adds, expects, or writes any column beyond that set --
manual_calibration/'s 6-DOF offset/path_flipped/render_status bookkeeping
lives in a separate sidecar file (see csv_rows.py), not in this one.
"""

import csv
from pathlib import Path

CSV_PATH = Path(__file__).parent / "final_list_2000km_with_chainage.csv"

DRAFT_COLUMNS = ["Sr-No", "stem", "folder", "mp4_path", "srt_path", "kml_path",
                  "distance_m", "duration_sec", "duration_hms",
                  "start_twn", "end_twn", "start_chg", "end_chg",
                  "rendered", "render_status"]

# final_list_2000km_with_chainage.csv's own column names -> the internal
# names the rest of roma_dashboard already expects (Name/FullName/SRT_paths,
# matching csv_rows.py's convention so resolve_srt/row_loadable below read
# the same). start_twn/end_twn/start_chg/end_chg are kept under their own
# names (no single starting_chainage/ending_chainage/town column exists in
# this schema -- the old draft file merged what this file keeps as two
# separate start/end pairs).
_COLUMN_MAP = {
    "Sr-No": "SrNo",
    "stem": "Name",
    "mp4_path": "FullName",
    "srt_path": "SRT_paths",
    "start_twn": "start_twn",
    "end_twn": "end_twn",
    "start_chg": "start_chg",
    "end_chg": "end_chg",
    "rendered": "rendered",
    "render_status": "render_status",
}

# Same UNC-share -> local-mount mapping as csv_rows.py (this project's data
# originates on Windows machines; same physical shares, so same mapping).
UNC_TO_LOCAL_MOUNTS = {
    r"\\145.145.53.17\Survey_data": "/home/geoint/network_storage",
    r"\\145.145.48.150\e": "/home/geoint/network_storage_e",
}


def resolve_unc_path(raw):
    """Translate a Windows UNC path to its local mount equivalent, if known."""
    if not raw:
        return raw
    for unc_prefix, local_prefix in UNC_TO_LOCAL_MOUNTS.items():
        if raw.startswith(unc_prefix):
            return local_prefix + raw[len(unc_prefix):].replace("\\", "/")
    return raw


def load_rows(csv_path=CSV_PATH):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    rows = []
    for raw in raw_rows:
        r = {}
        for src_key, val in raw.items():
            dst_key = _COLUMN_MAP.get((src_key or "").strip(), src_key)
            r[dst_key] = (val or "").strip()
        r["FullName"] = resolve_unc_path(r.get("FullName", ""))
        r["SRT_paths"] = resolve_unc_path(r.get("SRT_paths", ""))
        rows.append(r)
    return rows


def resolve_srt(row):
    """final_list_2000km_with_chainage.csv's srt_path is always a direct path
    to the .srt file itself (every row ends in .srt, unlike the old CSV which
    sometimes pointed at a folder) -- so this is just an existence check, no
    stem-matching fallback needed. The "Name"/stem column does NOT
    necessarily match the actual filename (e.g. stem="..._0001" but the real
    file is "..._0001_V.srt"), so deriving the SRT filename from it would be
    wrong; srt_path is authoritative."""
    raw = (row.get("SRT_paths") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_file() else None


def row_loadable(row):
    return Path(row.get("FullName", "")).exists() and resolve_srt(row) is not None


def first_loadable_index(rows, start=0):
    for i in range(start, len(rows)):
        if row_loadable(rows[i]):
            return i
    return None


def row_rendered(row):
    """True only if the `rendered` column says so -- written by
    mark_rendered() ONLY after a render subprocess exits with code 0 (see
    batch_roma_calibration.py's _reap_finished). Deliberately does NOT infer
    completion from the output .mp4 merely existing: cv2.VideoWriter writes
    incrementally, so a killed-mid-render process can still leave behind a
    file that "exists" but is truncated/corrupt -- this column is the only
    source of truth for "actually finished", so resuming a batch always
    re-renders anything not explicitly marked here, overwriting any
    incomplete leftover file rather than mistaking it for done."""
    return (row.get("rendered") or "").strip().lower() == "rendered"


def _set_column_for_name(name, column, value, csv_path):
    """Shared read-modify-write helper for mark_rendered/mark_skipped: sets
    `column` to `value` for the row matching `name` (the stem column) and
    rewrites the CSV, using EXACTLY DRAFT_COLUMNS as the schema -- never adds
    a column beyond that set. Read-modify-write of the whole file -- fine at
    this file's size (hundreds of rows), and batch_roma_calibration.py only
    ever calls this from its single main thread (via _reap_finished), never
    from concurrent render subprocesses, so there's no write-write race to
    guard against."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        raw_rows = list(reader)

    matched = False
    for raw in raw_rows:
        if (raw.get("stem") or "").strip() == name:
            raw[column] = value
            matched = True

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DRAFT_COLUMNS)
        w.writeheader()
        for raw in raw_rows:
            w.writerow({k: raw.get(k, "") for k in DRAFT_COLUMNS})

    return matched


def mark_rendered(name, csv_path=CSV_PATH):
    """Sets the `rendered` column to "rendered" for the row matching `name`
    (the stem column) and clears any prior `render_status` skip note."""
    _set_column_for_name(name, "render_status", "", csv_path)
    return _set_column_for_name(name, "rendered", "rendered", csv_path)


def mark_skipped(name, reason, csv_path=CSV_PATH):
    """Sets the `render_status` column to `reason` (e.g.
    "skipped_no_calibration") for the row matching `name` -- used when a
    video has no saved RoMa correction to render with."""
    return _set_column_for_name(name, "render_status", reason, csv_path)
