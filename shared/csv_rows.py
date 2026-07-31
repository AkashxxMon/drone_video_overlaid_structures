"""
Shared CSV row helpers for the manual_calibration/ video list -- used by both
server.py (per-row load/save from the dashboard) and batch_render.py (the
standalone batch-generation script), so the two never disagree about SRT
resolution or the offset-column schema.

Reads AND writes holy_csv.csv -- the SAME single file
roma_dashboard's automated RoMa pipeline reads and writes (see
roma_dashboard/roma_csv_rows.py). There is no separate sidecar file any
more: a manual calibration Save updates that video's OWN row's
dyaw/dpitch/droll/de/dn/du columns directly -- the exact same columns RoMa
calibration writes -- so there is one single source of truth for a video's
6-DOF correction, whichever tool produced it. This module's OFFSET_COLUMNS
(render_core.CORRECTION_KEYS: yaw_offset_deg/pitch_offset_deg/.../
pos_offset_up_m) are manual_calibration's own internal naming; they map to
the CSV's dyaw/dpitch/droll/de/dn/du columns via _OFFSET_TO_CSV_COLUMN, the
same order both use (yaw,pitch,roll,east,north,up).

holy_csv.csv's schema is EXACTLY these columns:
    vid_id, Skip, stem, start_twn, end_twn, start_chg, end_chg, spur_line,
    distance_m, duration_sec, duration_hms, point_count, folder,
    mp4_path, srt_path, kml_path,
    dyaw, dpitch, droll, de, dn, du,
    n_keyframes, tie_points, sane_angle_deg, sane_pos_m, n_ok, n_sane,
    calibrated, timestamp, params_active, rendered, render_status
Shared with roma_dashboard/roma_csv_rows.py -- other scripts must never see
extra columns show up in it. There is no single town/starting_chainage/
ending_chainage column -- start/end town and start/end chainage are each
their own pair of columns (start_twn/end_twn, start_chg/end_chg).

Saving from manual_calibration writes ONLY the touched row's columns
(dyaw/dpitch/droll/de/dn/du plus "calibrated" and a render_status note if
set) -- a read-all/update-one-row/write-all sequence (unavoidable for CSV:
rows have variable byte lengths, so there's no way to overwrite a single
row in place on disk), but every OTHER row's data is left byte-for-byte
untouched; only the target row's columns actually change. See
_set_columns_for_name.
"""

import csv
import threading
from pathlib import Path

import render_core

CSV_PATH = Path(__file__).parent / "holy_csv.csv"

OFFSET_COLUMNS = render_core.CORRECTION_KEYS
# render_core.CORRECTION_KEYS (yaw_offset_deg, pitch_offset_deg,
# roll_offset_deg, pos_offset_east_m, pos_offset_north_m, pos_offset_up_m)
# -> the CSV's own dyaw/dpitch/droll/de/dn/du columns, same
# (yaw,pitch,roll,east,north,up) order as OFFSET_COLUMNS -- these are the
# SAME columns roma_dashboard's automated RoMa pipeline writes.
CSV_CORRECTION_COLUMNS = ("dyaw", "dpitch", "droll", "de", "dn", "du")
_OFFSET_TO_CSV_COLUMN = dict(zip(OFFSET_COLUMNS, CSV_CORRECTION_COLUMNS))
_CSV_TO_OFFSET_COLUMN = dict(zip(CSV_CORRECTION_COLUMNS, OFFSET_COLUMNS))

# holy_csv.csv's own column names -> the internal Name/
# FullName/SRT_paths convention every function below (and manual_calibration/)
# uses. Every other column (start_twn/end_twn/start_chg/end_chg/spur_line/
# dyaw/.../calibrated/rendered/render_status/etc.) is kept under its own
# name -- no remapping needed since callers already read those directly.
_DRAFT_COLUMN_MAP = {
    "stem": "Name",
    "mp4_path": "FullName",
    "srt_path": "SRT_paths",
}
DRAFT_COLUMNS = ["vid_id", "Skip", "stem", "start_twn", "end_twn", "start_chg", "end_chg",
                  "spur_line", "distance_m", "duration_sec", "duration_hms",
                  "point_count", "folder", "mp4_path", "srt_path", "kml_path",
                  *CSV_CORRECTION_COLUMNS,
                  "n_keyframes", "tie_points", "sane_angle_deg", "sane_pos_m",
                  "n_ok", "n_sane", "calibrated", "timestamp", "params_active",
                  "rendered", "render_status"]

# The CSV stores Windows UNC paths (this project's data originates on Windows
# machines); on Linux the same share is reached through a local CIFS mount.
# Map known UNC server+share prefixes to their local mount point so every
# Path(...).exists() check downstream keeps working unmodified.
UNC_TO_LOCAL_MOUNTS = {
    r"\\145.145.53.17\Survey_data": "/home/geoint/network_storage",
    r"\\145.145.48.150\e": "/home/geoint/network_storage_e",
}

# Guards every write to CSV_PATH -- a read-all/update-one-row/write-all
# sequence, so a concurrent write from roma_dashboard's automated pipeline
# (which shares this exact file -- see roma_csv_rows.py's own
# _csv_write_lock, a SEPARATE lock object in a separate process/module,
# see module docstring below save_rows) and this module's own writes don't
# interleave. Note this only guards concurrency WITHIN this process --
# manual_calibration's server.py and roma_dashboard's batch pipeline are
# normally run as separate OS processes, so this lock alone does not
# prevent a genuine cross-process race if both happen to write at the
# exact same instant; in practice these two tools are run at different
# times (manual tuning vs automated batch runs), not concurrently.
_csv_write_lock = threading.Lock()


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
    always writes UNC paths back to the CSV, never the local mount path.

    Matches on a full path SEGMENT boundary (local_prefix followed by '/' or
    end-of-string), not a raw string prefix -- "/home/.../network_storage"
    would otherwise also match "/home/.../network_storage_e/...", picking
    the wrong mount whenever one local path is a string-prefix of another."""
    if not local:
        return local
    for unc_prefix, local_prefix in UNC_TO_LOCAL_MOUNTS.items():
        if local == local_prefix or local.startswith(local_prefix + "/"):
            return unc_prefix + local[len(local_prefix):].replace("/", "\\")
    return local


def load_rows(csv_path=CSV_PATH):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    rows = []
    for raw in raw_rows:
        r = {_DRAFT_COLUMN_MAP.get(k, k): v for k, v in raw.items()}
        # Surface the CSV's own dyaw/dpitch/.../du values under this
        # module's OFFSET_COLUMNS naming too, so existing callers (server.py,
        # batch_render.py) that read row[OFFSET_COLUMN] keep working
        # unchanged -- both namings now point at the same underlying data,
        # no separate sidecar/fallback merge needed any more.
        for csv_col, offset_col in _CSV_TO_OFFSET_COLUMN.items():
            r[offset_col] = r.get(csv_col, "")
        r["FullName"] = resolve_unc_path(r.get("FullName", ""))
        r["SRT_paths"] = resolve_unc_path(r.get("SRT_paths", ""))
        rows.append(r)
    return rows


def _set_columns_for_vid_id(vid_id, updates, csv_path=CSV_PATH):
    """Read-all/update-one-row/write-all: sets every key in `updates` (CSV
    column names, e.g. dyaw/calibrated/render_status) on the row matching
    `vid_id` (the only column guaranteed unique per row -- `stem` is NOT
    unique, several older bare-filename videos like "DJI_0002" appear at
    multiple vid_ids from different flights/folders, so matching by stem
    would silently write the same result into every row sharing that stem)
    and rewrites the CSV, using EXACTLY DRAFT_COLUMNS as the schema -- never
    adds a column beyond that set. Every OTHER row is written back
    byte-for-byte equivalent -- only the target row's columns in `updates`
    actually change."""
    vid_id = str(vid_id).strip()
    with _csv_write_lock:
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            raw_rows = list(csv.DictReader(f))

        matched = False
        for raw in raw_rows:
            if (raw.get("vid_id") or "").strip() == vid_id:
                raw.update(updates)
                matched = True

        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=DRAFT_COLUMNS)
            w.writeheader()
            for raw in raw_rows:
                w.writerow({k: raw.get(k, "") for k in DRAFT_COLUMNS})

        return matched


def save_row_offsets(vid_id, offsets_dict, render_status=None, csv_path=CSV_PATH):
    """Writes ONE video's manually-tuned 6-DOF offsets directly into its OWN
    row (matched by vid_id, the only unique key -- see
    _set_columns_for_vid_id) in holy_csv.csv's
    dyaw/dpitch/droll/de/dn/du columns -- the same columns RoMa calibration
    uses -- and marks calibrated="calibrated" (this video now has a usable
    correction, however it was produced). `offsets_dict` is keyed by
    OFFSET_COLUMNS (yaw_offset_deg, etc.) -- translated to the CSV's own
    dyaw/... names before writing. `render_status`, if given, is also
    written (e.g. clearing a prior render mark when new offsets are saved).
    Does NOT touch any other row."""
    updates = {_OFFSET_TO_CSV_COLUMN[k]: v for k, v in offsets_dict.items()}
    updates["calibrated"] = "calibrated"
    if render_status is not None:
        updates["render_status"] = render_status
    return _set_columns_for_vid_id(vid_id, updates, csv_path)


def mark_rendered(vid_id, csv_path=CSV_PATH):
    """Sets `render_status` to "rendered" for the row matching `vid_id` --
    does NOT touch any other row's columns."""
    return _set_columns_for_vid_id(vid_id, {"render_status": "rendered"}, csv_path)


def resolve_srt(row):
    """holy_csv.csv's srt_path is always a direct path to the
    .srt file itself (verified: every row ends in .srt) -- so this is just
    an existence check, no stem-matching fallback needed. Note the "Name"/
    stem column here does NOT match the actual filename (e.g.
    stem="..._0001" but the real file is "..._0001_V.srt"), so deriving the
    SRT filename from it would be wrong; srt_path is authoritative."""
    raw = (row.get("SRT_paths") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_file() else None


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


def row_skipped(row):
    """True if this row's `Skip` column marks it as excluded from batch
    rendering (holy_csv.csv's own manually-curated column -- a video flagged
    here is never rendered by a whole-batch run, regardless of render_status/
    offsets/etc.)."""
    return (row.get("Skip") or "").strip().lower() == "yes"


def first_loadable_index(rows, start=0):
    for i in range(start, len(rows)):
        if row_loadable(rows[i]):
            return i
    return None
