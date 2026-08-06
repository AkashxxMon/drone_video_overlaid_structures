"""
All holy_csv.csv row reading/writing for both tools that share this file:
manual_calibration (server.py, batch_render.py) and roma_dashboard
(batch_roma_calibration.py). One row per video; manual tuning and RoMa
calibration both write into the SAME row's dyaw/dpitch/droll/de/dn/du
columns -- there is no separate file or sidecar per tool.

Used to be two near-duplicate modules (csv_rows.py, roma_csv_rows.py) with
~9 byte-identical functions between them. Merged into one here. Three
function names needed disambiguating because the two tools give them
genuinely different behavior, not just a different implementation of the
same thing:
  - load_rows: manual_load_rows() keeps raw values as-is and also mirrors
    the CSV's dyaw/... values under render_core.CORRECTION_KEYS naming (for
    manual_calibration's own offset-column convention); roma_load_rows()
    strips whitespace from every key AND value, and additionally remaps
    vid_id -> SrNo.
  - row_correction: manual_row_correction() returns a TUPLE keyed by
    render_core.CORRECTION_KEYS order; roma_row_correction() returns a DICT
    keyed by the raw CSV column names (dyaw, dpitch, ...).
  - mark_rendered: manual_mark_rendered() sets the `render_status` column;
    roma_mark_rendered() sets a separate `rendered` column and clears
    `render_status`.
Everything else below (resolve_unc_path, resolve_srt, row_loadable,
row_skipped, first_loadable_index, set_columns_for_vid_id) is genuinely
identical between the two tools and has always been shared.

holy_csv.csv's schema is EXACTLY these columns:
    vid_id, Skip, stem, start_twn, end_twn, start_chg, end_chg, spur_line,
    distance_m, duration_sec, duration_hms, point_count, folder,
    mp4_path, srt_path, kml_path,
    dyaw, dpitch, droll, de, dn, du,
    n_keyframes, tie_points, sane_angle_deg, sane_pos_m, n_ok, n_sane,
    calibrated, timestamp, params_active, rendered, render_status
(timestamp/params_active/rendered/render_status are appended by
roma_save_calibration_result/roma_mark_rendered/roma_mark_skipped and won't
exist in the file until first written.)
"""

import csv
import threading
from datetime import datetime
from pathlib import Path

import render_core

CSV_PATH = Path(__file__).parent / "holy_csv.csv"

CSV_SCHEMA_COLUMNS = ["vid_id", "Skip", "stem", "start_twn", "end_twn", "start_chg", "end_chg",
                       "spur_line", "distance_m", "duration_sec", "duration_hms",
                       "point_count", "folder", "mp4_path", "srt_path", "kml_path",
                       "dyaw", "dpitch", "droll", "de", "dn", "du",
                       "n_keyframes", "tie_points", "sane_angle_deg", "sane_pos_m",
                       "n_ok", "n_sane", "calibrated", "timestamp", "params_active",
                       "rendered", "render_status"]

# The CSV stores Windows UNC paths (this project's data originates on Windows
# machines); on Linux the same share is reached through a local CIFS mount.
UNC_TO_LOCAL_MOUNTS = {
    r"\\145.145.53.17\Survey_data": "/home/geoint/network_storage",
    r"\\145.145.48.150\e": "/home/geoint/network_storage_e",
}

# Guards every write to CSV_PATH -- a read-all/update-one-row/write-all
# sequence. manual_calibration's server.py and roma_dashboard's batch
# pipeline normally run as separate OS processes, each importing this module
# fresh into its own interpreter, so this single lock object is never
# actually shared between the two tools at runtime -- it only ever matters
# WITHIN one process (e.g. roma's --skip-render thread-pool, several videos
# finishing calibration around the same time).
_csv_write_lock = threading.Lock()


def resolve_unc_path(raw):
    """Translate a Windows UNC path to its local mount equivalent, if known."""
    if not raw:
        return raw
    for unc_prefix, local_prefix in UNC_TO_LOCAL_MOUNTS.items():
        if raw.startswith(unc_prefix):
            return local_prefix + raw[len(unc_prefix):].replace("\\", "/")
    return raw


def resolve_srt(row):
    """holy_csv.csv's srt_path is always a direct path to the .srt file
    itself -- so this is just an existence check, no stem-matching fallback
    needed. The "Name"/stem column does NOT necessarily match the actual
    filename (e.g. stem="..._0001" but the real file is "..._0001_V.srt"),
    so deriving the SRT filename from it would be wrong; srt_path is
    authoritative."""
    raw = (row.get("SRT_paths") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_file() else None


def row_loadable(row):
    return Path(row.get("FullName", "")).exists() and resolve_srt(row) is not None


def row_skipped(row):
    """True if this row's `Skip` column marks it as excluded from batch
    rendering (holy_csv.csv's own manually-curated column -- a video flagged
    here is never rendered by a whole-batch run, regardless of
    rendered/calibrated/offsets/etc.)."""
    return (row.get("Skip") or "").strip().lower() == "yes"


def first_loadable_index(rows, start=0):
    for i in range(start, len(rows)):
        if row_loadable(rows[i]):
            return i
    return None


def set_columns_for_vid_id(vid_id, updates, csv_path=CSV_PATH, write_lock=_csv_write_lock,
                            draft_columns=CSV_SCHEMA_COLUMNS):
    """Read-all/update-one-row/write-all: sets every key in `updates` on the
    row matching `vid_id` (the only column guaranteed unique per row --
    `stem` is NOT unique, several older bare-filename videos appear at
    multiple vid_ids from different flights/folders) and rewrites the CSV
    using exactly `draft_columns` as the schema -- never adds a column beyond
    that set. Every OTHER row is written back byte-for-byte equivalent --
    only the target row's columns in `updates` actually change."""
    vid_id = str(vid_id).strip()
    with write_lock:
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            raw_rows = list(csv.DictReader(f))

        matched = False
        for raw in raw_rows:
            if (raw.get("vid_id") or "").strip() == vid_id:
                raw.update(updates)
                matched = True

        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=draft_columns)
            w.writeheader()
            for raw in raw_rows:
                w.writerow({k: raw.get(k, "") for k in draft_columns})

        return matched


# ---------------------------------------------------------------------------
# manual_calibration side -- used by manual_calibration/server.py and
# manual_calibration/batch_render.py.
# ---------------------------------------------------------------------------

OFFSET_COLUMNS = render_core.CORRECTION_KEYS
# render_core.CORRECTION_KEYS (yaw_offset_deg, pitch_offset_deg,
# roll_offset_deg, pos_offset_east_m, pos_offset_north_m, pos_offset_up_m)
# -> the CSV's own dyaw/dpitch/droll/de/dn/du columns, same
# (yaw,pitch,roll,east,north,up) order as OFFSET_COLUMNS -- these are the
# SAME columns roma_dashboard's automated RoMa pipeline writes.
CSV_CORRECTION_COLUMNS = ("dyaw", "dpitch", "droll", "de", "dn", "du")
_OFFSET_TO_CSV_COLUMN = dict(zip(OFFSET_COLUMNS, CSV_CORRECTION_COLUMNS))
_CSV_TO_OFFSET_COLUMN = dict(zip(CSV_CORRECTION_COLUMNS, OFFSET_COLUMNS))

# holy_csv.csv's own column names -> the internal Name/FullName/SRT_paths
# convention manual_calibration uses. Every other column is kept under its
# own name -- no remapping needed since callers already read those directly.
_MANUAL_DRAFT_COLUMN_MAP = {
    "stem": "Name",
    "mp4_path": "FullName",
    "srt_path": "SRT_paths",
}


def manual_load_rows(csv_path=CSV_PATH):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    rows = []
    for raw in raw_rows:
        r = {_MANUAL_DRAFT_COLUMN_MAP.get(k, k): v for k, v in raw.items()}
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


def manual_save_row_offsets(vid_id, offsets_dict, render_status=None, csv_path=CSV_PATH):
    """Writes ONE video's manually-tuned 6-DOF offsets directly into its OWN
    row (matched by vid_id, the only unique key) in holy_csv.csv's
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
    return set_columns_for_vid_id(vid_id, updates, csv_path)


def manual_mark_rendered(vid_id, csv_path=CSV_PATH):
    """Sets `render_status` to "rendered" for the row matching `vid_id` --
    does NOT touch any other row's columns. (roma_dashboard tracks
    "rendered" in a different column -- see roma_mark_rendered.)"""
    return set_columns_for_vid_id(vid_id, {"render_status": "rendered"}, csv_path)


def manual_row_correction(row):
    """This row's saved 6-DOF correction as a TUPLE, in OFFSET_COLUMNS
    order. (roma_dashboard's own row_correction returns a differently-keyed
    dict -- see roma_row_correction.)"""
    return tuple(float(row[k]) if row.get(k) not in (None, "") else 0.0 for k in OFFSET_COLUMNS)


def manual_row_offsets_dict(row):
    return {k: (float(row[k]) if row.get(k) not in (None, "") else 0.0) for k in OFFSET_COLUMNS}


def manual_row_has_offsets(row):
    return any(row.get(k) not in (None, "") for k in OFFSET_COLUMNS)


def manual_is_row_rendered(row):
    """Check if this row's video has already been rendered."""
    return row.get("render_status", "").strip().lower() == "rendered"


# ---------------------------------------------------------------------------
# roma_dashboard side -- used by roma_dashboard/batch_roma_calibration.py.
# ---------------------------------------------------------------------------

ROMA_CORRECTION_COLUMNS = ["dyaw", "dpitch", "droll", "de", "dn", "du"]

# holy_csv.csv's own column names -> the internal names roma_dashboard
# expects (Name/FullName/SRT_paths, matching the historical convention so
# resolve_srt/row_loadable above read the same, PLUS vid_id -> SrNo, which
# manual_calibration's own column map doesn't need).
_ROMA_COLUMN_MAP = {
    "vid_id": "SrNo",
    "stem": "Name",
    "mp4_path": "FullName",
    "srt_path": "SRT_paths",
}


def roma_load_rows(csv_path=CSV_PATH):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    rows = []
    for raw in raw_rows:
        r = {}
        for src_key, val in raw.items():
            dst_key = _ROMA_COLUMN_MAP.get((src_key or "").strip(), src_key)
            r[dst_key] = (val or "").strip()
        r["FullName"] = resolve_unc_path(r.get("FullName", ""))
        r["SRT_paths"] = resolve_unc_path(r.get("SRT_paths", ""))
        rows.append(r)
    return rows


def roma_row_rendered(row):
    """True only if the `rendered` column says so -- written by
    roma_mark_rendered() ONLY after a render subprocess exits with code 0
    (see batch_roma_calibration.py's _reap_finished). Deliberately does NOT
    infer completion from the output .mp4 merely existing: cv2.VideoWriter
    writes incrementally, so a killed-mid-render process can still leave
    behind a file that "exists" but is truncated/corrupt -- this column is
    the only source of truth for "actually finished", so resuming a batch
    always re-renders anything not explicitly marked here, overwriting any
    incomplete leftover file rather than mistaking it for done."""
    return (row.get("rendered") or "").strip().lower() == "rendered"


def roma_row_calibrated(row):
    """True if this row's `calibrated` column says so (RoMa already solved a
    correction for it, successfully or via the all-zero no-sane-keyframes
    fallback -- see roma_save_calibration_result)."""
    return (row.get("calibrated") or "").strip().lower() == "calibrated"


def roma_row_correction(row):
    """This row's saved 6-DOF correction as a DICT keyed by the raw CSV
    column names, 0.0 for any blank/missing value (e.g. a row that's never
    been calibrated). (manual_calibration's own row_correction returns a
    differently-keyed tuple -- see manual_row_correction.)"""
    return {k: (float(row[k]) if row.get(k) not in (None, "") else 0.0) for k in ROMA_CORRECTION_COLUMNS}


def roma_mark_rendered(vid_id, csv_path=CSV_PATH):
    """Sets the `rendered` column to "rendered" for the row matching
    `vid_id` and clears any prior `render_status` skip note. (Different
    column than manual_mark_rendered.)"""
    return set_columns_for_vid_id(vid_id, {"rendered": "rendered", "render_status": ""}, csv_path)


def roma_mark_skipped(vid_id, reason, csv_path=CSV_PATH):
    """Sets the `render_status` column to `reason` (e.g. "aborted") for the
    row matching `vid_id` -- used when a video has no saved RoMa correction
    to render with."""
    return set_columns_for_vid_id(vid_id, {"render_status": reason}, csv_path)


def roma_save_calibration_result(vid_id, correction, active_labels, meta, csv_path=CSV_PATH):
    """Writes this video's RoMa calibration result directly into its OWN row
    (matched by vid_id, the only unique key) in holy_csv.csv
    (dyaw/dpitch/droll/de/dn/du, n_keyframes, tie_points, sane_angle_deg,
    sane_pos_m, n_ok, n_sane, calibrated, timestamp, params_active) --
    always with calibrated="calibrated". This row is only ever written here,
    in one shot, after calibrate_video() has already fully returned (success
    OR the no-sane-keyframes all-zero fallback), so there is no
    partial/in-progress state to represent; "row exists and calibrated" is
    equivalent by construction to "this video has been through
    calibrate_video() at least once". No separate results file exists any
    more -- this IS the calibration record."""
    updates = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "params_active": ",".join(active_labels), "calibrated": "calibrated", **meta}
    for k in ROMA_CORRECTION_COLUMNS:
        updates[k] = correction[k]
    return set_columns_for_vid_id(vid_id, updates, csv_path)
