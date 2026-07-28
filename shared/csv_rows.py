"""
Shared CSV row helpers for the manual_calibration/ video list -- used by both
server.py (per-row load/save from the dashboard) and batch_render.py (the
standalone batch-generation script), so the two never disagree about SRT
resolution or the offset-column schema.

Reads final_list_2000km_with_chainage.csv for paths/chainage -- its schema is
EXACTLY:
    Sr-No, stem, folder, mp4_path, srt_path, kml_path, distance_m,
    duration_sec, duration_hms, start_twn, end_twn, start_chg, end_chg,
    rendered, render_status
(rendered/render_status are appended by roma_csv_rows.py's mark_rendered/
mark_skipped -- this module never writes them). Shared with
roma_dashboard/roma_csv_rows.py -- other scripts must never see extra
columns show up in it. Unlike the old final_list_draft.csv, there is no
single town/starting_chainage/ending_chainage column -- start/end town and
start/end chainage are each their own pair of columns (start_twn/end_twn,
start_chg/end_chg), kept under those names rather than merged into one.

The 6-DOF offset + path_flipped/render_status columns manual_calibration
reads and writes back live in a SEPARATE sidecar file, OFFSETS_CSV_PATH,
keyed by the same stem/Name -- joined in at load_rows() time, split back out
at save_rows() time, so final_list_2000km_with_chainage.csv itself is never
touched by any of manual_calibration's own bookkeeping.

READ-THROUGH FALLBACK: for any video the sidecar has no offsets for,
load_rows() additionally checks ROMA_RESULTS_CSV_PATH (the RoMa-automated
pipeline's results file) and fills in its saved 6-DOF correction if that
video was calibrated there instead -- so a video already handled by
roma_dashboard shows up pre-filled here too, purely for display/
starting-point convenience. This is READ-ONLY: save_rows() still writes only
to the sidecar, never to ROMA_RESULTS_CSV_PATH, so the two tools' results
stay in their own files of record; only the display-time merge is shared.
"""

import csv
from pathlib import Path

import render_core

CSV_PATH = Path(__file__).parent / "final_list_2000km_with_chainage.csv"
OFFSETS_CSV_PATH = Path(__file__).parent / "manual_calibration_offsets.csv"
ROMA_RESULTS_CSV_PATH = Path(__file__).parent.parent / "roma_dashboard" / "roma_calibration_results_test.csv"

OFFSET_COLUMNS = render_core.CORRECTION_KEYS
OFFSETS_FIELDNAMES = ["Name", *OFFSET_COLUMNS, "path_flipped", "render_status"]
# roma_calibration_results_test.csv's own 6-DOF column names, same
# (yaw,pitch,roll,east,north,up) order as OFFSET_COLUMNS.
ROMA_RESULT_CORRECTION_COLUMNS = ('dyaw', 'dpitch', 'droll', 'de', 'dn', 'du')

# final_list_2000km_with_chainage.csv's own column names -> the internal
# Name/FullName/SRT_paths convention every function below (and
# manual_calibration/) uses. start_twn/end_twn/start_chg/end_chg are kept
# under their own names -- no single Town/starting_chainage/ending_chainage
# column exists in this schema.
_DRAFT_COLUMN_MAP = {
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
DRAFT_COLUMNS = ["Sr-No", "stem", "folder", "mp4_path", "srt_path", "kml_path",
                  "distance_m", "duration_sec", "duration_hms",
                  "start_twn", "end_twn", "start_chg", "end_chg",
                  "rendered", "render_status"]

# The CSV stores Windows UNC paths (this project's data originates on Windows
# machines); on Linux the same share is reached through a local CIFS mount.
# Map known UNC server+share prefixes to their local mount point so every
# Path(...).exists() check downstream keeps working unmodified.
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


def _load_offsets():
    """{Name -> offsets-row dict}, or {} if the sidecar doesn't exist yet
    (e.g. before anything has ever been saved through manual_calibration)."""
    if not OFFSETS_CSV_PATH.exists():
        return {}
    with open(OFFSETS_CSV_PATH, encoding="utf-8-sig", newline="") as f:
        return {r["Name"]: r for r in csv.DictReader(f) if r.get("Name")}


def _load_roma_results():
    """{Name -> roma_calibration_results_test.csv row dict}, or {} if that file
    doesn't exist yet -- read-only fallback source, see module docstring."""
    if not ROMA_RESULTS_CSV_PATH.exists():
        return {}
    with open(ROMA_RESULTS_CSV_PATH, encoding="utf-8-sig", newline="") as f:
        return {r["Name"]: r for r in csv.DictReader(f) if r.get("Name")}


def load_rows(csv_path=CSV_PATH):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    offsets_by_name = _load_offsets()
    roma_results_by_name = _load_roma_results()

    rows = []
    for raw in raw_rows:
        r = {_DRAFT_COLUMN_MAP.get(k, k): v for k, v in raw.items()}
        offsets_row = offsets_by_name.get(r.get("Name", ""), {})
        if offsets_row:
            for k in OFFSET_COLUMNS:
                r[k] = offsets_row.get(k, "")
        else:
            # Sidecar has nothing for this video -- fall back to
            # roma_calibration_results_test.csv's saved correction, if any (see
            # module docstring: read-only, display/starting-point only).
            roma_row = roma_results_by_name.get(r.get("Name", ""), {})
            for offset_k, roma_k in zip(OFFSET_COLUMNS, ROMA_RESULT_CORRECTION_COLUMNS):
                r[offset_k] = roma_row.get(roma_k, "")
        r["path_flipped"] = offsets_row.get("path_flipped", "")
        r["render_status"] = offsets_row.get("render_status", "")
        r["FullName"] = resolve_unc_path(r.get("FullName", ""))
        r["SRT_paths"] = resolve_unc_path(r.get("SRT_paths", ""))
        rows.append(r)
    return rows


def save_rows(rows, csv_path=CSV_PATH):
    """Writes the offset/path_flipped/render_status columns to
    OFFSETS_CSV_PATH (the sidecar) ONLY -- csv_path/CSV_PATH
    (final_list_2000km_with_chainage.csv) is never written by this module;
    it's read-only shared infrastructure. `csv_path` param is accepted for
    backwards compatibility with existing callers but is otherwise unused."""
    with open(OFFSETS_CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OFFSETS_FIELDNAMES)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in OFFSETS_FIELDNAMES})


def resolve_srt(row):
    """final_list_2000km_with_chainage.csv's srt_path is always a direct path
    to the .srt file itself (verified: every row ends in .srt, unlike the old
    CSV which sometimes pointed at a folder) -- so this is just an existence
    check, no stem-matching fallback needed. Note the "Name"/stem column here
    does NOT match the actual filename (e.g. stem="..._0001" but the real
    file is "..._0001_V.srt"), so deriving the SRT filename from it would be
    wrong; srt_path is authoritative."""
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


def first_loadable_index(rows, start=0):
    for i in range(start, len(rows)):
        if row_loadable(rows[i]):
            return i
    return None
