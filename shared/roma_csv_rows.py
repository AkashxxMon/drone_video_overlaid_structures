"""
CSV row helpers for roma_dashboard, reading AND writing
holy_csv.csv -- the SINGLE file for the whole project now:
one row per video, carrying both the video-list metadata (paths, chainage,
town, spur line) AND its RoMa calibration result (6-DOF correction, gate
params, n_ok/n_sane, calibrated flag) in the same row. Supersedes
holy_csv.csv (video list only) and the separate
roma_calibration_results_test.csv (calibration results only) -- there is
no other results file; this module owns both reading the video list and
writing calibration/render outcomes back into it.

holy_csv.csv's schema is EXACTLY these columns:
    vid_id, Skip, stem, start_twn, end_twn, start_chg, end_chg, spur_line,
    distance_m, duration_sec, duration_hms, point_count, folder,
    mp4_path, srt_path, kml_path,
    dyaw, dpitch, droll, de, dn, du,
    n_keyframes, tie_points, sane_angle_deg, sane_pos_m, n_ok, n_sane,
    calibrated, timestamp, params_active, rendered, render_status
(timestamp/params_active/rendered/render_status are appended by this
module -- see save_calibration_result/mark_rendered/mark_skipped -- and
won't exist in the file until first written.)

All writes go through _set_columns_for_name(), a read-all/update-one-row/
write-all sequence under _csv_write_lock -- unavoidable for CSV (rows have
variable byte lengths, so there is no way to overwrite a single row
in-place on disk), but every OTHER row's data is left byte-for-byte
untouched in the process; only the target row's columns change.
"""

import csv
import threading
from datetime import datetime
from pathlib import Path

CSV_PATH = Path(__file__).parent / "holy_csv.csv"

CORRECTION_COLUMNS = ["dyaw", "dpitch", "droll", "de", "dn", "du"]

# Columns as they exist in the file today, in order, plus the ones this
# module appends on first write (calibrated/timestamp/params_active were
# already present or get added by save_calibration_result; rendered/
# render_status are new, added by mark_rendered/mark_skipped).
DRAFT_COLUMNS = ["vid_id", "Skip", "stem", "start_twn", "end_twn", "start_chg", "end_chg",
                  "spur_line", "distance_m", "duration_sec", "duration_hms",
                  "point_count", "folder", "mp4_path", "srt_path", "kml_path",
                  *CORRECTION_COLUMNS,
                  "n_keyframes", "tie_points", "sane_angle_deg", "sane_pos_m",
                  "n_ok", "n_sane", "calibrated", "timestamp", "params_active",
                  "rendered", "render_status"]

# holy_csv.csv's own column names -> the internal names the
# rest of roma_dashboard already expects (Name/FullName/SRT_paths, matching
# the historical convention so resolve_srt/row_loadable below read the
# same). Every other column (start_twn/end_twn/start_chg/end_chg/spur_line/
# dyaw/.../calibrated/rendered/render_status/etc.) is kept under its own
# name -- no remapping needed since callers already read those directly.
_COLUMN_MAP = {
    "vid_id": "SrNo",
    "stem": "Name",
    "mp4_path": "FullName",
    "srt_path": "SRT_paths",
}

# Same UNC-share -> local-mount mapping as csv_rows.py (this project's data
# originates on Windows machines; same physical shares, so same mapping).
UNC_TO_LOCAL_MOUNTS = {
    r"\\145.145.53.17\Survey_data": "/home/geoint/network_storage",
    r"\\145.145.48.150\e": "/home/geoint/network_storage_e",
}

# Guards every write to CSV_PATH (mark_rendered, mark_skipped,
# save_calibration_result) -- a read-all/update-one-row/write-all sequence,
# so concurrent callers (e.g. batch_roma_calibration.py's --skip-render
# thread-pool, several videos finishing calibration around the same time)
# never race each other's read of the "before" file state.
_csv_write_lock = threading.Lock()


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
    """holy_csv.csv's srt_path is always a direct path to the
    .srt file itself (every row ends in .srt, unlike some older CSVs which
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


def row_skipped(row):
    """True if this row's `Skip` column marks it as excluded from batch
    rendering (holy_csv.csv's own manually-curated column -- a video flagged
    here is never rendered by a whole-batch run, regardless of
    rendered/calibrated/etc.)."""
    return (row.get("Skip") or "").strip().lower() == "yes"


def row_calibrated(row):
    """True if this row's `calibrated` column says so (RoMa already solved a
    correction for it, successfully or via the all-zero no-sane-keyframes
    fallback -- see save_calibration_result)."""
    return (row.get("calibrated") or "").strip().lower() == "calibrated"


def row_correction(row):
    """This row's saved 6-DOF correction as a dict, 0.0 for any blank/missing
    value (e.g. a row that's never been calibrated)."""
    return {k: (float(row[k]) if row.get(k) not in (None, "") else 0.0) for k in CORRECTION_COLUMNS}


def _set_columns_for_vid_id(vid_id, updates, csv_path=CSV_PATH):
    """Read-all/update-one-row/write-all: sets every key in `updates` on the
    row matching `vid_id` (the vid_id column -- the only column guaranteed
    unique per row; `stem` is NOT unique, several older bare-filename videos
    like "DJI_0002" appear at multiple vid_ids from different flights/
    folders, so matching by stem would silently write the same result into
    every row sharing that stem) and rewrites the CSV, using EXACTLY
    DRAFT_COLUMNS as the schema -- never adds a column beyond that set.
    Every OTHER row is written back byte-for-byte equivalent (same values,
    from the same parsed dicts) -- only the target row's columns in
    `updates` actually change. Held under _csv_write_lock for the whole
    sequence so concurrent callers never race each other's read of the
    "before" state."""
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


def mark_rendered(vid_id, csv_path=CSV_PATH):
    """Sets the `rendered` column to "rendered" for the row matching
    `vid_id` and clears any prior `render_status` skip note."""
    return _set_columns_for_vid_id(vid_id, {"rendered": "rendered", "render_status": ""}, csv_path)


def mark_skipped(vid_id, reason, csv_path=CSV_PATH):
    """Sets the `render_status` column to `reason` (e.g. "aborted") for the
    row matching `vid_id` -- used when a video has no saved RoMa correction
    to render with."""
    return _set_columns_for_vid_id(vid_id, {"render_status": reason}, csv_path)


def save_calibration_result(vid_id, correction, active_labels, meta, csv_path=CSV_PATH):
    """Writes this video's RoMa calibration result directly into its OWN row
    (matched by vid_id, the only unique key -- see _set_columns_for_vid_id)
    in holy_csv.csv (dyaw/dpitch/droll/de/dn/du, n_keyframes,
    tie_points, sane_angle_deg, sane_pos_m, n_ok, n_sane, calibrated,
    timestamp, params_active) -- always with calibrated="calibrated". This
    row is only ever written here, in one shot, after calibrate_video() has
    already fully returned (success OR the no-sane-keyframes all-zero
    fallback), so there is no partial/in-progress state to represent; "row
    exists and calibrated" is equivalent by construction to "this video has
    been through calibrate_video() at least once". No separate results file
    exists any more -- this IS the calibration record."""
    updates = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "params_active": ",".join(active_labels), "calibrated": "calibrated", **meta}
    for k in CORRECTION_COLUMNS:
        updates[k] = correction[k]
    return _set_columns_for_vid_id(vid_id, updates, csv_path)
