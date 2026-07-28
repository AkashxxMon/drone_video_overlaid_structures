"""
RoMa calibration parameter-tuning dashboard -- separate from the main
dashboard (server.py, port 5099). Lets you tune:
  - which of the 6 correction parameters (yaw/pitch/roll/east/north/up) count
  - tie-points per keyframe (top-K by RoMa certainty)
  - number of keyframes (>=3, distributed from frame 500 to the end)
  - the sanity-gate thresholds (angle/position) that reject degenerate solves
and see the aggregate correction update live -- toggling parameters/gates
recomputes instantly client-side from already-fetched keyframe data; changing
tie-points/keyframe-count requires clicking Run (RoMa itself has to redo
work).

Run:  py server.py   ->  http://127.0.0.1:5097
"""

import csv
import sys
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

APP_DIR = Path(__file__).parent
PARENT_DIR = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(PARENT_DIR / "shared"))

import calibration as cal  # noqa: E402
import roma_csv_rows as csv_rows  # noqa: E402
import render_core as rc  # noqa: E402

app = Flask(__name__, static_folder=str(APP_DIR / "static"), static_url_path="")

CORRECTION_LABELS = ('dyaw', 'dpitch', 'droll', 'de', 'dn', 'du')
RESULTS_CSV = APP_DIR / "roma_calibration_results_test.csv"
RESULTS_FIELDS = ["Name", "timestamp", *CORRECTION_LABELS, "params_active",
                  "n_keyframes", "tie_points", "sane_angle_deg", "sane_pos_m", "n_ok", "n_sane"]
RENDERED_DIR = PARENT_DIR / "batch_render"

STATE_LOCK = threading.Lock()
STATE = {
    'status': 'idle',  # idle | running | done | error | stopped
    'row_idx': None,
    'video_name': None,
    'total_keyframes': 0,
    'current': 0,
    'keyframes': [],
    'error': None,
    'log_tail': [],
}
STOP_EVENT = threading.Event()
RUN_THREAD = None


def _log(msg):
    print(msg, flush=True)
    with STATE_LOCK:
        STATE['log_tail'].append(str(msg))
        if len(STATE['log_tail']) > 200:
            del STATE['log_tail'][:50]


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/rows")
def api_rows():
    rows = csv_rows.load_rows()
    out = []
    for i, row in enumerate(rows):
        out.append({
            "index": i,
            "name": row.get("Name", ""),
            "video_exists": Path(row.get("FullName", "")).exists(),
            "srt_found": csv_rows.resolve_srt(row) is not None,
        })
    return jsonify(out)


@app.post("/api/run")
def api_run():
    global RUN_THREAD
    body = request.get_json(silent=True) or {}
    row_idx = body.get('row_idx')
    n_keyframes = max(3, int(body.get('n_keyframes', 20)))
    tie_points = max(1, int(body.get('tie_points', 2000)))

    with STATE_LOCK:
        if STATE['status'] == 'running':
            return jsonify({"error": "a calibration run is already in progress"}), 409

    rows = csv_rows.load_rows()
    if row_idx is None or not (0 <= row_idx < len(rows)):
        return jsonify({"error": f"no such row: {row_idx}"}), 404
    row = rows[row_idx]
    video_path = Path(row.get("FullName", ""))
    if not video_path.exists():
        return jsonify({"error": f"video not found: {video_path}"}), 404
    srt_path = csv_rows.resolve_srt(row)
    if srt_path is None:
        return jsonify({"error": "no SRT found for this row"}), 404

    STOP_EVENT.clear()
    with STATE_LOCK:
        STATE.update({'status': 'starting', 'row_idx': row_idx, 'video_name': row.get('Name', ''),
                      'total_keyframes': 0, 'current': 0, 'keyframes': [], 'error': None, 'log_tail': []})

    RUN_THREAD = threading.Thread(
        target=cal.run_calibration,
        args=(video_path, srt_path, row_idx, n_keyframes, tie_points, STATE, STATE_LOCK, STOP_EVENT, _log),
        daemon=True)
    RUN_THREAD.start()
    return jsonify({"started": True})


@app.post("/api/stop")
def api_stop():
    STOP_EVENT.set()
    return jsonify({"stopping": True})


@app.get("/api/status")
def api_status():
    with STATE_LOCK:
        return jsonify({**STATE, 'log_tail': STATE['log_tail'][-30:]})


@app.get("/api/keyframe_image/<int:row_idx>/<int:frame>/<name>")
def api_keyframe_image(row_idx, frame, name):
    if name not in ('real.jpg', 'synth.jpg', 'matches.jpg'):
        return jsonify({"error": "invalid image name"}), 400
    path = cal.RUNS_DIR / str(row_idx) / f"keyframe_{frame}" / name
    if not path.exists():
        return jsonify({"error": "not found"}), 404
    return send_from_directory(path.parent, path.name)


# ---- save calibration result to CSV ----------------------------------------

@app.post("/api/save_result")
def api_save_result():
    body = request.get_json(silent=True) or {}
    name = body.get('name')
    correction = body.get('correction') or {}
    if not name:
        return jsonify({"error": "missing video name"}), 400

    rows = []
    if RESULTS_CSV.exists():
        with open(RESULTS_CSV, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
    rows = [r for r in rows if r.get('Name') != name]  # replace any prior entry for this video

    toggles = body.get('toggles') or {}
    params_active = ",".join(k for k in CORRECTION_LABELS if toggles.get(k, True))
    row = {"Name": name, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "params_active": params_active,
           "n_keyframes": body.get('n_keyframes'), "tie_points": body.get('tie_points'),
           "sane_angle_deg": body.get('sane_angle_deg'), "sane_pos_m": body.get('sane_pos_m'),
           "n_ok": body.get('n_ok'), "n_sane": body.get('n_sane')}
    for k in CORRECTION_LABELS:
        row[k] = correction.get(k, 0.0)
    rows.append(row)

    with open(RESULTS_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return jsonify({"saved": True, "path": str(RESULTS_CSV)})


# ---- render via render_core, using the current live correction -------------

RENDER_LOCK = threading.Lock()
RENDER_STATE = {'status': 'idle', 'output_path': None, 'error': None, 'log_tail': []}


def _render_log(msg):
    print(msg, flush=True)
    with RENDER_LOCK:
        RENDER_STATE['log_tail'].append(str(msg))
        if len(RENDER_STATE['log_tail']) > 300:
            del RENDER_STATE['log_tail'][:100]


def _run_render(video_path, srt_path, output_path, correction):
    try:
        with RENDER_LOCK:
            RENDER_STATE.update({'status': 'running', 'output_path': None, 'error': None, 'log_tail': []})
        rc.render_video(str(video_path), str(srt_path), str(output_path), correction=correction, log=_render_log)
        with RENDER_LOCK:
            RENDER_STATE['status'] = 'done'
            RENDER_STATE['output_path'] = str(output_path)
    except Exception as e:
        with RENDER_LOCK:
            RENDER_STATE['status'] = 'error'
            RENDER_STATE['error'] = str(e)


@app.post("/api/render")
def api_render():
    body = request.get_json(silent=True) or {}
    row_idx = body.get('row_idx')
    correction_dict = body.get('correction') or {}

    with RENDER_LOCK:
        if RENDER_STATE['status'] == 'running':
            return jsonify({"error": "a render is already in progress"}), 409

    rows = csv_rows.load_rows()
    if row_idx is None or not (0 <= row_idx < len(rows)):
        return jsonify({"error": f"no such row: {row_idx}"}), 404
    row = rows[row_idx]
    video_path = Path(row.get("FullName", ""))
    srt_path = csv_rows.resolve_srt(row)
    if not video_path.exists() or srt_path is None:
        return jsonify({"error": "video/SRT not reachable for this row"}), 404

    correction = tuple(float(correction_dict.get(k, 0.0)) for k in CORRECTION_LABELS)
    RENDERED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RENDERED_DIR / f"{Path(row['Name']).stem}_roma_calibrated.mp4"

    threading.Thread(target=_run_render, args=(video_path, srt_path, output_path, correction), daemon=True).start()
    return jsonify({"started": True})


@app.get("/api/render_status")
def api_render_status():
    with RENDER_LOCK:
        return jsonify({**RENDER_STATE, 'log_tail': RENDER_STATE['log_tail'][-30:]})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5097, debug=False)
