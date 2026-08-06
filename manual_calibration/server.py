"""
Video-list calibration dashboard -- local Flask backend.

Serves the single-page frontend, exact video frames (server-decoded JPEG,
frame-accurate unlike HTML5 seeking) with the live overlay preview burned in,
the geojson layers + SRT track for the Leaflet reference map, and the
per-video 6-DOF offset workflow driven by the CSV video list (csv_schema.py):
load a row -> tune yaw/pitch/roll/east/north/up by eye against the live
preview -> Save (persists the row's offsets to the CSV and advances to the
next loadable row) -> once the whole list is done, Generate renders every
row's video in one batch (batch_render.py), using each row's saved offsets.

Everything here is self-contained to this folder (render_core.py replaces
what used to be an import of the external overlay_chainage_on_video_copy.py
script) except the CSV/geojson/video/SRT DATA paths themselves, which
necessarily live elsewhere on disk.

Run:  py server.py   ->  http://127.0.0.1:5100
"""

import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
from flask import Flask, jsonify, request, send_from_directory, Response

APP_DIR = Path(__file__).parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(APP_DIR.parent / "shared"))

import csv_schema  # noqa: E402
import preview  # noqa: E402
import render_core as rc  # noqa: E402

app = Flask(__name__, static_folder=str(APP_DIR / "static"), static_url_path="")


def _bgr_to_hex(bgr_str):
    b, g, r = (int(x) for x in bgr_str.split(","))
    return f"#{r:02x}{g:02x}{b:02x}"


MAP_LAYERS = [
    {"name": "DFC Corridor (all sections)", "path": rc.MASTER_LINES_PATH,
     "color": _bgr_to_hex(rc.MASTER_LINE_COLOR_BGR_STR)},
    {"name": "Bridges / Structures", "path": rc.BRIDGES_LINES_PATH,
     "color": _bgr_to_hex(rc.BRIDGES_LINE_COLOR_BGR_STR)},
    {"name": "Bridge labels", "path": rc.BRIDGES_POINTS_PATH, "color": "#ffcc00"},
    {"name": "EHT Crossings", "path": rc.EHT_CROSSINGS_PATH,
     "color": _bgr_to_hex(rc.EHT_CROSSINGS_LINE_COLOR_BGR_STR)},
    {"name": "Chainage/structure labels (master)", "path": rc.MASTER_POINTS_PATH, "color": "#ffcc00"},
]


# ---- mutable "currently loaded video" state --------------------------------

class VideoState:
    """Holds everything tied to whichever CSV row's video is currently
    loaded. All access goes through `lock`."""

    def __init__(self):
        self.lock = threading.Lock()
        self.row_index = None
        self.video_path = None
        self.srt_path = None
        self.records = None
        self.cap = None
        self.fps = None
        self.width = None
        self.height = None
        self.total_frames = None

    def load(self, row_index: int, video_path: Path, srt_path: Path):
        records = rc.parse_srt(str(srt_path))
        if not records:
            raise RuntimeError(f"no parseable telemetry in {srt_path}")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"could not open video {video_path}")
        with self.lock:
            if self.cap is not None:
                self.cap.release()
            self.row_index = row_index
            self.video_path = video_path
            self.srt_path = srt_path
            self.records = records
            self.cap = cap
            self.fps = cap.get(cv2.CAP_PROP_FPS)
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"  loaded row {row_index} {video_path.name}: {self.width}x{self.height} "
              f"@ {self.fps:.2f}fps, {self.total_frames} frames; {len(records)} SRT records ({srt_path.name})")

    def read_frame(self, n):
        with self.lock:
            n = max(0, min(n, self.total_frames - 1))
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, frame = self.cap.read()
        return frame if ok else None

    def config(self):
        frames = sorted(self.records)
        mid = self.records[frames[len(frames) // 2]]
        return {
            "row_index": self.row_index,
            "video_name": self.video_path.name,
            "video_path": str(self.video_path),
            "fps": self.fps, "width": self.width, "height": self.height,
            "total_frames": self.total_frames,
            "center": [mid["lat"], mid["lon"]],
            "layers": [{"name": l["name"], "color": l["color"]} for l in MAP_LAYERS],
        }


VS = VideoState()

# ---- generation state ------------------------------------------------------
GEN = {"proc": None, "log": [], "output": None, "started_at": None}
GEN_LOCK = threading.Lock()


def _load_row(idx):
    """Loads CSV row `idx` into VS. Raises RuntimeError with a clear message
    if the row's video or SRT can't be resolved."""
    rows = csv_schema.manual_load_rows()
    if not (0 <= idx < len(rows)):
        raise RuntimeError(f"no such row: {idx}")
    row = rows[idx]
    video_path = Path(row.get("FullName", ""))
    if not video_path.exists():
        raise RuntimeError(f"video not found: {video_path}")
    srt_path = csv_schema.resolve_srt(row)
    if srt_path is None:
        raise RuntimeError(f"no .SRT found in: {row.get('SRT_paths') or '(empty)'}")
    VS.load(idx, video_path, srt_path)
    return row


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/config")
def api_config():
    if VS.records is None:
        return jsonify({"error": "no video loaded"}), 404
    return jsonify(VS.config())


@app.get("/api/rows")
def api_rows():
    rows = csv_schema.manual_load_rows()
    out = []
    for i, row in enumerate(rows):
        out.append({
            "index": i,
            "vid_id": row.get("vid_id", ""),
            "name": row.get("Name", ""),
            "video_exists": Path(row.get("FullName", "")).exists(),
            "srt_found": csv_schema.resolve_srt(row) is not None,
            "has_offsets": csv_schema.manual_row_has_offsets(row),
            "offsets": csv_schema.manual_row_offsets_dict(row),
        })
    return jsonify(out)


@app.post("/api/rows/<int:idx>/load")
def api_rows_load(idx):
    try:
        row = _load_row(idx)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 404
    return jsonify({**VS.config(), "calibration": csv_schema.manual_row_offsets_dict(row)})


@app.post("/api/rows/<int:idx>/save")
def api_rows_save(idx):
    rows = csv_schema.manual_load_rows()
    if not (0 <= idx < len(rows)):
        return jsonify({"error": f"no such row: {idx}"}), 404
    calib_vals = (request.get_json(silent=True) or {}).get("calibration", {})
    offsets = {k: float(calib_vals.get(k, 0.0) or 0.0) for k in csv_schema.OFFSET_COLUMNS}
    # Writes ONLY this one row's dyaw/dpitch/droll/de/dn/du + calibrated
    # columns in holy_csv.csv -- not the whole rows list.
    # Matched by vid_id, the only column guaranteed unique per row --
    # `Name`/stem is NOT unique (several older bare-filename videos like
    # "DJI_0002" appear at multiple vid_ids from different flights).
    csv_schema.manual_save_row_offsets(rows[idx]["vid_id"], offsets)
    next_index = csv_schema.first_loadable_index(rows, start=idx + 1)
    return jsonify({"saved": True, "next_index": next_index})


def _correction_tuple(calib_vals):
    return tuple(float(calib_vals.get(k, 0.0) or 0.0) for k in rc.CORRECTION_KEYS)


@app.get("/api/preview/<int:n>")
def api_preview(n):
    """Frame N with the geojson overlay burned in at the given offsets --
    same projection code the final video uses (see preview.py), so this is a
    live, WYSIWYG look at what those offsets will actually produce."""
    frame = VS.read_frame(n)
    if frame is None:
        return jsonify({"error": f"could not read frame {n}"}), 404
    correction = _correction_tuple(request.args)
    rec = rc.apply_correction(rc.srt_lookup(VS.records, n), correction)
    overlaid = preview.render_frame(frame, rec, VS.width, VS.height)
    ok, buf = cv2.imencode(".jpg", overlaid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(buf.tobytes(), mimetype="image/jpeg")


@app.get("/api/srt/<int:frame>")
def api_srt(frame):
    """Telemetry for a 0-based video frame (same +1 convention as the render) --
    also what the reference map uses to sync its position marker per frame."""
    records = VS.records
    key = frame + 1
    rec = records.get(key) or records[min(records, key=lambda k: abs(k - key))]
    return jsonify(rec)


@app.get("/api/track")
def api_track():
    """Decimated SRT flight track for the map."""
    records = VS.records
    frames = sorted(records)
    step = max(1, len(frames) // 800)
    pts = [[records[f]["lat"], records[f]["lon"]] for f in frames[::step]]
    return jsonify(pts)


@app.get("/api/layer/<int:idx>")
def api_layer(idx):
    if not (0 <= idx < len(MAP_LAYERS)):
        return jsonify({"error": "no such layer"}), 404
    path = Path(MAP_LAYERS[idx]["path"])
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    # crop to the flight area (+2km pad) so the browser doesn't choke on
    # corridor-wide masters
    records = VS.records
    frames = sorted(records)
    lats = [records[f]["lat"] for f in frames]
    lons = [records[f]["lon"] for f in frames]
    pad_lat = 2000.0 / 111320.0
    pad_lon = 2000.0 / (111320.0 * math.cos(math.radians(sum(lats) / len(lats))))
    lat_min, lat_max = min(lats) - pad_lat, max(lats) + pad_lat
    lon_min, lon_max = min(lons) - pad_lon, max(lons) + pad_lon

    def keep(feat):
        def pts(c):
            if isinstance(c[0], (int, float)):
                yield c
            else:
                for cc in c:
                    yield from pts(cc)
        coords = (feat.get("geometry") or {}).get("coordinates")
        if not coords:
            return False
        return any(lon_min <= p[0] <= lon_max and lat_min <= p[1] <= lat_max for p in pts(coords))

    data["features"] = [f for f in data.get("features", []) if keep(f)]
    return jsonify(data)


@app.post("/api/generate_frame")
def api_generate_frame():
    """Renders + saves just ONE frame with the overlay burned in (same code
    path as /api/preview), for a quick full-quality check without waiting on
    a full video encode. Saves to local overlaid_output directory."""
    body = request.get_json(silent=True) or {}
    n = int(body.get("frame", 0))
    frame = VS.read_frame(n)
    if frame is None:
        return jsonify({"error": f"could not read frame {n}"}), 404
    correction = _correction_tuple(body.get("calibration", {}))
    rec = rc.apply_correction(rc.srt_lookup(VS.records, n), correction)
    overlaid = preview.render_frame(frame, rec, VS.width, VS.height)
    out_dir = rc.OUTPUT_BASE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{VS.video_path.stem}_frame{n}_preview.jpg"
    cv2.imwrite(str(out_path), overlaid, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return jsonify({"output": str(out_path)})


@app.post("/api/generate")
def api_generate():
    """Batch-renders CSV rows using each row's saved offsets -- see
    batch_render.py. Renders every row by default; pass a JSON body of
    {"vid_ids": [...]} to render only those rows instead."""
    body = request.get_json(silent=True) or {}
    vid_ids = [str(v) for v in (body.get("vid_ids") or [])]
    with GEN_LOCK:
        if GEN["proc"] is not None and GEN["proc"].poll() is None:
            return jsonify({"error": "a generation is already running"}), 409
        cmd = [sys.executable, str(APP_DIR / "batch_render.py")]
        if vid_ids:
            cmd += ["--vid-ids", ",".join(vid_ids)]
        GEN["log"] = [" ".join(cmd)]
        GEN["output"] = None
        GEN["started_at"] = time.time()
        GEN["proc"] = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=str(APP_DIR))

        def pump(proc):
            for line in proc.stdout:
                GEN["log"].append(line.rstrip())
                if len(GEN["log"]) > 400:
                    del GEN["log"][:100]
        threading.Thread(target=pump, args=(GEN["proc"],), daemon=True).start()
    return jsonify({"started": True})


@app.get("/api/generate/status")
def api_generate_status():
    proc = GEN["proc"]
    running = proc is not None and proc.poll() is None
    return jsonify({
        "running": running,
        "returncode": None if proc is None else proc.poll(),
        "elapsed_s": None if GEN["started_at"] is None else round(time.time() - GEN["started_at"]),
        "log_tail": GEN["log"][-15:],
    })


if __name__ == "__main__":
    print("Loading video list from CSV...")
    _rows = csv_schema.manual_load_rows()
    _start = csv_schema.first_loadable_index(_rows)
    if _start is None:
        print(f"  WARNING: no row in {csv_schema.CSV_PATH} has both a video and a resolvable SRT -- "
              f"nothing loaded. Fix the CSV, then reload the dashboard.")
    else:
        _load_row(_start)
    app.run(host="127.0.0.1", port=5100, debug=False)
