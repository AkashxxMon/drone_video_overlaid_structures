# Drone Video Calibration Pipeline — Technical Documentation

This document is a deep technical reference for the whole `drone_calibraiton_dashboard`
project: what each module does, the exact function/route/CLI surface, the algorithms
underneath, and how the pieces fit together. For a quick orientation and setup
instructions, see [`README.md`](README.md) — this document goes further and also
calls out places where the code has drifted from the README.

## 1. What this project does

The corridor survey team flies a drone along a rail freight corridor (Dedicated
Freight Corridor, Dankuni–Andal / Amaravati–Nagpur / Kharagpur–Dankuni sections) and
records video + DJI SRT telemetry (GPS position, altitude, and — on most drones —
gimbal yaw/pitch/roll per frame). The goal is to burn a georeferenced overlay onto
each video: the corridor centerline, right-of-way (ROW) boundary, bridges, high
tension (EHT) line crossings, district boundaries/names, and a live chainage
(distance-along-corridor) readout, all correctly projected into the frame using a
pinhole camera model driven by the drone's claimed pose.

The catch: the drone's *claimed* pose (from GPS + gimbal telemetry) is not accurate
enough on its own — small yaw/pitch/roll/position errors cause the overlay to
visibly drift off the real track/bridges. So every video needs a one-time **6-DOF
pose correction** — `(yaw, pitch, roll, east, north, up)` — applied uniformly to all
of its telemetry before rendering. This project is two independent ways to find that
correction, sharing one rendering engine and one CSV:

- **`manual_calibration/`** — a human drags sliders against a live preview until the
  overlay lines up, then saves the offset.
- **`roma_dashboard/`** — automatically *derives* the same 6 numbers per video using
  RoMa (a dense deep-learning image matcher), by matching the real frame against a
  synthetic view rendered from a Google satellite tile and the drone's claimed pose,
  then solving for the pose correction via PnP.

Both write into the same `shared/holy_csv.csv` and both render final output through
the same `shared/render_core.render_video()`.

```
                    ┌─────────────────────┐
                    │   shared/render_core │◄──────────────┐
                    │  (camera model, SRT  │                │
                    │  parsing, GeoJSON,   │                │
                    │  DEM, render_video)  │                │
                    └──────────┬───────────┘                │
                               │                             │
        ┌──────────────────────┴───────────────┐             │
        │                                      │             │
┌───────▼────────┐                    ┌────────▼──────────┐  │
│ manual_          │                    │ roma_dashboard/    │  │
│ calibration/     │                    │ (RoMa automated    │  │
│ (human-tuned     │                    │  calibration)      │  │
│  offset, Flask   │                    │                    │  │
│  UI port 5100)   │                    │  calibration.py    │──┘
└───────┬──────────┘                    │  ortho_tiles.py     │
        │                                │  synth_render.py    │
        │      writes/reads              │  pose_solve.py       │
        └──────────────┐  ┌──────────────┤  render_averaged_    │
                        ▼  ▼              │  calibration.py       │
                shared/holy_csv.csv        │  batch_roma_          │
              (one row per video,          │  calibration.py        │
               dyaw/dpitch/droll/de/dn/du) │  render_one.py           │
                                            └──────────────────────────┘
```

---

## 2. `shared/` — the engine both dashboards depend on

### 2.1 `shared/render_core.py` — camera model, SRT parsing, GeoJSON, DEM, rendering

The single largest file in the project (~1750 lines). It has **no CLI** — it's a
pure library imported by everything else. It was ported from a standalone
`overlay_chainage_on_video_copy.py` script so this dashboard has no import
dependency outside the folder.

**Two rendering entry points:**
- `render_video(video_path, srt_path, output_path, correction=(0,0,0,0,0,0), correction_by_frame=None, output_height=1080, use_dem=USE_DEM, max_duration_s=None, chainage_text="", title_lines=None, log=print)` —
  the full DEM-draped batch renderer. Used by `manual_calibration/batch_render.py`,
  `manual_calibration/make_intro_video.py`, `roma_dashboard/render_averaged_calibration.py`,
  `roma_dashboard/render_one.py`.
- `apply_correction(rec, correction)` + `srt_lookup(records, frame, srt_offset_frames=0)` +
  `CORRECTION_KEYS` — the fast flat-plane path used by `manual_calibration/preview.py`
  for the live, on-every-slider-move preview (no DEM lookups, no video writer).

#### SRT telemetry parsing

- `parse_srt(srt_path) -> {frame_num: {...}}` — regex-parses DJI SRT subtitle blocks.
  Two patterns: the full one captures `focal_len, dzoom_ratio, latitude, longitude,
  rel_alt, abs_alt, gb_yaw, gb_pitch, gb_roll`; a fallback (`SRT_PATTERN_NO_ORIENTATION`)
  handles consumer drones (Mavic 2 Pro / Air 2S) whose SRT omits gimbal orientation —
  `has_orientation(records)` checks for this and the whole pipeline branches on it
  (see §2.1.6).
- `smooth_srt_records(records, window=SMOOTH_WINDOW=15)` — box-filter moving average
  over ~0.5s to remove GPS/gimbal quantization jitter. Yaw is unwrapped
  (`np.unwrap(np.radians(...))`) before averaging so it doesn't glitch across the
  ±180° boundary.
- `apply_correction(rec, correction)` — applies one 6-tuple `(dyaw, dpitch, droll, de,
  dn, du)` to a single telemetry record using an **equirectangular approximation**:
  `lat += dn/111320.0`, `lon += de/(111320.0*cos(radians(lat)))`, `abs_alt += du`,
  `rel_alt += du` (ground datum offset is preserved). The same formula is duplicated
  inline inside `render_video`'s bulk-correction step — not calling this function
  directly, but functionally identical.

#### Camera / projection math

- Camera basis: `camera_basis(yaw_deg, pitch_deg, roll_deg) -> (D, U, R)` — forward/up/
  right unit vectors in a local ENU (East-North-Up) world frame; yaw rotates about
  vertical, pitch tilts forward/up, roll rotates right/up around the forward axis
  (Rodrigues-style).
- `enu_offset(lat0, lon0, lat, lon)` — flat-earth ENU offset, same 111320 m/deg
  approximation used everywhere in this codebase (never a proper geodesic/UTM
  projection — acceptable at corridor scale, ~kilometers).
- Pinhole intrinsics: `fx = fy = img_w * (focal_len * dzoom_ratio) / SENSOR_WIDTH_MM
  (=36.0mm, assumed full-frame-equivalent)`; principal point at image center.
- `project_point(...)` — single-point projection, no near-plane clipping (returns
  `None` if behind camera).
- `project_segment(cam, P1, P2)` — scalar single-segment projection **with** proper
  near-plane clipping (`NEAR_PLANE_M=1.0`): linearly interpolates the clip point if
  one endpoint is behind the near plane, so long lines passing near/behind the drone
  still draw their visible remainder.
- `project_segments_batch(cam, P1, P2)` — the vectorized (NumPy, N-at-once) version
  of the above; this is the actual per-frame hot path since segment counts run into
  the thousands.
- `haversine(lat1, lon1, lat2, lon2)` — great-circle distance (R=6371000m), used for
  all real-world distance filtering/culling.

#### GeoJSON corridor geometry

`load_geometry_sources()` is the central loader, combining **6 geojson files** from
`shared/geojsons/`:

| Source | Rendered as |
|---|---|
| `Bridges_corrected_lines/points.geojson` | Orange lines; 3-line labels (chainage / description / type+dimensions) |
| `DFCC_EHT_Crossings_merged_edit.geojson` | Cyan lines; tower-glyph markers; 2-line "HT WIRE CROSSING (xx KV)" labels |
| `DFCC_master_all_sections_Lines.geojson` | Red (centerline/tick) or magenta (ROW) per `feature_type` |
| `DFCC_master_all_sections_Points.geojson` | Filtered to `feature_type in ('chg','structures')`; single-line labels |
| `dist_dfcc.geojson` | Yellow, **dashed** (15m on/15m off, walked along true geographic perimeter, not screen space) district boundary outlines, no labels |
| `dst_names.geojson` | Black outline + separately-filled semi-transparent white glyph polygons (district name letterforms, holes punched via even-odd `cv2.fillPoly`) |

`shared/geojsons/state_dfcc.geojson` and the entire `shared/exported_geojson/`
directory (QGIS-exported boundary/structure layers with `.qml` style sidecars) are
**not referenced anywhere in the active code** — they look like legacy/alternate
exports that were superseded by the master geojsons above.

Distance filtering: only segments within `MAX_DISTANCE_M=2000m` of the drone are
drawn; only point labels within `LABEL_MAX_DISTANCE_M=700m` are drawn.

Label formatting (`split_label_lines`) has three modes: multi-line bridge labels
(chainage / description / type, split on `BRIDGE_TYPE_KEYWORDS =
('RCC','PSC','Composite','OWG','OCW','ROR')`), single-line master points, and an
`"eht"` mode that extracts a kV value via regex. Label placement avoids overlap by
stacking boxes downward (`draw_label`'s `placed` list) and picks left/right side of
the anchor via `label_point_side` (point-to-segment side test against the nearest
visible red/bridge line), cached per label on first visible frame.

#### DEM (terrain) draping

- `fetch_dem_elevations(coords, cache_path=DEM_CACHE_PATH, api_url=DEM_API_URL)` —
  looks up elevation from `shared/dem_cache.json` (keyed at 4-decimal-degree
  precision, ~11m grid), fetches only the missing keys from OpenTopoData's free
  SRTM30m API (100 points/request, rate-limited to one request per `1.1s`
  process-wide), writes the merged cache back atomically.
- `USE_DEM` (module constant, currently `True`) is the master switch `render_video`
  defaults to. On any DEM-fetch exception, silently falls back to a flat plane at
  `abs_alt - rel_alt`.
- **Datum alignment**: DJI `abs_alt` and SRTM elevation use different vertical
  datums that can disagree by tens of meters. `render_video` computes
  `datum_shift = takeoff_elev - elev_at_frame1_position` once per video and applies
  it to every DEM lookup, so the two agree exactly at frame 1.
- `manual_calibration`'s README explicitly notes DEM draping is currently off for
  batch rendering (`USE_DEM` toggle) — see §3.

#### Intro title card

`build_intro_overlay(width, height, chainage_text, date_text, title_lines)` builds a
semi-transparent (50% black) full-frame RGBA card: Aarvee logo top-left, DFCCIL logo
top-right (from `shared/assets/`), a centered 3-line title + optional chainage
range, and a date line. `composite_intro` alpha-blends it over the first
`INTRO_SECONDS=4.0` seconds of every render. This used to be a separate manual step
(`manual_calibration/make_intro_video.py`'s original purpose) but is now built
directly into `render_video()` — that script is now just a quick single-video
runner with no intro-card logic of its own left in it.

#### `render_position_only` (no-gimbal fallback)

When `has_orientation(records)` is `False` (consumer drones without gimbal
telemetry), `render_video` delegates entirely to `render_position_only`, which draws
*only* the telemetry HUD, a "position only" disclaimer, and the intro card — no
chainage/ROW overlay at all, since camera orientation is required for projection.

#### GPU encoding

`cv2.VideoWriter` always writes plain `mp4v` (no actual GPU acceleration at that
stage, despite the name of `_get_video_writer_codec`). GPU acceleration happens
*after* via `compress_video_nvenc(video_path, log=print)`, which re-encodes in place
using `ffmpeg -hwaccel cuda ... -c:v h264_nvenc` into a `.compressing` temp file,
atomically replacing the original on success (silently no-ops, keeping the mp4v
original, if ffmpeg/NVENC isn't available). Concurrent NVENC sessions are capped at
`NVENC_MAX_CONCURRENT=3` via `flock`-based lock files in `.nvenc_locks/` (a real
limit on consumer GeForce cards' hardware encoder). See the top-level
[README.md, §6](README.md#6-gpu-video-compression-nvenc) for current details --
`shared/GPU_OPTIMIZATION.md` (referenced here previously) has been folded into it.

#### Chainage formatting

- `format_chainage(km)` — converts a km float to railway chainage notation:
  `12.345 -> "12+345"`.
- `chainage_text_from(start_km, end_km)` — the actually-used path (from
  `holy_csv.csv`'s `start_chg`/`end_chg` columns), producing e.g. `"157+528 to
  159+666"`.
- `flight_chainage_range(records)` / `chainage_text_for(records)` — an older
  geojson-label-derived path. **Documented in its own docstring as likely broken**:
  its regex expects `"Chainage Km: X"` but the current bridge label format is
  `"CH: X+XXX.XXX"`, so it probably returns `None` unconditionally now. Kept only
  because `manual_calibration` still references it; `roma_dashboard` uses
  `chainage_text_from` exclusively.

### 2.2 `shared/csv_rows.py` vs `shared/roma_csv_rows.py` — ⚠️ two independent CSV writers

Both modules read/write the **same** `shared/holy_csv.csv` and the **same** 6
correction columns (`dyaw, dpitch, droll, de, dn, du`), but they are two
independent, non-interoperating implementations:

| | `csv_rows.py` (used by `manual_calibration/`) | `roma_csv_rows.py` (used by `roma_dashboard/`) |
|---|---|---|
| Lock object | own `threading.Lock()` | different own `threading.Lock()` |
| "rendered" convention | `render_status == "rendered"` | separate `rendered == "rendered"` column, also clears `render_status` |
| `row_correction()` | returns a **tuple**, keyed by internal `OFFSET_COLUMNS` naming (`yaw_offset_deg`, etc.) | returns a **dict**, keyed by raw CSV names (`dyaw`, etc.) |
| Column aliases | `stem→Name, mp4_path→FullName, srt_path→SRT_paths` | same, **plus** `vid_id→SrNo` |
| `CORRECTION_KEYS` source | imports from `render_core.CORRECTION_KEYS` | hardcodes its own list |

Both explicitly document that their locks only protect *within-process* concurrent
callers — the two tools are safe only because they're run at different times, never
concurrently. **This divergence is a real maintenance risk**: code that checks "is
this video rendered" must know which tool rendered it, since the two conventions
don't cross-recognize each other's writes.

The **CSV schema** (`holy_csv.csv`), column order matters for write-back:
```
vid_id, Skip, stem, start_twn, end_twn, start_chg, end_chg, spur_line,
distance_m, duration_sec, duration_hms, point_count, folder,
mp4_path, srt_path, kml_path,
dyaw, dpitch, droll, de, dn, du,
n_keyframes, tie_points, sane_angle_deg, sane_pos_m, n_ok, n_sane,
calibrated, timestamp, params_active, rendered, render_status
```
`vid_id` (aliased `SrNo` by `roma_csv_rows`) is the unique row key — `stem`/`Name`
is **not** unique (duplicate bare filenames like `DJI_0002` recur across different
flight folders).

Path resolution: both modules translate Windows UNC paths
(`\\145.145.53.17\Survey_data\...`, `\\145.145.48.150\e\...`) to local Linux CIFS
mount points (`/home/geoint/network_storage`, `/home/geoint/network_storage_e`) via
`UNC_TO_LOCAL_MOUNTS`, matching on full path-segment boundaries (so
`network_storage` doesn't wrongly prefix-match `network_storage_e`).

### 2.3 Other `shared/` contents

- `shared/geojsons/`, `shared/exported_geojson/` — GIS layers (see §2.1).
- `shared/assets/` — `aarvee_logo.png`, `DFCCIL_logo.png` for the intro card.
- `shared/dem_cache.json` — persistent SRTM elevation cache for the production
  corridor.
- GPU/NVENC setup notes now live in the top-level [README.md, §6](README.md#6-gpu-video-compression-nvenc)
  (`shared/GPU_OPTIMIZATION.md` used to hold these, folded in and removed).
- `shared/holy_csv.csv` (+ stray `.csv` copies in the repo root — see §5.2) — the
  single source of truth for every video's metadata and calibration.

---

## 3. `manual_calibration/` — human-in-the-loop tuning

A Flask app + vanilla-JS SPA for dragging a 6-DOF offset against a live overlay
preview, then saving and batch-rendering.

### 3.1 `server.py` — Flask backend

> ⚠️ **Port discrepancy**: the code (`app.run(host="127.0.0.1", port=5100, ...)`,
> confirmed both in the module docstring and the actual `app.run` call) serves on
> **port 5100**, but the top-level [`README.md`](README.md) says **5099** in two
> places. Trust the code: it's `http://127.0.0.1:5100`.

Holds one global `VideoState` (`VS`) — the currently loaded video's `cv2.VideoCapture`,
parsed SRT records, and dimensions, behind a `threading.Lock`. Also tracks one
in-flight batch-render subprocess (`GEN` dict) so only one generation run at a time.

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Serves `static/index.html` |
| `/api/config` | GET | Current video's metadata (name, dims, fps, map center, layer list) |
| `/api/rows` | GET | All CSV rows with existence/offset status, for the table |
| `/api/rows/<idx>/load` | POST | Loads that row's video+SRT into `VS`; returns config + saved calibration |
| `/api/rows/<idx>/save` | POST | Body `{calibration:{...}}` → `csv_rows.save_row_offsets(vid_id, ...)`, matched by `vid_id`; returns the next loadable row index to auto-advance to |
| `/api/preview/<n>` | GET | Query string = the 6 offset values → applies correction to frame `n`'s SRT record → **`preview.render_frame`** (flat-plane, no DEM) → JPEG. This is the hot path hit on every slider move. |
| `/api/srt/<frame>` | GET | Raw telemetry at that frame, for the on-screen readout + map marker sync |
| `/api/track` | GET | Decimated (≤800 pts) flight track as `[lat,lon]` pairs, for the Leaflet polyline |
| `/api/layer/<idx>` | GET | One of the 5 map GeoJSON layers, cropped to the current flight's bbox + 2km pad |
| `/api/generate_frame` | POST | Same render as `/api/preview` but writes a full-quality (95) JPEG to disk instead of streaming |
| `/api/generate` | POST | Spawns `batch_render.py` as a subprocess; 409 if one's already running |
| `/api/generate/status` | GET | Polled by the frontend (every 2.5s) for subprocess progress/log tail |

On startup, loads all CSV rows and auto-loads the first loadable one.

### 3.2 `preview.py` — fast flat-plane preview renderer

Deliberately **not** DEM-draped: `terrain_elev` is computed once from the SRT
record itself (`abs_alt - rel_alt`), no network DEM lookup per point — cheap enough
to call on every slider drag/keystroke. It reuses `render_core`'s low-level
primitives directly (`make_camera`, `project_segment`, `project_point`,
`draw_point_marker`, `draw_label`) so it's visually close to WYSIWYG with the real
DEM-draped render, just without terrain-following accuracy. It caches loaded
GeoJSON geometry once per process (`_geometry()` lazy global) to avoid re-parsing on
every call. Operates on exactly one pre-corrected frame at a time — the caller
(`server.py`) must call `render_core.apply_correction()` first.

### 3.3 `batch_render.py` — batch CLI

```
py batch_render.py [--test-clip SECONDS] [--output-dir PATH]
```
Iterates every CSV row via `csv_rows.load_rows()`. Skip logic, in order: `Skip=yes`
row → skipped; already `render_status=="rendered"` (bypassed entirely if
`--test-clip` is set, so test clips always re-render) → counted separately; video
file missing → skipped; no resolvable SRT → skipped. Otherwise builds the
correction from the row's saved offsets (warns, but still renders with **zero**
correction, if none saved), calls `render_core.render_video(...)` then
`render_core.compress_video_nvenc(...)`, and on success marks the row rendered via
`csv_rows.mark_rendered(vid_id)`. Per-row exceptions are caught and logged; the
batch continues. This is what `/api/generate` spawns.

### 3.4 `make_intro_video.py` — single hand-edited CLI runner

No CLI args — `VIDEO_PATH`, `SRT_PATH`, `OUTPUT_PATH`, `CORRECTION` are hardcoded
constants meant to be edited before each run. A single call to
`render_core.render_video(...)`, no CSV interaction, no `mark_rendered`, no NVENC
compression step. Useful for rendering one specific video outside the CSV-driven
flow.

> Note: the top-level README also mentions a `save_chainages_only.py` CLI script in
> this folder ("recompute/save just the chainage columns, no rendering") — **it does
> not currently exist on disk**. Treat that README line as stale/aspirational.

### 3.5 `static/app.js` — frontend SPA

Vanilla JS, no framework. Key mechanics:

- **Live preview**: not polling — every offset-input `input` event and the frame
  slider's `input` event trigger a throttled (150ms / 120ms respectively) re-fetch
  of `/api/preview/<frame>?<offsets>`; a `change` event (blur/Enter/release) forces
  one final unthrottled fetch so no edit is ever left stale behind the throttle
  window.
- **Canvas pan/zoom**: drag to pan, wheel to zoom (clamped 0.05–8x, centered on
  cursor), reset-view button re-fits.
- **Frame navigation**: prev/next, numeric input+Go, arrow keys (±1, Shift±30,
  ignored while an input is focused).
- **Video list table**: sortable columns, click a row to load it, offset/video/SRT
  status color-coded; "Generate all videos" only appears once *every* calibratable
  row (`video_exists && srt_found`) also `has_offsets` — a guard against
  accidentally batch-rendering rows with raw, uncorrected telemetry.
- **Map (Leaflet)**: Google satellite/hybrid + Esri World Imagery base layers, one
  overlay group per map layer (colored per-layer, points as tooltipped
  circleMarkers), dashed orange flight track, a live cyan position marker
  synced to the current preview frame's SRT lat/lon.
- **Draggable panel resizers** for video/map pane split, row-list/log split, and
  main/footer height split.

### 3.6 `_deprecated_gcp/` and `saved/`

Explicitly out of the active pipeline. `_deprecated_gcp/` holds an abandoned
manual-GCP-click + joint-least-squares calibration approach (`calib.py` +
tests); `saved/` holds one leftover GCP-click session
(`DJI_20260709104302_0002_V_gcps.json`) from that same abandoned approach. Kept for
reference only — not imported by anything live.

---

## 4. `roma_dashboard/` — automated RoMa calibration

> ⚠️ **README vs. code drift**: the top-level README describes an interactive
> dashboard at `roma_dashboard/server.py` (port 5097) with Run/Save/Render
> controls, and says results are saved to `roma_dashboard/roma_calibration_results.csv`.
> **Neither `server.py` nor a `static/` directory exist under `roma_dashboard/` in
> this checkout.** Only the CLI pipeline is actually implemented. Results are
> saved to `shared/holy_csv.csv` (via `shared/roma_csv_rows.py`), not a separate
> results CSV — that design was superseded. Treat the README's dashboard section as
> describing a planned or removed feature, not current behavior.

### 4.1 The calibration idea

For a given keyframe: (1) render a **synthetic view** from the drone's claimed pose
by ray-casting each pixel through a DEM to find its ground point, then sampling a
Google satellite tile mosaic at that ground point's lat/lon; (2) match the
synthetic view against the **real** video frame at that timestamp using RoMa (a
dense CVPR'24 feature matcher, chosen because it's robust to the real-footage vs.
satellite-appearance gap that would break sparse matchers like SIFT/ORB); (3) each
match gives a real-frame pixel ↔ known-world-point correspondence; (4) solve a PnP
problem (`cv2.solvePnPRansac`) to recover the true pose, and diff it against the
claimed pose to get that keyframe's 6-DOF correction; (5) do this over several
keyframes, reject degenerate/mirror-flip solves, and take the per-parameter median
as the video's final constant correction.

### 4.2 `calibration.py` — the engine

- `keyframe_indices(total_frames, n_keyframes, start_frame=START_FRAME=500)` — evenly
  spaced keyframes across `[start_frame, total_frames-1]` (floor 3 keyframes), never
  before frame 500 unless the video is too short to allow it — the first ~500
  frames tend to be takeoff/orientation and produce degenerate solves.
- `shifted_start_frame(...)` — same range but offset by half a keyframe-interval;
  used as a one-shot retry when the original keyframe placement yields zero usable
  solves (e.g. landed on a satellite-tile seam).
- `PITCH_CAP_DEG = 20.0` — any keyframe whose SRT-claimed pitch is within ±20° of
  level is rejected *before* any DEM/ortho work — a near-horizon ray-cast at low
  pitch is numerically degenerate and can blow up the DEM-fetch bounding box to
  continental scale.
- `class RomaTopKMatcher` — singleton around `romatch.roma_outdoor`, GPU if
  available (`DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'`, resolved
  once at import). A `match_lock` serializes the actual forward pass across all
  callers (the underlying model mutates internal state and calls
  `torch.cuda.empty_cache()` mid-pass — unsafe to call concurrently even from
  different threads on the same instance). `match(real, synth, work_w, work_h, k)`
  takes the **literal top-K matches by certainty** (`torch.topk`, deterministic —
  not RoMa's own certainty-weighted random sampling).
- `process_keyframe(...)` — seeks the video, renders the synthetic view
  (`synth_render.render_synthetic`), matches it, looks up each matched synth pixel's
  world `(lat,lon,elev)` from the side-car array, requires `min_points =
  max(4, min(6, n_valid))` before calling `pose_solve.solve_pose_correction`. Always
  writes `real.jpg`/`synth.jpg`/`matches.jpg` debug images per keyframe.
- `run_calibration(...)` — the orchestration loop: parses+smooths SRT, builds the
  ortho mosaic, computes the DEM datum shift, computes keyframe indices, applies the
  pitch gate, calls `process_keyframe` per keyframe, tracks live progress in a
  shared `state` dict (used by the — currently absent — interactive dashboard).

### 4.3 `ortho_tiles.py` — satellite tile mosaic

Fetches Google's pure-satellite tile layer (`lyrs=s`, deliberately *not* the
labeled/hybrid layer — drawn labels would be false ground texture the real drone
footage doesn't have) at zoom 17 (~1.1 m/px), rate-limited (`0.15s` between
requests, process-wide) with disk caching and retry-with-backoff. Stitches the tile
grid into one `Mosaic` object supporting **bilinear** lat/lon sampling (chosen over
nearest-neighbor specifically to avoid hard tile-pixel edges reading as spurious
structure to the matcher). `build_mosaic(...)` caches the whole stitched array +
metadata keyed by a hash of the bbox+zoom, guarded by a per-key lock so concurrent
calibration threads sharing a flight area don't duplicate work or race the cache
file. Also has `write_geotiff()` for QGIS-openable output and a `__main__` spot-check
script.

### 4.4 `synth_render.py` — reverse projection through the DEM

For each pixel of the working-resolution frame, casts a ray from the camera through
that pixel direction and finds where it hits the ground: starts from a **flat-plane**
first guess (`t = -rel_alt / dir_up`), then refines with `N_RAY_ITERS=3` fixed-point
iterations against a coarse (~30m, matching SRTM's native posting) DEM grid built
via `scipy.interpolate.RegularGridInterpolator`. This is explicitly **not** true
ray-marching — accuracy is capped by SRTM's 30m resolution by design. Rejects hits
farther than `FAR_PLANE_M=5000.0` (guards against a near-horizon ray with `dir_up≈0`
producing an enormous `t` — one observed failure stretched the DEM-fetch bbox to
continental scale and hung the process). `compute_datum_shift(records)` computes the
same abs_alt-vs-SRTM datum offset as `render_core`, but into its own DEM cache
(`roma_dashboard/testing/dem_cache_test.json`, kept separate from the production
`shared/dem_cache.json`). Returns, per pixel, both the synthetic color and a
`(lat, lon, elev)` sidecar array — the latter is what turns a matched pixel into a
3D correspondence for PnP.

### 4.5 `pose_solve.py` — the PnP solve

Converts the RoMa-matched world points to the SRT-claimed camera's frame via a
`camera_basis`-derived rotation matrix, then calls `cv2.solvePnPRansac` (same pinhole
intrinsics convention as `render_core`: `fx=fy=img_w*focal_len*dzoom/36mm`, no
distortion model; RANSAC with `reprojectionError=4.0px, confidence=0.999,
iterationsCount=5000`) to recover the *true* pose, then diffs it against the claimed
pose to produce `(dyaw, dpitch, droll, de, dn, du)`. Runs the RANSAC call in a daemon
thread with a **30-second timeout** (`PNP_RANSAC_TIMEOUT_S`) — a real guard against
pathologically slow RANSAC convergence on near-degenerate geometry, like a long
straight, textureless rail corridor. Has a `--selftest` CLI mode that injects a
known synthetic offset, generates exact correspondences (optionally with pixel noise
and/or outliers), and verifies the solver recovers the injected offset within
tolerance — 3 self-tests (exact, 0.5px noise, 0.5px noise + 15% outliers), each
prints per-parameter injected/recovered/error, exits 1 on any failure with an
explicit "do not proceed to real video data until this is fixed" message.

### 4.6 `render_averaged_calibration.py` — per-video calibrate+render CLI

```
py render_averaged_calibration.py --name <vid_id> \
    [--n-keyframes 15] [--tie-points 2000] \
    [--exclude yaw,pitch,roll,east,north,up] \
    [--sane-angle-deg 10.0] [--sane-pos-m 20.0] [--skip-render]
```
`--name` is the CSV's `vid_id`/`SrNo` column, **not** a filename — `stem` isn't
unique across the corpus. `--exclude` forces the listed params to `0` in the final
correction and skips them entirely in the sanity gate (an extreme value in a param
you're not using shouldn't disqualify an otherwise-good keyframe).

**Sanity gate** (`_run_and_gate`): a solved keyframe is rejected if any *active*
angle parameter exceeds `sane_angle_deg` or any active position parameter exceeds
`sane_pos_m` in absolute value — this is the mechanism that filters out
degenerate/mirror-flip solves mentioned in the README.

**Zero-sane-keyframes fallback** (`calibrate_video`): if the first pass yields no
gated keyframes at all, retries once with `keyframe_indices` shifted by half an
interval (`shifted_start_frame`) — catches the case where the original keyframe
positions all happened to land on unmatchable ground (e.g. a satellite-tile seam).
If the retry also comes up empty, falls back to an **all-zero correction**
(`meta['n_sane']=0`, `calibrated="calibrated"` is still set) rather than leaving the
row uncalibrated.

**Aggregation**: per-parameter **median** across the gated (`sane`) keyframe set —
robust to the occasional remaining outlier without needing a second statistical
pass.

Saves via `roma_csv_rows.save_calibration_result`, then (unless `--skip-render`)
renders via `render_core.render_video()` to
`roma_dashboard/rendered/{vid_id}_{start_twn}_{end_twn}_{start_chg}_{end_chg}_{spur_line}.mp4`,
and marks the row rendered.

### 4.7 `render_one.py` — single-video render subprocess

```
py render_one.py --video PATH --srt PATH --output PATH \
    --correction dyaw dpitch droll de dn du \
    [--use-dem] [--max-duration-s N] [--chainage-text TEXT] \
    [--title-line LINE (up to 3x)] [--cv-threads N]
```
A thin wrapper around `render_core.render_video()` +
`render_core.compress_video_nvenc()`, deliberately import-free of `torch`/RoMa — it
exists so `batch_roma_calibration.py` can spawn CPU rendering as a fully separate OS
process from GPU calibration, with no GIL or resource contention between the two.
`--cv-threads` caps `cv2.setNumThreads()` so several concurrent render subprocesses
don't each grab every core.

### 4.8 `batch_roma_calibration.py` — the batch driver

```
py batch_roma_calibration.py --batch-size N [--n-keyframes 15] [--tie-points 2000] \
    [--exclude ...] [--sane-angle-deg 20.0] [--sane-pos-m 40.0] [--use-dem] \
    [--max-duration-s N] [--force] [--limit N] [--name VID_ID] \
    [--skip-calibration] [--use-saved-calibration-only] [--skip-render]
```
> Note the **different sanity-gate defaults** here (`--sane-angle-deg 20.0`,
> `--sane-pos-m 40.0`) vs. `render_averaged_calibration.py`'s (`10.0` / `20.0`) —
> intentional or not, running the same video through both CLIs with default flags
> can gate differently.

**Architecture**: one background "calibrator" thread processes videos in
`--batch-size` chunks (sequential GPU calibration within a batch — safe to
parallelize with rendering because `RomaTopKMatcher.match_lock`,
`ortho_tiles`'s per-key mosaic lock, and `roma_csv_rows`'s CSV lock all serialize the
actual contended resources), pushing each finished batch onto a queue. The **main**
thread pulls one batch at a time, drains the *previous* batch's render subprocesses
completely (`drain_all`) before launching the new batch's `render_one.py`
subprocesses — this is the only real wait point, and it means CPU rendering of
batch N overlaps with GPU calibration of batch N+1.

`already_done(row)` / marking success is entirely `rendered`-column-driven (not file
existence — `cv2.VideoWriter` writes incrementally, so a truncated file from a
killed process must not look "done"); `_reap_finished` calls
`csv_rows.mark_rendered(vid_id)` **only** on subprocess exit code 0.

Special modes: `--skip-render` (calibrate-only, thread-pooled 4-wide,
`CALIBRATION_WORKERS=4`), `--skip-calibration` (render with an all-zero correction —
a pipeline smoke test), `--use-saved-calibration-only` (never touches RoMa; renders
only rows already `calibrated`, marks everything else `aborted` via
`csv_rows.mark_skipped`).

### 4.9 Directories

- `model_cache/` — gitignored, ~1.7GB, vendored RoMa + accelerated-features +
  DINOv2 weights, auto-downloaded via `torch.hub` on first run
  (`torch.hub.set_dir(APP_DIR/"model_cache")`).
- `testing/` — generated, gitignored: ortho mosaics/cache, this module's own DEM
  cache, keyframe debug artifacts.
- `runs/` — per-run keyframe debug images (`real.jpg`/`synth.jpg`/`matches.jpg`),
  deleted after each `render_averaged_calibration.py` CLI run (only useful for a
  live interactive dashboard, which doesn't currently exist here — one earlier
  cleanup comment cites 910MB+ accumulation as the reason it's deleted).
- `rendered/` — final rendered `.mp4` output from `render_averaged_calibration.py`
  (`batch_roma_calibration.py` instead writes to `shared/render_core.OUTPUT_BASE_DIR`,
  the same network destination `manual_calibration` uses).

---

## 5. Cross-cutting notes

### 5.1 The 6-DOF correction convention

Everywhere in this codebase, the correction is the ordered 6-tuple
`(yaw_deg, pitch_deg, roll_deg, east_m, north_m, up_m)` — canonicalized as
`render_core.CORRECTION_KEYS = ('yaw_offset_deg','pitch_offset_deg','roll_offset_deg',
'pos_offset_east_m','pos_offset_north_m','pos_offset_up_m')` internally, and as CSV
columns `dyaw, dpitch, droll, de, dn, du`. Whether it comes from a human dragging
sliders or RoMa's median-aggregated PnP solves, it's applied identically by
`render_core.apply_correction`/the inline equivalent inside `render_video`.

### 5.2 Known discrepancies worth being aware of

- **Manual dashboard port**: code serves 5100; README says 5099.
- **RoMa dashboard UI**: README describes an interactive `server.py` (port 5097);
  it does not exist in this checkout — only the CLI pipeline is implemented.
- **RoMa results file**: README says `roma_dashboard/roma_calibration_results.csv`;
  actual code writes into `shared/holy_csv.csv`.
- **`save_chainages_only.py`**: mentioned in the README's `manual_calibration/`
  table; does not exist on disk.
- **`csv_rows.py` vs `roma_csv_rows.py`**: two independent, non-interoperating
  "mark rendered"/"get correction" implementations against the same CSV (§2.2) —
  a maintenance risk, not a bug per se, since the two tools aren't run concurrently.
- **Sanity-gate defaults** differ between `render_averaged_calibration.py`
  (`--sane-angle-deg 10.0 --sane-pos-m 20.0`) and `batch_roma_calibration.py`
  (`20.0` / `40.0`).
- **Repo-root CSV clutter**: alongside `shared/holy_csv.csv` there are several
  loose top-level copies (`holy_csv.csv`, `holy_csv - Copy.csv`, `holy_csv - Copy
  (2).csv`, `final_list_2000km_with_chainage.csv`, `roma_calibration_results.csv`)
  — none of these root-level copies are read by any code path found in this
  review; only `shared/holy_csv.csv` is live. Treat the others as backups/snapshots,
  not pipeline inputs.
- **`flight_chainage_range`/`chainage_text_for`** in `render_core.py`: documented in
  their own docstring as likely broken against current label formats; the live path
  is `chainage_text_from(start_km, end_km)` using the CSV's own chainage columns.

### 5.3 Where output actually lands

Rendered videos do not stay in this git-tracked folder — `render_core.OUTPUT_BASE_DIR`
and the paths built by `get_output_path()` point at network storage (mounted via
CIFS on this Linux box; UNC paths on Windows), consistent with the README's note
that only the CSV, geojsons, and code are local — videos/SRTs/outputs live on
`\\145.145.53.17\Survey_data\...` and (per `commands_to_be_run.txt`)
`\\145.145.48.150\e`.

### 5.4 Typical workflows

**Manually calibrate and render one video:**
```
cd manual_calibration && py server.py         # http://127.0.0.1:5100
# pick a video, drag offset sliders against the live preview, Save & next
py batch_render.py                            # render every saved-offset row
```

**Automatically calibrate and render a batch with RoMa:**
```
cd roma_dashboard
python3 batch_roma_calibration.py --batch-size 50 --limit 200 \
    --use-saved-calibration-only    # render-only pass over already-calibrated rows
# or, to calibrate fresh:
python3 batch_roma_calibration.py --skip-render   # calibrate only, no rendering
```

**Calibrate + render a single named video with RoMa, excluding params you don't trust:**
```
cd roma_dashboard
py render_averaged_calibration.py --name 042 \
    --exclude roll,east,north --n-keyframes 13 --tie-points 2000
```
