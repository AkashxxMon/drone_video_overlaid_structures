# Video Calibration Dashboard

Local tool for the Dankuni-Andal corridor: tune a per-video 6-DOF offset
(yaw/pitch/roll/east/north/up) against a live chainage/boundary overlay
preview, save it into the video list CSV, then batch-render every video with
its saved offset and a shared intro title card.

## Setup

1. Python 3.10+
2. `pip install -r requirements.txt` (Flask, OpenCV, NumPy, Pillow, rasterio, romatch)
3. Windows only -- the intro title card renders with `C:\Windows\Fonts\segoeui.ttf` / `segoeuib.ttf`
4. Needs SMB access to `\\145.145.53.17\Survey_data\...` (that's where the videos/SRTs/outputs actually live; only the CSV, geojsons, and code are local to this folder)
5. RoMa's model weights (RoMa + DINOv2 backbone) live in `model_cache/` and are gitignored (too large for git). On a fresh clone, the first calibration run auto-downloads them there (~1.7GB, needs internet); to skip that, copy an existing `model_cache/` folder over separately.

## Run the dashboard

```
py server.py
```

Then open http://127.0.0.1:5099 -- pick a video from the list, tune the offset bar against the live preview, Save & next.

## Batch-render every video (no UI)

```
py batch_render.py
```

Renders every CSV row with its saved offset (DEM currently off -- see `USE_DEM` in `render_core.py`).

## Render one specific video (CLI)

Edit the paths/correction at the top of `make_intro_video.py`, then:

```
py make_intro_video.py
```

## RoMa auto-calibration pipeline

Automatically derives the 6-DOF offset for a video instead of tuning it by
hand: reverse-projects a Google-tile orthophoto into a synthetic view from
the SRT-claimed pose, matches it against the real frame with RoMa (dense
CVPR'24 matcher, robust to the real-footage-vs-satellite-imagery appearance
gap), solves the pose correction via PnP over many sampled keyframes, and
rejects degenerate/mirror-flip keyframe solves (a real failure mode on long
straight/symmetric track sections) before aggregating.

```
py run_roma_calibration_pipeline.py --name DJI_20260618131611_0001_V.MP4
```

This looks the video up by `Name` in `Dankuni_Andal_video_filelist.csv`, runs
the RoMa calibration, and feeds the resulting correction straight into
`render_core.render_video()` to produce the final GeoJSON-draped deliverable
-- it does **not** write the correction back into the CSV.

Useful flags:
- `--keyframe-interval-s` (default 5.0) -- seconds between keyframes RoMa runs on
- `--roma-sample-num` (default 2000) -- tie-points sampled per keyframe
- `--solve-params all6|orientation` (default `all6`) -- `orientation` only
  trusts dyaw/dpitch/droll, forcing de/dn/du to 0 (for drones whose position
  is already trusted, e.g. RTK)
- `--sane-angle-deg` / `--sane-pos-m` (default 20 / 100) -- sanity-gate
  thresholds that reject implausible per-keyframe solves before aggregating
- `--max-keyframes N` -- cap for a quick smoke test
- `--use-dem`, `--max-duration-s` -- passed straight through to the final render

## Scripts reference

**Dashboard app**
| Script | Role |
|---|---|
| `server.py` | Flask backend -- dashboard UI, per-video offset load/save, live preview, triggers batch rendering |
| `render_core.py` | Core engine: SRT parsing, camera model, DEM fetch, GeoJSON drawing, `render_video()` |
| `preview.py` | Fast flat-plane (no DEM) renderer for the live preview / single-frame "Generate frame" |
| `batch_render.py` | CLI: renders every CSV row with its saved offset; spawned by `/api/generate` |
| `csv_rows.py` | Shared CSV schema/IO helpers used by `server.py` and `batch_render.py` |
| `static/app.js`, `index.html`, `style.css` | Frontend: offset sliders, live preview, map, Save/Generate |
| `make_intro_video.py` | CLI: render one specific video outside the dashboard flow |
| `save_chainages_only.py` | CLI: recompute/save just the chainage columns, no rendering |

**RoMa auto-calibration pipeline**
| Script | Role |
|---|---|
| `ortho_tiles.py` | Fetch/cache/stitch Google satellite tiles into a georeferenced mosaic, bilinear sampling by lat/lon |
| `synth_render.py` | Reverse projection: SRT pose -> per-pixel ray-cast through DEM -> synthetic view + (lat,lon,elev) sidecar |
| `pose_solve.py` | PnP solver: correspondences -> 6-DOF correction via `cv2.solvePnPRansac`; has `--selftest` |
| `auto_calibrate_test.py` | Per-video/SRT calibration run: samples keyframes, RoMa matching, PnP solve, writes `report.json`/`report.md` + visuals |
| `run_roma_calibration_pipeline.py` | End-to-end: CSV lookup -> RoMa calibration -> sanity-gated median -> final `render_video()` deliverable |

**Deprecated** (kept for reference, not wired into the live app)
| Script | Role |
|---|---|
| `_deprecated_gcp/calib.py`, `test_calib.py`, `test_api_e2e.py` | Abandoned manual-GCP-click + joint least-squares calibration approach |
