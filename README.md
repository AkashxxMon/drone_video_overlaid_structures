# Video Calibration Dashboard

Three folders, split by what they're for:

- **`manual_calibration/`** -- tune a per-video 6-DOF offset
  (yaw/pitch/roll/east/north/up) by hand against a live chainage/boundary
  overlay preview, save it into the video list CSV, then batch-render every
  video with its saved offset and a shared intro title card.
- **`roma_dashboard/`** -- automatically derives that same 6-DOF offset using
  RoMa (see below), instead of tuning it by hand.
- **`shared/`** -- data and code both of the above depend on: the rendering
  engine, the CSV schema/IO, GeoJSON layers, logos, and the DEM cache.

## Setup

1. Python 3.10+
2. `pip install -r requirements.txt` (Flask, OpenCV, NumPy, Pillow, rasterio, romatch, PyTorch, SciPy -- PyTorch and SciPy are used directly by `roma_dashboard/` (RoMa inference + DEM grid interpolation), not just pulled in transitively via romatch; install a CUDA-enabled PyTorch build if you want GPU-accelerated calibration, otherwise it falls back to CPU)
3. Linux -- the intro title card renders with the Liberation fonts at `/usr/share/fonts/truetype/liberation/` (`LiberationSans-Bold.ttf` / `LiberationSans-Regular.ttf`, see `INTRO_FONT_DIR` in `shared/render_core.py`). Install via `apt install fonts-liberation` if missing.
4. Needs SMB access to `\\145.145.53.17\Survey_data\...` (that's where the videos/SRTs/outputs actually live; only the CSV, geojsons, and code are local to this folder)
5. RoMa's model weights (RoMa + DINOv2 backbone) live in `roma_dashboard/model_cache/` and are gitignored (too large for git). On a fresh clone, the first calibration run auto-downloads them there (~1.7GB, needs internet); to skip that, copy an existing `model_cache/` folder over separately.
6. `ffmpeg` on `PATH` (system install, not pip) -- used for the NVENC GPU re-encode pass after every render (`render_core.compress_video_nvenc`). Not strictly required: if it's missing, rendering still completes, just without that final compression step (a warning is logged and the raw `mp4v` output is kept as-is). See `shared/GPU_OPTIMIZATION.md` for GPU setup details.

## Manual dashboard

```
cd manual_calibration
py server.py
```

Then open http://127.0.0.1:5099 -- pick a video from the list, tune the offset bar against the live preview, Save & next.

**Batch-render every video (no UI)**:
```
cd manual_calibration
py batch_render.py
```
Renders every CSV row with its saved offset (DEM currently off -- see `USE_DEM` in `shared/render_core.py`).

**Render one specific video (CLI)**: edit the paths/correction at the top of
`manual_calibration/make_intro_video.py`, then `py make_intro_video.py`.

## RoMa auto-calibration

Automatically derives the 6-DOF offset for a video instead of tuning it by
hand: reverse-projects a Google-tile orthophoto into a synthetic view from
the SRT-claimed pose, matches it against the real frame with RoMa (dense
CVPR'24 matcher, robust to the real-footage-vs-satellite-imagery appearance
gap), solves the pose correction via PnP over several keyframes (distributed
from frame 500 to the end -- the first ~500 frames tend to cover takeoff/
orientation and produce degenerate solves), and rejects degenerate/mirror-
flip keyframe solves (a real failure mode on long straight/symmetric track
sections) before aggregating.

Two ways to run it:

**Interactive dashboard**:
```
cd roma_dashboard
py server.py
```
Then open http://127.0.0.1:5097 -- pick a video, toggle which of the 6
parameters to calibrate, set tie-points/keyframe-count/sanity-gate, hit Run.
Toggling parameters or the gate recomputes the aggregate correction live (no
re-run needed); changing tie-points or keyframe count requires Run since
those change what RoMa actually computes. Save writes the result to
`roma_dashboard/roma_calibration_results.csv`; Render calls
`render_core.render_video()` with the current correction.

**CLI**:
```
cd roma_dashboard
py render_averaged_calibration.py --name DJI_20260709103913_0001_V.MP4 \
    --exclude roll,east,north --n-keyframes 13 --tie-points 2000
```
`--exclude` takes any comma-separated subset of `yaw,pitch,roll,east,north,up`
-- excluded params are forced to 0 and skipped by the sanity gate entirely
(an extreme value in a param you're not using shouldn't disqualify an
otherwise-good keyframe). The gated keyframes' remaining params are
MEDIAN-aggregated into one constant correction, saved to the same results
CSV, then rendered via `render_core.render_video()`. Does not write back into
`Dankuni_Andal_video_filelist.csv`.

## Folder reference

**`manual_calibration/`**
| File | Role |
|---|---|
| `server.py` | Flask backend (port 5099) -- dashboard UI, per-video offset load/save, live preview, triggers batch rendering |
| `preview.py` | Fast flat-plane (no DEM) renderer for the live preview / single-frame "Generate frame" |
| `batch_render.py` | CLI: renders every CSV row with its saved offset; spawned by `/api/generate` |
| `make_intro_video.py` | CLI: render one specific video outside the dashboard flow |
| `save_chainages_only.py` | CLI: recompute/save just the chainage columns, no rendering |
| `static/app.js`, `index.html`, `style.css` | Frontend: offset sliders, live preview, map, Save/Generate |
| `_deprecated_gcp/` | Abandoned manual-GCP-click + joint least-squares calibration approach (kept for reference, not wired in) |
| `saved/` | Leftover GCP-click session data from the same abandoned approach |

**`roma_dashboard/`**
| File | Role |
|---|---|
| `calibration.py` | The calibration engine (keyframe distribution, top-K RoMa matching, per-keyframe PnP solve) -- used by everything else here |
| `server.py` + `static/` | Interactive dashboard (port 5097) |
| `render_averaged_calibration.py` | CLI: per-param `--exclude`, median-aggregated constant correction |
| `ortho_tiles.py` | Fetch/cache/stitch Google satellite tiles into a georeferenced mosaic, bilinear sampling by lat/lon |
| `synth_render.py` | Reverse projection: SRT pose -> per-pixel ray-cast through DEM -> synthetic view + (lat,lon,elev) sidecar |
| `pose_solve.py` | PnP solver: correspondences -> 6-DOF correction via `cv2.solvePnPRansac`; has `--selftest` |
| `model_cache/` | Downloaded RoMa/DINOv2 weights (gitignored) |
| `testing/` | Generated calibration artifacts: ortho mosaics, keyframe images, reports (gitignored) |
| `runs/`, `rendered/` | Per-run keyframe images, and final rendered output videos |
| `roma_calibration_results.csv` | Saved calibration results (Save button / CLI script) |

**`shared/`**
| File | Role |
|---|---|
| `render_core.py` | Core engine: SRT parsing, camera model, DEM fetch, GeoJSON drawing, `render_video()` (also accepts an optional per-frame `correction_by_frame` callable) |
| `csv_rows.py` | Shared CSV schema/IO helpers |
| `Dankuni_Andal_video_filelist.csv` | The video list both dashboards read/write |
| `geojsons/`, `exported_geojson/` | RoW boundary / chainage / structure GIS layers |
| `assets/` | Intro title card logos |
| `dem_cache.json` | SRTM elevation cache (production corridor) |
| `GPU_OPTIMIZATION.md` | Notes on GPU-accelerated video encoding |
