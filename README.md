# Drone Video Calibration Dashboard
**Drone videos are required to be drapped with alignment geojsons in the exact position as it would be in GIS map viewer. For that This pipeline is using Pinhole camera Algorithm for projecting the geojson in the drone video. but due to to drone telemetry error, 6 parameters(Yaw, Pitch, Roll, x, y and z) are a little off and misaligned and it is causing deviations from the actual intended path.**

**Hence a manual dashboard is made at 1st to manually correct those devialtions using sliders, but later on an automated pipeline that used google map API alsong with SRT data to estimate pose of the drone camera is set. This will be used to feature match using RoMA model, and after feature matching via Perspective n Points and RanSAC (openCV), it will eliminate the calibration errors by itself without manual intervention.**

Drone flight videos come with a telemetry file (`.SRT`) that records the
drone's claimed position and orientation for every frame. That claimed pose
is never perfectly accurate. This project overlays route/boundary/chainage
graphics onto each video using that pose, so any error in the pose shows up
as the overlay drifting off the real track/right-of-way in the footage. To
fix the drift, every video needs a one-time constant correction: a 6-number
adjustment (**yaw, pitch, roll, east, north, up** — "6-DOF" for short) that
gets applied to the SRT pose before drawing the overlay.

There are two ways to find that 6-number correction for a video, and one
folder for each:

- **`manual_calibration/`** — a human drags sliders until the overlay lines
  up by eye, watching a live preview.
- **`roma_dashboard/`** — a command-line pipeline derives the same 6 numbers
  automatically, using a deep-learning image matcher (RoMa) to compare the
  real video frame against a satellite photo of the same spot.

Both tools read and write **the exact same file**, `shared/holy_csv.csv` —
one row per video, with columns for its file paths *and* its saved 6-DOF
correction (`dyaw, dpitch, droll, de, dn, du`). Whichever tool produces a
correction for a video, it lands in that video's own row, and the *other*
tool sees it immediately — there's no separate results file per tool.

- **`shared/`** — code and data both tools depend on: the video-rendering
  engine, the CSV reader/writer, GeoJSON overlay layers, logos, and the
  cached terrain (DEM) data.

---

## 1. Setup

### 1.1 Conda environment

```bash
source ~/miniconda3/bin/activate
conda create -n drone-calibration-dashboard python=3.10   # first time only
conda activate drone-calibration-dashboard
pip install -r requirements.txt
```

`requirements.txt` installs Flask, OpenCV, NumPy, Pillow, rasterio, romatch,
PyTorch, and SciPy. PyTorch and SciPy are used directly by `roma_dashboard/`
(RoMa inference + DEM grid interpolation), not just pulled in as a
dependency of `romatch` — install a CUDA-enabled PyTorch build if you want
GPU-accelerated calibration, otherwise RoMa falls back to CPU.

### 1.2 Fonts (Linux only)

The intro title card needs the Liberation fonts:

```bash
sudo apt install fonts-liberation
```

(Looks for them at `/usr/share/fonts/truetype/liberation/` — see
`INTRO_FONT_DIR` in `shared/render_core.py`.)

### 1.3 Network storage (videos/SRTs live here, not in this repo)

The actual video/SRT/output files live on a network share, mounted locally
via CIFS:

```bash
sudo mount -t cifs //145.145.48.150/e /home/geoint/network_storage_e \
  -o username=Admin,uid=1001,gid=1001,file_mode=0755,dir_mode=0755,vers=3.0
```

Only `holy_csv.csv`, the GeoJSON layers, and the code itself live in this
repo; everything they point to (videos, SRTs) is reached through this (or a
similar) mount. `shared/csv_schema.py`'s `UNC_TO_LOCAL_MOUNTS` maps the
Windows UNC paths stored in the CSV to their local mount point on this box.

### 1.4 RoMa model weights

RoMa's weights (RoMa + its DINOv2 backbone) live in
`roma_dashboard/model_cache/` and are gitignored (too large for git, ~1.7GB).
On a fresh clone, the first calibration run downloads them automatically
(needs internet); to skip that, copy an existing `model_cache/` folder over
instead.

### 1.5 ffmpeg

```bash
sudo apt install ffmpeg
```

Used for one final GPU (NVENC) re-encode pass after every render. Not
strictly required — if it's missing, rendering still finishes, just without
that final compression step (a warning is logged, and the larger uncompressed
file is kept as-is). See [§6, GPU video compression](#6-gpu-video-compression-nvenc)
below for details.

---

## 2. `manual_calibration/` — tune the offset by hand

### Dashboard: `server.py`

A local web UI for tuning one video at a time.

```bash
cd manual_calibration
python3 server.py
```

Open **http://127.0.0.1:5100**. Workflow:

1. Click a row in the video list at the bottom to load that video.
2. Drag the yaw/pitch/roll/east/north/up sliders until the drawn overlay
   lines up with the real track in the live preview.
3. **Save & next** — writes those 6 numbers into that video's row in
   `holy_csv.csv`, then jumps to the next row that has both a video and a
   resolvable SRT.
4. Once every row has a saved offset, **Generate all videos** appears —
   click it to batch-render the whole list (spawns `batch_render.py` as a
   background process; progress streams into the panel below).
5. To render only a handful of videos instead of the whole list: tick the
   checkbox next to each row you want, then click **Generate selected**
   (appears once at least one row is checked). This calls the same
   renderer, just restricted to the rows you picked.
6. **Generate frame** renders and saves just the currently-shown frame at
   full quality, for a quick check without waiting on a whole video.

No command-line arguments — everything is driven from the browser.

### Batch CLI: `batch_render.py`

The same renderer `server.py`'s Generate buttons spawn, runnable directly:

```bash
cd manual_calibration
python3 batch_render.py [--test-clip SECONDS] [--output-dir PATH] [--vid-ids ID1,ID2,...]
```

| Flag | Meaning |
|---|---|
| `--test-clip SECONDS` | Only render the first N seconds of each video (for a quick check). Test clips always re-render, even if that row is already marked rendered. |
| `--output-dir PATH` | Where to write rendered videos. Defaults to `render_core.OUTPUT_BASE_DIR` (a folder on the network share). |
| `--vid-ids ID1,ID2,...` | Only render these specific rows (matched by the CSV's `vid_id` column). Leave it out to render every row, same as before this option existed. |

For each row: skips it if marked `Skip=yes` in the CSV, or already rendered
(unless `--test-clip` is set); skips if the video file or its `.SRT` can't be
found; otherwise renders with that row's saved offset (or, if none was ever
saved, renders anyway with zero correction and prints a warning). On success,
marks that row's `render_status` column as `rendered` in `holy_csv.csv`.

---

## 3. `roma_dashboard/` — automatic calibration via RoMa

Instead of a human tuning sliders, this derives the 6-DOF correction by:
render a synthetic satellite-photo view of what the camera *should* see at
its SRT-claimed pose → match that against the *real* video frame using RoMa
(a matcher that's robust to the "real footage vs. satellite photo" look
difference that would break simpler matchers like SIFT/ORB) → solve for the
camera's true pose from those matches → repeat over several frames of one
video and take the median. CLI only — there is no web dashboard for this
side.

### `batch_roma_calibration.py` — calibrate + render every video (or just one)

The main driver: calibrates and renders every eligible video in
`holy_csv.csv`, resuming correctly if interrupted (it only trusts the CSV's
own `rendered` column, never whether a file happens to exist on disk).

```bash
cd roma_dashboard
python3 batch_roma_calibration.py --batch-size N \
    [--n-keyframes 15] [--tie-points 2000] [--exclude ...] \
    [--sane-angle-deg 20.0] [--sane-pos-m 40.0] [--use-dem] \
    [--max-duration-s N] [--force] [--limit N] [--name VID_ID] \
    [--skip-calibration] [--use-saved-calibration-only] [--skip-render]
```

| Flag | Meaning |
|---|---|
| `--batch-size N` | **Required**, unless `--skip-render` is set. How many videos' worth of calibration to run before starting their renders — GPU calibration for the *next* batch overlaps CPU rendering of the *current* one. Still required (but irrelevant) with `--name`, since a single video is n=1 either way. |
| `--n-keyframes 15` | How many frames of the video to sample and solve independently, then combine. |
| `--tie-points 2000` | How many RoMa match points to use per keyframe. |
| `--exclude yaw,pitch,...` | Comma-separated list of the 6 parameters to force to `0` and skip entirely (useful if you already know, say, roll should stay untouched). |
| `--sane-angle-deg 20.0` | Reject a keyframe's solve if any *active* angle parameter (yaw/pitch/roll) comes out bigger than this, in degrees — catches bad/mirror-flip solves. |
| `--sane-pos-m 40.0` | Same idea for the position parameters (east/north/up), in meters. |
| `--use-dem` | Use real terrain elevation during rendering instead of a flat ground assumption. |
| `--max-duration-s N` | Cap how much of each video actually gets rendered — handy for a quick smoke test. |
| `--force` | Redo calibration/render even for videos already marked done. |
| `--limit N` | Only process the first N eligible videos (for testing on a small slice). |
| `--name VID_ID` | Only calibrate+render this one video (matched by the CSV's `vid_id` column) instead of the whole list — e.g. `--name 42 --batch-size 1`. |
| `--skip-calibration` | Skip RoMa entirely and use an all-zero correction — for testing the render pipeline itself. |
| `--use-saved-calibration-only` | Don't calibrate anything new — only render videos that already have a saved correction; anything without one is marked `aborted` and left alone. |
| `--skip-render` | Calibrate every video and save the results, but don't render any of them. |

Examples:

```bash
# Calibrate everything, don't render yet (fast, GPU-only pass)
python3 batch_roma_calibration.py --skip-render

# Render up to 200 already-calibrated videos, 50 at a time, no new calibration
python3 batch_roma_calibration.py --batch-size 50 --limit 200 --use-saved-calibration-only
```

### `--render-one` — render exactly one video (internal helper)

You won't normally run this by hand — `batch_roma_calibration.py` re-invokes
*itself* as a separate process per video with this flag, so CPU rendering
never has to share a Python process (or its GIL) with GPU calibration. It's
the same file, but this flag routes straight to the render logic before the
`torch`/RoMa imports further down even happen, so a render subprocess never
pays for loading the GPU/CUDA stack it doesn't need:

```bash
python3 batch_roma_calibration.py --render-one \
    --video PATH --srt PATH --output PATH \
    --correction dyaw dpitch droll de dn du \
    [--use-dem] [--max-duration-s N] [--chainage-text TEXT] \
    [--title-line LINE] [--cv-threads N]
```

`--correction` takes exactly 6 numbers in that order. `--title-line` can be
repeated up to 3 times for the intro card's title text. `--cv-threads` caps
how many CPU threads OpenCV uses, so several of these running at once don't
all fight over every core.

### `pose_solve.py --selftest` — sanity-check the math

The pose solver is the highest-risk correctness point in the whole pipeline
(get it wrong and every calibration is subtly off). This mode injects a known
fake offset, generates matching points for it, and checks the solver
recovers that same offset:

```bash
cd roma_dashboard
python3 pose_solve.py --selftest
```

Runs 3 checks (exact points, points with pixel noise, noise + outliers
mixed in) and exits with an error if any of them fail.

---

## 4. `shared/` — code and data both dashboards use

| File | What it's for |
|---|---|
| `render_core.py` | The actual video renderer: reads the SRT telemetry, builds the camera model, draws the GeoJSON overlay lines/labels/legend, and burns in the intro title card. Both `render_video()` (the real thing) and `render_position_only()` (a fallback for SRTs missing orientation data) live here. |
| `csv_schema.py` | All `holy_csv.csv` reading/writing for both tools, in one module. Path resolving, the "is this row loadable/skipped" checks, and the safe read-all/update-one-row/write-all write logic are shared as-is. Three functions come in a `manual_`/`roma_` pair because the two tools genuinely behave differently under the same name: `manual_load_rows`/`roma_load_rows` (roma's strips whitespace and remaps `vid_id`→`SrNo`, manual's doesn't), `manual_row_correction`/`roma_row_correction` (a tuple vs. a differently-keyed dict), and `manual_mark_rendered`/`roma_mark_rendered` (the `render_status` column vs. a separate `rendered` column). |
| `holy_csv.csv` | The single video list + calibration-results file both tools read and write. One row per video. |
| `geojsons/`, `exported_geojson/` | The right-of-way boundary / chainage / structure map layers drawn onto every video. |
| `assets/` | Logos used in the intro title card. |
| `dem_cache.json` | Cached terrain elevation data for the production corridor. |

---

## 5. Notes

- **One CSV, not two.** Both tools' functions in `csv_schema.py` point at
  the exact same `shared/holy_csv.csv` — there's no separate results file
  per tool. A correction saved by one tool is immediately visible to the
  other, since they read the same `dyaw/dpitch/droll/de/dn/du` columns.
- **Why `--render-one` runs as its own process.** `batch_roma_calibration.py`
  re-invokes itself with that flag as a genuinely separate OS process per
  video render — the dispatch happens before the file's `torch`/RoMa imports,
  so a render subprocess never pays for loading the GPU/CUDA stack it
  doesn't need. That's what lets several renders run in real parallel while
  GPU calibration for the next batch keeps going in the main process, with
  no contention between the two.
- **`manual_calibration/_deprecated_gcp/`** (an older, abandoned
  manual-point-click calibration approach) and its one leftover data file
  under `saved/` have been removed — nothing in the codebase referenced them,
  and `roma_dashboard/` fully replaced what they were trying to do.

---

## 6. GPU video compression (NVENC)

Every render — from `manual_calibration/batch_render.py` just as much as
`roma_dashboard/batch_roma_calibration.py`'s `--render-one` — goes through
**two** encoding stages, not one:

1. **The overlay pass always writes software `mp4v`.** `render_video()`'s
   per-frame `cv2.VideoWriter` call has no GPU acceleration and no
   rate-control/quality knobs — it's plain, comparatively large MPEG-4. This
   happens regardless of whether a GPU is available; its speed scales with
   frame count and overlay complexity (DEM lookups, tie-point drawing), not
   GPU compute.
2. **A separate NVENC re-encode pass runs right after**, via
   `render_core.compress_video_nvenc()`: `ffmpeg -hwaccel cuda ... -c:v
   h264_nvenc` decodes *and* encodes on the GPU, replacing the raw `mp4v`
   file with a much smaller H.264 file at the same visual quality. Both
   `batch_render.py` and the RoMa pipeline's render step call this
   immediately after their own `render_video()` call — so **yes, manual
   calibration renders get NVENC-compressed too**, exactly like RoMa
   renders.

**Concurrency cap:** consumer NVIDIA (GeForce) cards cap simultaneous NVENC
hardware-encode sessions at the driver level (roughly 3–8 depending on
driver/patch) regardless of VRAM headroom — unrelated to how many videos are
rendering at once. `NVENC_MAX_CONCURRENT = 3` lock files under
`shared/.nvenc_locks/` (flock-based, safe if a process dies mid-encode)
serialize access across whatever processes are compressing at the same time,
so a burst of renders finishing together doesn't blow past the session cap.

**Failure is non-fatal.** If `ffmpeg` isn't on `PATH`, or the NVENC pass
fails for any reason (no NVENC-capable GPU/driver, session cap already in
use elsewhere), a warning is logged and the raw `mp4v` file is kept as-is —
nothing is lost, the file is just bigger than the NVENC version would have
been.

**How to check what actually happened:** the codec `render_video()` itself
reports (`render_core._get_video_writer_codec()`) always prints `MPEG-4
(mp4v)` — that's the overlay-pass codec, and does **not** reflect whether
compression ran afterward. Check the render log instead, for one of:
- `Compressed (NVENC h264, ...)` — succeeded.
- `WARNING: ffmpeg not found on PATH` — install ffmpeg with NVENC support
  and put it on `PATH`.
- A `subprocess.CalledProcessError` from the NVENC step — usually no
  NVENC-capable GPU/driver, or the `NVENC_MAX_CONCURRENT=3` session cap is
  already in use by other renders on the same GPU.

**Output location note:** the default output directory
(`render_core.OUTPUT_BASE_DIR`) points at the network share, not a local
folder — that's expected behavior, not a bug. Pass `--output-dir` (manual
side) to redirect elsewhere if the share is slow or unavailable.
