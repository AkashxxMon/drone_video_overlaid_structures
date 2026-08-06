# Video Rendering & Test Clip Guide

## Current Behavior

### 1. Video Encoding
- **File**: `render_core.py`
- The per-frame overlay pass (`_get_video_writer_codec`) always writes
  software `mp4v` via plain `cv2.VideoWriter` -- **no GPU acceleration at
  this stage.** An earlier version of this doc described a planned
  `FFmpegWriter` class doing GPU encoding at this step; that was never built,
  and the doc previously (and wrongly) described it as already working.
- That raw `mp4v` file is then **re-encoded via a separate GPU pass**:
  `compress_video_nvenc()` runs `ffmpeg -hwaccel cuda ... -c:v h264_nvenc`
  right after `cv2.VideoWriter` finishes (GPU decode *and* encode), replacing
  the mp4v original with a much smaller H.264 file. Called from
  `manual_calibration/batch_render.py` and `roma_dashboard/render_one.py`
  after every render. Concurrent NVENC sessions across processes are capped
  at `NVENC_MAX_CONCURRENT=3` via flock-based lock files in `.nvenc_locks/`
  (consumer GeForce cards cap simultaneous hardware-encode sessions at the
  driver level, independent of VRAM). If `ffmpeg` isn't on `PATH`, or the
  NVENC pass fails for any reason, it logs a warning and leaves the original
  `mp4v` file in place rather than failing the render.

### 2. Test Clip Support
- **Files**: `render_core.py`, `batch_render.py`
- `max_duration_s` parameter on `render_video()` / `render_position_only()`
  renders only the first N seconds, for quick iteration.

### 3. Output Directory
- **Files**: `render_core.py`, `batch_render.py`, `server.py`
- Default output location is `render_core.OUTPUT_BASE_DIR`, which currently
  points at the network share (`\\145.145.51.51\...\01. Andal - Dankuni\`) --
  **not** a local directory. Override per-run with `--output-dir` in
  `batch_render.py` (e.g. a local path) if the network share is slow or
  unavailable.
- `get_output_path()` creates the target directory if it doesn't exist.

## Test Commands

### Render First 25 Seconds of Each Video

```bash
python batch_render.py --test-clip 25
```

### Full Batch Render (resumes from CSV `rendered` flag)

```bash
python batch_render.py
```

Rows already marked `rendered` in the CSV are skipped.

### Custom Output Directory

```bash
python batch_render.py --test-clip 25 --output-dir "D:\local_output"
```

## Performance Notes

The per-frame overlay pass is software `mp4v` regardless of GPU availability
-- expect its time to scale with frame count and overlay complexity (DEM
lookups, tie-point drawing), not GPU compute. The separate NVENC re-encode
pass afterward (`compress_video_nvenc`) is where the GPU actually helps:
NVENC hardware encode is significantly faster than a CPU H.264 re-encode
would be, and produces a much smaller file at the same visual quality than
the raw `mp4v` intermediate. To confirm the writer stage's codec:

```python
import render_core
fourcc, codec_name = render_core._get_video_writer_codec()
print(f"Using: {codec_name}")
```

This always prints `MPEG-4 (mp4v)` -- that's expected; it does not reflect
whether the NVENC re-encode pass actually ran. Check the render log for a
`Compressed (NVENC h264, ...)` line (success) or a `WARNING: ffmpeg not
found on PATH` / NVENC failure warning (skipped, raw mp4v kept) instead.

## Troubleshooting

### Files Still Going to Network Path
This is the default behavior (see "Output Directory" above), not a bug.
Pass `--output-dir` to redirect elsewhere.

### NVENC compression skipped / render stayed large
Check the render log for one of:
- `WARNING: ffmpeg not found on PATH` -- install ffmpeg (with NVENC support
  built in) and make sure it's on `PATH`.
- A `subprocess.CalledProcessError` from the NVENC step -- usually no
  NVENC-capable GPU/driver on this machine, or `NVENC_MAX_CONCURRENT=3`
  concurrent sessions already in use elsewhere on the same GPU (check for
  other render processes). Either way, the raw `mp4v` render is left in
  place untouched, so nothing is lost -- it's just bigger than the
  NVENC-compressed version would have been.
