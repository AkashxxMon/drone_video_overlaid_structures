# Video Rendering & Test Clip Guide

## Current Behavior

### 1. Video Encoding
- **File**: `render_core.py` (`_get_video_writer_codec`)
- All rendering uses OpenCV's software `mp4v` encoder.
- **There is no GPU/NVENC encoding path implemented.** An earlier version of
  this doc described a planned `FFmpegWriter` with NVIDIA NVENC support --
  that was never built; this doc previously described it as already working,
  which was wrong. If GPU-accelerated encoding is needed later, it would
  require adding an FFmpeg subprocess pipe (or `cv2.VideoWriter` with a
  CUDA-enabled OpenCV build) in place of the current `cv2.VideoWriter_fourcc`
  call.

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

Software `mp4v` encoding is the only path today. As a rough baseline on a
1080p/30fps clip, expect encoding time to scale with frame count and overlay
complexity (DEM lookups, tie-point drawing) rather than being GPU-bound.

If GPU encoding is added in the future, verify it with:

```python
import render_core
fourcc, codec_name = render_core._get_video_writer_codec()
print(f"Using: {codec_name}")
```

Today this always prints `Software mp4v`.

## Troubleshooting

### Files Still Going to Network Path
This is the default behavior (see "Output Directory" above), not a bug.
Pass `--output-dir` to redirect elsewhere.
