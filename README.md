# Video Calibration Dashboard

Local tool for the Dankuni-Andal corridor: tune a per-video 6-DOF offset
(yaw/pitch/roll/east/north/up) against a live chainage/boundary overlay
preview, save it into the video list CSV, then batch-render every video with
its saved offset and a shared intro title card.

## Setup

1. Python 3.10+
2. `pip install -r requirements.txt` (Flask, OpenCV, NumPy, Pillow)
3. Windows only -- the intro title card renders with `C:\Windows\Fonts\segoeui.ttf` / `segoeuib.ttf`
4. Needs SMB access to `\\145.145.53.17\Survey_data\...` (that's where the videos/SRTs/outputs actually live; only the CSV, geojsons, and code are local to this folder)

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
