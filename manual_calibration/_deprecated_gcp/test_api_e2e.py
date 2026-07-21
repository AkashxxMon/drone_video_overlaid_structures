"""End-to-end test through the running server's HTTP API: synthesize GCPs
from a known perturbed pose and verify /api/calibrate recovers it."""
import json
import math
import urllib.request

import numpy as np

from calib import overlay

BASE = "http://127.0.0.1:5099"

cfg = json.loads(urllib.request.urlopen(f"{BASE}/api/config").read())
W, H = cfg["width"], cfg["height"]

records = overlay.parse_srt(overlay.SRT_PATH)
FRAME = 1500
rec = dict(records[FRAME + 1])

TRUE = {'dyaw': -1.2, 'dpitch': +0.4, 'droll': -0.2, 'de': -5.0, 'dn': +8.0, 'du': 0.0}
m_lon = 111320.0 * math.cos(math.radians(rec['lat']))
true_rec = dict(rec)
true_rec['yaw'] += TRUE['dyaw']; true_rec['pitch'] += TRUE['dpitch']; true_rec['roll'] += TRUE['droll']
true_rec['lat'] += TRUE['dn'] / 111320.0
true_rec['lon'] += TRUE['de'] / m_lon
terrain = true_rec['abs_alt'] - true_rec['rel_alt']

D, U, R = overlay.camera_basis(true_rec['yaw'], true_rec['pitch'], true_rec['roll'])
fwd_h = np.array([D[0], D[1], 0.0]); fwd_h /= np.linalg.norm(fwd_h)
right_h = np.array([fwd_h[1], -fwd_h[0], 0.0])

pairs = []
for dist, side in [(70, -50), (100, 45), (130, -85), (170, 95), (220, -25), (280, 70)]:
    e, n = (dist * fwd_h + side * right_h)[:2]
    lat = true_rec['lat'] + n / 111320.0
    lon = true_rec['lon'] + e / m_lon
    px = overlay.project_point(true_rec, lon, lat, terrain, W, H, 36.0)
    if px and 0 <= px[0] <= W and 0 <= px[1] <= H:
        pairs.append({'frame': FRAME, 'px': round(px[0], 1), 'py': round(px[1], 1),
                      'lat': lat, 'lon': lon, 'h': 0})

print(f"{len(pairs)} synthetic GCPs; POSTing to /api/calibrate ...")
req = urllib.request.Request(f"{BASE}/api/calibrate",
                             json.dumps({'pairs': pairs}).encode(),
                             {'Content-Type': 'application/json'})
res = json.loads(urllib.request.urlopen(req).read())
a = res['avg']
print(json.dumps(res['frames'][0], indent=2))
ok = (abs(a['yaw_offset_deg'] - TRUE['dyaw']) < 0.05 and
      abs(a['pitch_offset_deg'] - TRUE['dpitch']) < 0.05 and
      abs(a['roll_offset_deg'] - TRUE['droll']) < 0.05 and
      abs(a['pos_offset_east_m'] - TRUE['de']) < 0.3 and
      abs(a['pos_offset_north_m'] - TRUE['dn']) < 0.3)
print("E2E API TEST:", "PASSED" if ok else "FAILED", "| injected:", TRUE)
