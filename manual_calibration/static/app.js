/* Video calibration dashboard frontend.
 *
 * Left pane: a LIVE overlay preview -- frame-accurate video frames
 * (server-decoded JPEG, with the geojson overlay burned in at the current
 * offsets) on a pan/zoom canvas. Right pane: a Leaflet reference map (Google
 * satellite tiles + the overlay geojson layers + the SRT flight track) whose
 * position marker is kept in sync with whatever frame is showing, using that
 * frame's own SRT lat/lon.
 *
 * Top offset bar: the single source of truth for yaw/pitch/roll/east/north/
 * up -- drives the live preview and both Generate actions. Videos are picked
 * from the CSV video list in the footer, not by dragging files in: click a
 * row to load it, tune the offsets by eye, then "Save & next" persists this
 * row's offsets back into the CSV and loads the next not-yet-loadable... no,
 * the next LOADABLE row automatically. Once every row is done, "Generate all
 * videos" batch-renders the whole list using each row's saved offsets.
 */

"use strict";

const $ = (id) => document.getElementById(id);

const OFFSET_KEYS = ["yaw_offset_deg", "pitch_offset_deg", "roll_offset_deg",
                     "pos_offset_east_m", "pos_offset_north_m", "pos_offset_up_m"];
const OFFSET_INPUT_IDS = { yaw_offset_deg: "offYaw", pitch_offset_deg: "offPitch", roll_offset_deg: "offRoll",
                           pos_offset_east_m: "offEast", pos_offset_north_m: "offNorth", pos_offset_up_m: "offUp" };

const state = {
  cfg: null,
  frame: 0,
  rows: [],
  sortKey: "index",
  sortDir: 1, // 1 = ascending, -1 = descending
  currentRowIndex: null,
  offset: { yaw_offset_deg: 0, pitch_offset_deg: 0, roll_offset_deg: 0,
            pos_offset_east_m: 0, pos_offset_north_m: 0, pos_offset_up_m: 0 },
  // canvas view transform: screen = (world - view) * scale
  scale: 0.3, viewX: 0, viewY: 0,
  frameImg: new Image(),
  frameLoaded: false,
  selectedVidIds: new Set(),
};

const canvas = $("frameCanvas");
const ctx = canvas.getContext("2d");

/* ---------------- boot ---------------- */

async function boot() {
  await loadRows();
  state.cfg = await (await fetch("/api/config")).json();
  if (state.cfg.error) {
    setStatus(state.cfg.error, true);
    return;
  }
  state.currentRowIndex = state.cfg.row_index;
  applyConfig();

  initMap();
  initCanvas();
  initControls();

  const rowInfo = state.rows.find((r) => r.index === state.currentRowIndex);
  setOffsets((rowInfo && rowInfo.offsets) || {});
  renderRowsTable();
  await showFrame(0, true);
}

function applyConfig() {
  $("videoName").textContent =
    `${state.cfg.video_name}  (${state.cfg.width}x${state.cfg.height} @ ${state.cfg.fps.toFixed(2)}fps, ` +
    `${state.cfg.total_frames} frames)  [row ${state.cfg.row_index}]`;
  $("frameInput").max = state.cfg.total_frames - 1;
  $("frameSlider").max = state.cfg.total_frames - 1;
}

function setStatus(msg, warn) {
  const el = $("loadStatus");
  el.textContent = msg;
  el.style.color = warn ? "#e5c07b" : "";
}

/* ---------------- CSV video list ---------------- */

async function loadRows() {
  state.rows = await (await fetch("/api/rows")).json();
  renderRowsTable();
  updateGenerateButtonVisibility();
}

function updateGenerateButtonVisibility() {
  // "Generate all videos" only makes sense once every calibratable row
  // (has both a video and an SRT) has saved offsets -- otherwise the batch
  // would silently render some rows with raw, uncorrected telemetry.
  const calibratable = state.rows.filter((r) => r.video_exists && r.srt_found);
  const allDone = calibratable.length > 0 && calibratable.every((r) => r.has_offsets);
  $("btnGenerate").style.display = allDone ? "" : "none";
  $("btnGenerateSelected").style.display = state.selectedVidIds.size > 0 ? "" : "none";
}

function sortedRows() {
  const key = state.sortKey, dir = state.sortDir;
  const val = (r) => {
    if (OFFSET_KEYS.includes(key)) return +(r.offsets && r.offsets[key]) || 0;
    switch (key) {
      case "vid_id": {
        const n = parseFloat(r.vid_id);
        return Number.isNaN(n) ? (r.vid_id || "") : n;
      }
      case "name": return r.name || "";
      case "video_exists": return r.video_exists ? 1 : 0;
      case "srt_found": return r.srt_found ? 1 : 0;
      case "index":
      default: return r.index;
    }
  };
  return [...state.rows].sort((a, b) => {
    const va = val(a), vb = val(b);
    if (va < vb) return -1 * dir;
    if (va > vb) return 1 * dir;
    return a.index - b.index; // stable tiebreak
  });
}

function updateSortHeaders() {
  document.querySelectorAll("#rowsTable thead th[data-sort]").forEach((th) => {
    th.classList.toggle("sort-active", th.dataset.sort === state.sortKey);
    th.dataset.sortDir = th.dataset.sort === state.sortKey ? (state.sortDir === 1 ? "asc" : "desc") : "";
  });
}

function renderRowsTable() {
  updateSortHeaders();
  const tb = $("rowsTable").querySelector("tbody");
  tb.innerHTML = "";
  sortedRows().forEach((r) => {
    const tr = document.createElement("tr");
    if (r.index === state.currentRowIndex) tr.classList.add("row-current");
    const offsetCls = r.has_offsets ? "row-ok" : "row-muted";
    const offsetCells = OFFSET_KEYS.map((k) =>
      `<td class="${offsetCls}">${(+((r.offsets || {})[k]) || 0).toFixed(2)}</td>`).join("");
    const checked = state.selectedVidIds.has(String(r.vid_id)) ? "checked" : "";
    tr.innerHTML =
      `<td><input type="checkbox" class="row-select" ${checked}></td>` +
      `<td>${r.index}</td><td>${r.vid_id ?? ""}</td><td>${r.name}</td>` +
      `<td class="${r.video_exists ? "row-ok" : "row-bad"}">${r.video_exists ? "OK" : "missing"}</td>` +
      `<td class="${r.srt_found ? "row-ok" : "row-bad"}">${r.srt_found ? "OK" : "missing"}</td>` +
      offsetCells;
    tr.querySelector(".row-select").addEventListener("click", (e) => {
      e.stopPropagation();
      const vidId = String(r.vid_id);
      if (e.target.checked) state.selectedVidIds.add(vidId);
      else state.selectedVidIds.delete(vidId);
      updateGenerateButtonVisibility();
    });
    tr.addEventListener("click", () => loadRow(r.index));
    tb.appendChild(tr);
  });
}

async function loadRow(idx) {
  setStatus(`loading row ${idx}...`);
  const res = await (await fetch(`/api/rows/${idx}/load`, { method: "POST" })).json();
  if (res.error) {
    setStatus(`row ${idx}: ${res.error}`, true);
    return;
  }
  state.cfg = res;
  state.currentRowIndex = res.row_index;
  applyConfig();
  loadLayers();
  loadTrack();
  map.setView(res.center, 15);
  renderRowsTable();
  setOffsets(res.calibration || {});
  setStatus(`loaded "${res.video_name}"`);
  await showFrame(0, true);
}

/* ---------------- manual offset bar ---------------- */

function setOffsets(vals) {
  OFFSET_KEYS.forEach((k) => {
    state.offset[k] = +(vals[k] || 0);
    $(OFFSET_INPUT_IDS[k]).value = state.offset[k];
  });
  refreshPreview();
}

function readOffsetsFromInputs() {
  OFFSET_KEYS.forEach((k) => { state.offset[k] = parseFloat($(OFFSET_INPUT_IDS[k]).value) || 0; });
}

function offsetQuery() {
  return new URLSearchParams(state.offset).toString();
}

let previewThrottle = null;
function refreshPreview() {
  if (previewThrottle) return;
  previewThrottle = setTimeout(() => { previewThrottle = null; }, 150);
  showFrame(state.frame, false);
}

/* ---------------- map (reference only -- synced to current frame) ------ */

let map, trackLayer, posMarker;
let layerGroups = []; // one persistent L.layerGroup per state.cfg.layers entry

function initMap() {
  map = L.map("map", { maxZoom: 22 }).setView(state.cfg.center, 15);

  const google = L.tileLayer("https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}", {
    maxZoom: 22, maxNativeZoom: 20, attribution: "Google" });
  const googleHybrid = L.tileLayer("https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}", {
    maxZoom: 22, maxNativeZoom: 20, attribution: "Google" });
  const esri = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 22, maxNativeZoom: 19, attribution: "Esri" });
  google.addTo(map);

  const overlays = {};
  layerGroups = state.cfg.layers.map((l, i) => {
    const grp = L.layerGroup().addTo(map);
    overlays[`<span style="color:${l.color}">&#9632;</span> ${l.name}`] = grp;
    return grp;
  });

  L.control.layers(
    { "Google satellite": google, "Google hybrid": googleHybrid, "Esri imagery": esri },
    overlays, { collapsed: true }).addTo(map);

  posMarker = L.circleMarker(state.cfg.center, {
    radius: 8, color: "#00e5ff", weight: 2, fillColor: "#00e5ff", fillOpacity: 0.9 }).addTo(map);

  loadLayers();
  loadTrack();
}

function loadLayers() {
  // /api/layer/<i> crops each geojson layer to the CURRENTLY loaded video's
  // flight-track bbox -- so this must re-fetch on every row switch, not just
  // once at boot, or a row far from the first-loaded one shows nothing.
  state.cfg.layers.forEach((l, i) => {
    const grp = layerGroups[i];
    if (!grp) return;
    grp.clearLayers();
    fetch(`/api/layer/${i}`).then(r => r.json()).then(gj => {
      L.geoJSON(gj, {
        style: { color: l.color, weight: 2, opacity: 0.9 },
        pointToLayer: (f, latlng) =>
          L.circleMarker(latlng, { radius: 3, color: l.color, weight: 1, fillOpacity: 0.8 })
            .bindTooltip((f.properties && (f.properties.Name || f.properties.name)) || ""),
      }).addTo(grp);
    });
  });
}

function loadTrack() {
  fetch("/api/track").then(r => r.json()).then(pts => {
    if (trackLayer) map.removeLayer(trackLayer);
    trackLayer = L.polyline(pts, { color: "#ff9800", weight: 2, dashArray: "6 4" }).addTo(map);
    map.fitBounds(trackLayer.getBounds().pad(0.15));
  });
}

function updateMapPosition(lat, lon) {
  if (!map || !posMarker) return;
  const latlng = [lat, lon];
  posMarker.setLatLng(latlng);
  if (!map.getBounds().contains(latlng)) map.panTo(latlng, { animate: false });
}

/* ---------------- canvas frame viewer ---------------- */

function initCanvas() {
  const resize = () => {
    canvas.width = canvas.clientWidth * devicePixelRatio;
    canvas.height = canvas.clientHeight * devicePixelRatio;
    draw();
  };
  new ResizeObserver(resize).observe(canvas);
  resize();

  let dragging = false, lastX = 0, lastY = 0;

  canvas.addEventListener("mousedown", (e) => {
    dragging = true; lastX = e.offsetX; lastY = e.offsetY;
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const r = canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    state.viewX -= (x - lastX) / state.scale;
    state.viewY -= (y - lastY) / state.scale;
    lastX = x; lastY = y;
    draw();
  });
  window.addEventListener("mouseup", () => { dragging = false; });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = canvas.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const wx = mx / state.scale + state.viewX;
    const wy = my / state.scale + state.viewY;
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    state.scale = Math.min(8, Math.max(0.05, state.scale * factor));
    state.viewX = wx - mx / state.scale;
    state.viewY = wy - my / state.scale;
    draw();
  }, { passive: false });
}

async function showFrame(n, fit) {
  n = Math.max(0, Math.min(n, state.cfg.total_frames - 1));
  state.frame = n;
  $("frameInput").value = n;
  $("frameSlider").value = n;
  state.frameLoaded = false;
  await new Promise((res) => {
    state.frameImg.onload = res;
    state.frameImg.src = `/api/preview/${n}?${offsetQuery()}&t=${Date.now() & 0xffff}`;
  });
  state.frameLoaded = true;

  const rec = await (await fetch(`/api/srt/${n}`)).json();
  $("frameLabel").textContent =
    `t=${(n / state.cfg.fps).toFixed(2)}s | yaw ${rec.yaw?.toFixed(1)} pitch ${rec.pitch?.toFixed(1)} | ${rec.lat.toFixed(6)}, ${rec.lon.toFixed(6)}`;
  updateMapPosition(rec.lat, rec.lon);

  if (fit) fitView();
  draw();
}

function fitView() {
  const s = Math.min(canvas.width / state.cfg.width, canvas.height / state.cfg.height);
  state.scale = s;
  state.viewX = (state.cfg.width - canvas.width / s) / 2;
  state.viewY = (state.cfg.height - canvas.height / s) / 2;
}

function draw() {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (!state.frameLoaded && !state.frameImg.complete) return;
  ctx.setTransform(state.scale, 0, 0, state.scale, -state.viewX * state.scale, -state.viewY * state.scale);
  try { ctx.drawImage(state.frameImg, 0, 0, state.cfg.width, state.cfg.height); } catch (_) {}
}

/* ---------------- actions ---------------- */

function initControls() {
  document.querySelectorAll("#rowsTable thead th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.sort;
      if (state.sortKey === key) {
        state.sortDir *= -1;
      } else {
        state.sortKey = key;
        state.sortDir = 1;
      }
      renderRowsTable();
    });
  });

  $("btnGo").onclick = () => showFrame(parseInt($("frameInput").value || "0", 10), false);
  $("frameInput").addEventListener("keydown", (e) => { if (e.key === "Enter") $("btnGo").click(); });
  $("btnPrev").onclick = () => showFrame(state.frame - 1, false);
  $("btnNext").onclick = () => showFrame(state.frame + 1, false);
  $("btnResetView").onclick = () => { fitView(); draw(); };

  // scrub slider: update the live preview at a throttled rate while
  // dragging (fetching a fresh native-4K JPEG per pixel of drag would
  // flood the server), then always fetch the exact final frame on release.
  let sliderThrottle = null;
  $("frameSlider").addEventListener("input", (e) => {
    const n = parseInt(e.target.value, 10);
    $("frameInput").value = n;
    if (sliderThrottle) return;
    sliderThrottle = setTimeout(() => { sliderThrottle = null; }, 120);
    showFrame(n, false);
  });
  $("frameSlider").addEventListener("change", (e) => showFrame(parseInt(e.target.value, 10), false));

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.key === "ArrowLeft") showFrame(state.frame - (e.shiftKey ? 30 : 1), false);
    if (e.key === "ArrowRight") showFrame(state.frame + (e.shiftKey ? 30 : 1), false);
  });

  // Manual offset bar: the live preview + both Generate actions always read
  // from state.offset. "input" gives a throttled live preview while typing/
  // using the spinner; "change" (fires on blur/Enter) always forces one
  // final unthrottled fetch, so a value landing inside the throttle window
  // is never left stale.
  OFFSET_KEYS.forEach((k) => {
    const el = $(OFFSET_INPUT_IDS[k]);
    el.addEventListener("input", () => { readOffsetsFromInputs(); refreshPreview(); });
    el.addEventListener("change", () => { readOffsetsFromInputs(); showFrame(state.frame, false); });
  });
  $("btnResetOffsets").onclick = () => setOffsets({});

  $("selectAllRows").addEventListener("change", (e) => {
    if (e.target.checked) state.rows.forEach((r) => state.selectedVidIds.add(String(r.vid_id)));
    else state.selectedVidIds.clear();
    renderRowsTable();
    updateGenerateButtonVisibility();
  });

  $("btnSave").onclick = async () => {
    if (state.currentRowIndex === null) return;
    const res = await (await fetch(`/api/rows/${state.currentRowIndex}/save`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ calibration: state.offset }),
    })).json();
    if (res.error) { $("genLog").textContent = res.error; return; }
    const savedIndex = state.currentRowIndex;
    await loadRows();
    if (res.next_index === null || res.next_index === undefined) {
      $("genLog").textContent = `saved row ${savedIndex} -- that was the last loadable row. Ready to "Generate all videos".`;
      return;
    }
    $("genLog").textContent = `saved row ${savedIndex} -> loading row ${res.next_index}...`;
    await loadRow(res.next_index);
  };

  $("btnGenerateFrame").onclick = async () => {
    $("genLog").textContent = "rendering frame...";
    const res = await (await fetch("/api/generate_frame", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frame: state.frame, calibration: state.offset }),
    })).json();
    $("genLog").textContent = res.error ? res.error : `frame saved -> ${res.output}`;
  };

  $("btnGenerate").onclick = async () => {
    const res = await (await fetch("/api/generate", { method: "POST" })).json();
    if (res.error) { $("genLog").textContent = res.error; return; }
    $("genLog").textContent = "batch generation started -- rendering every CSV row...";
    pollGeneration();
  };

  $("btnGenerateSelected").onclick = async () => {
    const vidIds = [...state.selectedVidIds];
    const res = await (await fetch("/api/generate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ vid_ids: vidIds }),
    })).json();
    if (res.error) { $("genLog").textContent = res.error; return; }
    $("genLog").textContent = `batch generation started -- rendering ${vidIds.length} selected row(s)...`;
    pollGeneration();
  };
}

async function pollGeneration() {
  const st = await (await fetch("/api/generate/status")).json();
  $("genLog").textContent =
    `${st.running ? "RUNNING" : `DONE (exit ${st.returncode})`}  ${st.elapsed_s ?? "?"}s elapsed\n` +
    st.log_tail.join("\n");
  if (st.running) setTimeout(pollGeneration, 2500);
}

/* ---------------- draggable panel resizers ----------------
 * Each handle sits between two flex siblings sharing a common parent.
 * Dragging sets an explicit pixel flex-basis on `target` (growing right/down
 * shrinks it if `invert` is set -- used when the handle is on the LEADING
 * edge of the panel it's meant to control, e.g. the Generation panel is
 * flex 0 0 Npx but its handle is on its LEFT, so dragging right should
 * shrink it, not grow it).
 */
function initResizer(handleId, targetId, axis, invert, onResize) {
  const handle = $(handleId), target = $(targetId);
  if (!handle || !target) return;
  let dragging = false, startPos = 0, startSize = 0;

  const minSize = 80;

  handle.addEventListener("mousedown", (e) => {
    dragging = true;
    startPos = axis === "x" ? e.clientX : e.clientY;
    startSize = axis === "x" ? target.getBoundingClientRect().width : target.getBoundingClientRect().height;
    handle.classList.add("resizing");
    document.body.style.userSelect = "none";
    e.preventDefault();
  });

  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const pos = axis === "x" ? e.clientX : e.clientY;
    let delta = pos - startPos;
    if (invert) delta = -delta;
    const size = Math.max(minSize, startSize + delta);
    target.style.flex = `0 0 ${size}px`;
    if (onResize) onResize();
  });

  window.addEventListener("mouseup", () => {
    if (!dragging) return;
    dragging = false;
    handle.classList.remove("resizing");
    document.body.style.userSelect = "";
    if (onResize) onResize();
  });
}

function initResizers() {
  // videoPane <-> mapPane: handle controls videoPane's width directly
  // (handle is on videoPane's trailing/right edge). The canvas re-sizes
  // itself via its own ResizeObserver; Leaflet's map does not auto-detect
  // container resizes, so it needs an explicit invalidateSize() call.
  initResizer("mainResizer", "videoPane", "x", false, () => { if (map) map.invalidateSize(); });

  // rowListWrap <-> resultWrap: resultWrap is flex:0 0 Npx with its handle
  // on its LEADING/left edge, so dragging right (positive delta) should
  // shrink it, not grow it -- invert=true.
  initResizer("footerColResizer", "resultWrap", "x", true);

  // main <-> footer (overall height): handle sits on footer's TOP edge.
  // footer is flex:0 0 Npx; dragging the handle DOWN moves that top edge
  // down, which shrinks footer's remaining height (and grows main by the
  // same amount) -- so footer's size tracks the NEGATIVE of the drag delta.
  initResizer("footerResizer", "footer", "y", true, () => {
    window.dispatchEvent(new Event("resize"));
    if (map) map.invalidateSize();
  });
}

boot().then(initResizers);
