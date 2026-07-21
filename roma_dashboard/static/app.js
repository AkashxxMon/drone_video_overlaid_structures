const PARAM_KEYS = ['dyaw', 'dpitch', 'droll', 'de', 'dn', 'du'];
const ANGLE_KEYS = ['dyaw', 'dpitch', 'droll'];
const POS_KEYS = ['de', 'dn', 'du'];

const state = {
  rowIdx: null,
  keyframes: [],
  status: 'idle',
  pollTimer: null,
};

function $(id) { return document.getElementById(id); }

// ---- controls: keep slider <-> number pairs in sync ------------------------
function linkSliderNumber(sliderId, numberId, onChange) {
  const slider = $(sliderId), number = $(numberId);
  slider.addEventListener('input', () => { number.value = slider.value; onChange(); });
  number.addEventListener('input', () => { slider.value = number.value; onChange(); });
}

function getToggles() {
  return Object.fromEntries(PARAM_KEYS.map(k => [k, $('toggle_' + k).checked]));
}

function getGates() {
  return { angle: parseFloat($('gateAngle').value) || 0, pos: parseFloat($('gatePos').value) || 0 };
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function isSane(rec, toggles, gates) {
  for (const k of ANGLE_KEYS) if (toggles[k] && Math.abs(rec[k]) >= gates.angle) return false;
  for (const k of POS_KEYS) if (toggles[k] && Math.abs(rec[k]) >= gates.pos) return false;
  return true;
}

// ---- live recompute (client-side, no server round trip) -------------------
function recompute() {
  const toggles = getToggles();
  const gates = getGates();
  const ok = state.keyframes.filter(r => r.status === 'ok');
  const sane = ok.filter(r => isSane(r, toggles, gates));

  const correction = {};
  for (const k of PARAM_KEYS) {
    const el = $('sum_' + k);
    const value = toggles[k] && sane.length ? median(sane.map(r => r[k])) : 0;
    correction[k] = value;
    if (!toggles[k]) { el.textContent = 'off'; el.style.color = '#6d7580'; continue; }
    el.style.color = '#8ab4f8';
    el.textContent = sane.length ? value.toFixed(3) : '-';
  }
  $('sampleCount').textContent = `(${sane.length} of ${ok.length} ok, ${state.keyframes.length} attempted)`;

  state.currentCorrection = correction;
  state.currentToggles = toggles;
  state.currentGates = gates;
  state.currentOkCount = ok.length;
  state.currentSaneCount = sane.length;

  renderTable(toggles, gates, sane);
}

function renderTable(toggles, gates, saneSet) {
  const saneFrames = new Set(saneSet.map(r => r.frame));
  const tbody = document.querySelector('#kfTable tbody');
  tbody.innerHTML = '';
  for (const r of [...state.keyframes].sort((a, b) => a.frame - b.frame)) {
    const tr = document.createElement('tr');
    const isOk = r.status === 'ok';
    const gateOk = isOk && saneFrames.has(r.frame);
    tr.className = (isOk ? 'status-ok' : 'status-bad') + (isOk && !gateOk ? ' gate-fail' : '');
    const cell = (v) => `<td>${v === undefined || v === null ? '-' : v}</td>`;
    tr.innerHTML = cell(r.frame) + cell(r.t_s) + `<td class="status">${r.status}</td>` +
      `<td class="gate">${isOk ? (gateOk ? 'pass' : 'reject') : '-'}</td>` +
      cell(r.n_valid) + cell(r.n_inliers) + cell(r.rms_px) +
      PARAM_KEYS.map(k => cell(isOk ? r[k] : undefined)).join('');
    tr.addEventListener('click', () => showPreview(r.frame));
    tbody.appendChild(tr);
  }
}

// ---- keyframe image preview -------------------------------------------------
function showPreview(frame) {
  if (state.rowIdx === null) return;
  const img = $('previewImg');
  img.src = `/api/keyframe_image/${state.rowIdx}/${frame}/matches.jpg?t=${Date.now()}`;
  img.classList.add('show');
  $('previewHint').textContent = `frame ${frame} -- matches.jpg (green = inlier, red = outlier)`;
}

// ---- row list ---------------------------------------------------------------
async function loadRows() {
  const res = await fetch('/api/rows');
  const rows = await res.json();
  const sel = $('rowSelect');
  sel.innerHTML = '';
  for (const r of rows) {
    const opt = document.createElement('option');
    opt.value = r.index;
    const ok = r.video_exists && r.srt_found;
    opt.textContent = `${r.index}: ${r.name}${ok ? '' : '  (missing video/SRT)'}`;
    opt.disabled = !ok;
    sel.appendChild(opt);
  }
}

// ---- run / stop ---------------------------------------------------------------
async function startRun() {
  const rowIdx = parseInt($('rowSelect').value);
  if (Number.isNaN(rowIdx)) return;
  state.rowIdx = rowIdx;
  state.keyframes = [];
  recompute();

  const body = {
    row_idx: rowIdx,
    n_keyframes: parseInt($('nKeyframesNum').value),
    tie_points: parseInt($('tiePointsNum').value),
  };
  const res = await fetch('/api/run', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json();
    alert(err.error || 'failed to start run');
    return;
  }
  $('btnRun').disabled = true;
  $('btnStop').disabled = false;
  poll();
}

async function stopRun() {
  await fetch('/api/stop', { method: 'POST' });
}

async function poll() {
  const res = await fetch('/api/status');
  const data = await res.json();
  state.keyframes = data.keyframes || [];
  state.status = data.status;
  if (data.row_idx !== null && data.row_idx !== undefined) {
    state.rowIdx = data.row_idx;
    const sel = $('rowSelect');
    if (sel.value !== String(data.row_idx)) sel.value = String(data.row_idx);
  }

  $('runStatus').textContent = data.status;
  const total = data.total_keyframes || 0;
  const cur = data.current || 0;
  $('progressFill').style.width = total ? `${(100 * cur / total).toFixed(0)}%` : '0%';
  $('progressLabel').textContent = total ? `${cur} / ${total} keyframes` : '';
  $('logBox').textContent = (data.log_tail || []).join('\n') || 'idle';

  recompute();

  const running = data.status === 'running' || data.status === 'starting';
  $('btnRun').disabled = running;
  $('btnStop').disabled = !running;

  if (running) {
    state.pollTimer = setTimeout(poll, 1200);
  } else {
    clearTimeout(state.pollTimer);
  }
}

// ---- save result / render ---------------------------------------------------------------
function currentVideoName() {
  const sel = $('rowSelect');
  const opt = sel.selectedOptions[0];
  return opt ? opt.textContent.replace(/^\d+:\s*/, '').replace(/\s*\(missing.*\)$/, '') : '';
}

async function saveResult() {
  if (state.rowIdx === null || !state.currentCorrection) { alert('load/run a video first'); return; }
  const body = {
    name: currentVideoName(),
    correction: state.currentCorrection,
    toggles: state.currentToggles,
    n_keyframes: parseInt($('nKeyframesNum').value),
    tie_points: parseInt($('tiePointsNum').value),
    sane_angle_deg: state.currentGates.angle,
    sane_pos_m: state.currentGates.pos,
    n_ok: state.currentOkCount,
    n_sane: state.currentSaneCount,
  };
  const res = await fetch('/api/save_result', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  const data = await res.json();
  if (res.ok) alert(`Saved to ${data.path}`);
  else alert(data.error || 'save failed');
}

async function renderVideo() {
  if (state.rowIdx === null || !state.currentCorrection) { alert('load/run a video first'); return; }
  const res = await fetch('/api/render', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ row_idx: state.rowIdx, correction: state.currentCorrection }),
  });
  if (!res.ok) {
    const err = await res.json();
    alert(err.error || 'failed to start render');
    return;
  }
  $('btnRender').disabled = true;
  pollRender();
}

async function pollRender() {
  const res = await fetch('/api/render_status');
  const data = await res.json();
  $('renderStatus').textContent = `render: ${data.status}`;
  $('renderResult').textContent = data.status === 'done' ? `-> ${data.output_path}`
    : data.status === 'error' ? `error: ${data.error}` : '';

  const running = data.status === 'running';
  $('btnRender').disabled = running;

  if (running) {
    setTimeout(pollRender, 1500);
  }
}

// ---- wiring ---------------------------------------------------------------
async function init() {
  await loadRows();  // must finish before poll() tries to select the active row
  linkSliderNumber('tiePoints', 'tiePointsNum', () => {});
  linkSliderNumber('nKeyframes', 'nKeyframesNum', () => {});
  for (const k of PARAM_KEYS) $('toggle_' + k).addEventListener('change', recompute);
  $('gateAngle').addEventListener('input', recompute);
  $('gatePos').addEventListener('input', recompute);
  $('btnRun').addEventListener('click', startRun);
  $('btnStop').addEventListener('click', stopRun);
  $('btnSave').addEventListener('click', saveResult);
  $('btnRender').addEventListener('click', renderVideo);
  recompute();
  poll();
}

init();
