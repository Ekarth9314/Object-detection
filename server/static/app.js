// VisionGuard browser client.
// The camera stays in the browser: frames go to the server over a WebSocket,
// and only JSON detections come back. Boxes, zones and alerts are drawn here.

const $ = (s) => document.querySelector(s);
const store = {
  get: (k, d) => { try { return JSON.parse(localStorage.getItem("vg:" + k)) ?? d; } catch { return d; } },
  set: (k, v) => localStorage.setItem("vg:" + k, JSON.stringify(v)),
};

const sessionId = store.get("session") || (crypto.randomUUID?.() || String(Math.random()).slice(2)).replace(/-/g, "");
store.set("session", sessionId);

const state = {
  meta: null,
  mode: store.get("mode", "assist"),
  model: store.get("model", null),
  conf: store.get("conf", 0.35),
  params: store.get("params", {}),
  calibration: store.get("calibration", null),
  useDepth: store.get("useDepth", true),
  ws: null,
  running: false,
  waiting: false,
  sentAt: 0,
  stream: null,
  facing: "environment",
  last: null,
  drawing: null, // points while drawing a zone
};

const video = $("#video");
const overlay = $("#overlay");
const ctx = overlay.getContext("2d");
const grab = document.createElement("canvas");
const SEND_WIDTH = 640;

// ------------------------------------------------------------------ boot
init();

async function init() {
  initVoice();
  bindTabs();
  bindControls();
  try {
    state.meta = await (await fetch("/api/meta")).json();
  } catch {
    setStatus("bad", "Server unreachable");
    return;
  }
  renderModes();
  renderModels();
  renderParams();
  renderCalClasses();
  document.querySelector(`.tab[data-tab="${location.hash.slice(1)}"]`)?.click();
  $("#conf").value = state.conf;
  $("#confOut").textContent = Number(state.conf).toFixed(2);
  connect();
  new ResizeObserver(() => redraw()).observe($("#stage"));
}

function setStatus(kind, text) {
  $("#status").className = "status " + (kind || "");
  $("#statusText").textContent = text;
}

// ------------------------------------------------------------------ websocket
let retry = 0;
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws?session=${sessionId}`);
  ws.binaryType = "arraybuffer";
  state.ws = ws;
  ws.onopen = () => { retry = 0; sendConfig(); };
  ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
  ws.onclose = () => {
    state.waiting = false;
    setStatus("bad", "Reconnecting…");
    setTimeout(connect, Math.min(10000, 500 * 2 ** retry++));
  };
}

function sendConfig() {
  if (state.ws?.readyState !== WebSocket.OPEN) return;
  const params = { ...state.params };
  state.ws.send(JSON.stringify({
    type: "config", mode: state.mode, confidence: Number(state.conf), model: state.model,
    params, calibration: state.calibration, use_depth: state.useDepth,
  }));
}

function onMessage(msg) {
  switch (msg.type) {
    case "hello":
      setStatus("ok", `${msg.model} · ${msg.device.startsWith("cuda") ? "GPU" : "CPU"} · ${msg.distance}`);
      break;
    case "description":
      $("#describeBtn").disabled = false;
      $("#summary").textContent = msg.text;
      speak(msg.text, true);
      break;
    case "result":
      state.waiting = false;
      state.last = msg;
      renderResult(msg);
      requestAnimationFrame(pump);
      break;
    case "calibrated":
      if (msg.ok) {
        state.calibration = { focal_px: msg.focal_px, ref_width: msg.ref_width, depth_scale: msg.depth_scale };
        store.set("calibration", state.calibration);
        $("#calMsg").textContent = msg.depth_scale
          ? `Calibrated: depth model corrected by ×${msg.depth_scale}.`
          : `Calibrated: focal length ${msg.focal_px} px.`;
        speak("Calibration done.", true);
      } else {
        $("#calMsg").textContent = msg.error;
      }
      break;
    case "config_ok":
      setStatus("ok", `${msg.model} · ${state.meta.modes.find((m) => m.name === msg.mode)?.title}`);
      break;
  }
}

// ------------------------------------------------------------------ camera
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    alert("Camera access needs HTTPS (or localhost) and a modern browser.");
    return;
  }
  stopCamera();
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facing, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (e) {
    alert("Could not open the camera: " + e.message);
    return;
  }
  video.srcObject = state.stream;
  await video.play();
  state.running = true;
  $("#stageEmpty").hidden = true;
  $("#stopBtn").disabled = false;
  state.ws?.send(JSON.stringify({ type: "reset" }));
  const title = state.meta.modes.find((m) => m.name === state.mode)?.title || "";
  speak(`${title} started.`, true);
  pump();
}

function stopCamera() {
  state.running = false;
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  video.srcObject = null;
  $("#stageEmpty").hidden = false;
  $("#stopBtn").disabled = true;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

// Send one frame, then wait for its result before sending the next.
// This keeps latency low and adapts automatically to server speed.
function pump() {
  if (!state.running || state.ws?.readyState !== WebSocket.OPEN || !video.videoWidth) return;
  if (state.waiting) {
    if (performance.now() - state.sentAt < 4000) return;
    state.waiting = false; // a result went missing; don't stall forever
  }
  const scale = Math.min(1, SEND_WIDTH / video.videoWidth);
  grab.width = Math.round(video.videoWidth * scale);
  grab.height = Math.round(video.videoHeight * scale);
  grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);
  state.waiting = true;
  state.sentAt = performance.now();
  grab.toBlob((blob) => {
    if (blob && state.ws?.readyState === WebSocket.OPEN) state.ws.send(blob);
    else state.waiting = false;
  }, "image/jpeg", 0.7);
}

// ------------------------------------------------------------------ rendering
function videoRect() {
  const r = overlay.getBoundingClientRect();
  const vw = video.videoWidth || 16, vh = video.videoHeight || 9;
  const s = Math.min(r.width / vw, r.height / vh);
  return { x: (r.width - vw * s) / 2, y: (r.height - vh * s) / 2, w: vw * s, h: vh * s, cw: r.width, ch: r.height };
}

function redraw() {
  const dpr = window.devicePixelRatio || 1;
  const r = overlay.getBoundingClientRect();
  overlay.width = Math.round(r.width * dpr);
  overlay.height = Math.round(r.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, r.width, r.height);
  const vr = videoRect();
  drawZones(vr);
  if (state.running && state.last) drawBoxes(state.last, vr);
}

function drawZones(vr) {
  const zones = state.mode === "safety" ? (state.params.safety?.zones || []) : [];
  ctx.lineWidth = 2;
  for (const z of zones) {
    ctx.beginPath();
    z.points.forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, vr.x + x * vr.w, vr.y + y * vr.h));
    ctx.closePath();
    ctx.fillStyle = "rgba(255,190,0,.15)";
    ctx.strokeStyle = "rgba(255,190,0,.9)";
    ctx.fill();
    ctx.stroke();
    const [lx, ly] = z.points[0];
    ctx.fillStyle = "rgba(255,190,0,.95)";
    ctx.font = "600 13px system-ui";
    ctx.fillText(z.name, vr.x + lx * vr.w + 4, vr.y + ly * vr.h + 16);
  }
  if (state.drawing?.length) {
    ctx.strokeStyle = "#fff";
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    state.drawing.forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, vr.x + x * vr.w, vr.y + y * vr.h));
    ctx.stroke();
    ctx.setLineDash([]);
    for (const [x, y] of state.drawing) {
      ctx.fillStyle = "#fff";
      ctx.fillRect(vr.x + x * vr.w - 3, vr.y + y * vr.h - 3, 6, 6);
    }
  }
}

function drawBoxes(res, vr) {
  const k = vr.w / res.width;
  ctx.font = "600 13px system-ui";
  for (const d of res.detections) {
    const [x1, y1, x2, y2] = d.box;
    const x = vr.x + x1 * k, y = vr.y + y1 * k, w = (x2 - x1) * k, h = (y2 - y1) * k;
    const color = d.flagged ? "#f87171" : "#34d399";
    ctx.strokeStyle = color;
    ctx.lineWidth = d.flagged ? 3 : 2;
    ctx.strokeRect(x, y, w, h);
    let label = d.cls;
    if (d.distance_m != null) label += ` ${d.truncated ? "<" : ""}${d.distance_m.toFixed(1)}m`;
    if (d.ttc_s != null) label += ` · ${d.ttc_s.toFixed(1)}s`;
    const tw = ctx.measureText(label).width + 10;
    const ty = Math.max(y, 20);
    ctx.fillStyle = color;
    ctx.fillRect(x, ty - 20, tw, 20);
    ctx.fillStyle = "#0b0f14";
    ctx.fillText(label, x + 5, ty - 6);
  }
}

function renderResult(res) {
  redraw();
  $("#mObjects").textContent = res.detections.length;
  const dists = res.detections.map((d) => d.distance_m).filter((v) => v != null);
  $("#mNearest").textContent = dists.length ? Math.min(...dists).toFixed(1) + " m" : "--";
  $("#mFps").textContent = res.fps?.toFixed(0) ?? "--";
  $("#mInfer").textContent = res.inference_ms.toFixed(0) + " ms";
  $("#summary").textContent = res.summary;
  if (res.alerts.length) handleAlerts(res.alerts);
}

// ------------------------------------------------------------------ alerts, voice, beep
let bannerTimer;
function handleAlerts(alerts) {
  const top = alerts[0];
  const banner = $("#banner");
  banner.textContent = top.message;
  banner.className = "banner " + top.level;
  banner.hidden = false;
  clearTimeout(bannerTimer);
  bannerTimer = setTimeout(() => (banner.hidden = true), 2500);

  for (const a of alerts) addFeed($("#alertFeed"), a.level, a.message, new Date().toLocaleTimeString());
  if (top.level !== "info") beep(top.level);
  if (top.speak) speak(top.message, top.level === "danger");
}

function addFeed(list, level, message, when) {
  const li = document.createElement("li");
  li.className = level;
  li.innerHTML = `<time></time><span></span>`;
  li.querySelector("time").textContent = when;
  li.querySelector("span").textContent = message;
  list.prepend(li);
  while (list.children.length > 60) list.lastChild.remove();
  return li;
}

// ---- speech ---------------------------------------------------------------
// Works around Chrome/Edge Web Speech bugs:
//  * speak() right after cancel() is silently dropped -> wait a moment;
//  * `speechSynthesis.speaking` can get stuck at true -> track our own deadline;
//  * an utterance that gets garbage-collected never finishes -> keep a reference;
//  * long sessions can leave the engine paused -> resume() periodically.
const voice = { ready: false, pick: null, current: null, busyUntil: 0 };

function initVoice() {
  if (!("speechSynthesis" in window)) return voiceUnavailable("This browser has no speech support.");
  const choose = () => {
    const vs = speechSynthesis.getVoices();
    if (!vs.length) return false;
    voice.pick = vs.find((v) => v.lang.startsWith("en") && v.localService) || vs.find((v) => v.lang.startsWith("en")) || vs[0];
    voice.ready = true;
    return true;
  };
  if (!choose()) {
    speechSynthesis.addEventListener("voiceschanged", choose);
    setTimeout(() => { if (!voice.ready && !choose()) voiceUnavailable("No speech voices found. Use Chrome or Edge, or install a voice in Windows Settings → Time & language → Speech."); }, 3000);
  }
  setInterval(() => { if (speechSynthesis.paused) speechSynthesis.resume(); }, 5000);
}

function voiceUnavailable(msg) {
  const el = $("#voiceWarn");
  el.textContent = "🔇 " + msg;
  el.hidden = false;
}

function speak(text, urgent = false) {
  if (!$("#voiceToggle").checked || !("speechSynthesis" in window)) return;
  const synth = window.speechSynthesis;
  const now = performance.now();
  if (!urgent && now < voice.busyUntil) return; // never queue up stale messages
  const say = () => {
    const u = new SpeechSynthesisUtterance(text);
    if (voice.pick) u.voice = voice.pick;
    u.rate = 1.1;
    u.onend = u.onerror = () => { if (voice.current === u) voice.busyUntil = 0; };
    voice.current = u; // keep a reference so Chrome doesn't drop it
    voice.busyUntil = performance.now() + 600 + text.length * 75;
    synth.speak(u);
  };
  if (urgent || synth.speaking || synth.pending) {
    synth.cancel();
    setTimeout(say, 80);
  } else {
    say();
  }
}

let audioCtx;
function beep(level) {
  if (!$("#beepToggle").checked) return;
  audioCtx ||= new (window.AudioContext || window.webkitAudioContext)();
  const tones = level === "danger" ? [880, 880] : [660];
  tones.forEach((f, i) => {
    const o = audioCtx.createOscillator(), g = audioCtx.createGain();
    o.frequency.value = f;
    o.connect(g).connect(audioCtx.destination);
    const t = audioCtx.currentTime + i * 0.18;
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(0.25, t + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.14);
    o.start(t);
    o.stop(t + 0.15);
  });
}

// ------------------------------------------------------------------ modes & settings UI
function renderModes() {
  const box = $(".modes");
  box.innerHTML = "";
  for (const m of state.meta.modes) {
    const b = document.createElement("button");
    b.className = "mode" + (m.name === state.mode ? " active" : "");
    b.setAttribute("aria-pressed", m.name === state.mode);
    b.innerHTML = `<h4></h4><p></p>`;
    b.querySelector("h4").textContent = m.title;
    b.querySelector("p").textContent = m.description;
    b.onclick = () => setMode(m.name);
    box.append(b);
  }
}

function setMode(name) {
  state.mode = name;
  store.set("mode", name);
  renderModes();
  renderParams();
  sendConfig();
  redraw();
}

const LABELS = {
  alert_distance: "Warn when something is ahead within (m)",
  side_distance: "Warn about things beside you within (m)",
  approach_speed: "Announce objects approaching faster than (m/s)",
  announce_distance: "Name objects you pass within (m, 0 = off)",
  max_people: "Max people allowed (0 = no limit)",
  ttc_danger: "Danger when time-to-collision under (s)",
  ttc_warning: "Warning when time-to-collision under (s)",
  follow_distance: "Too close to vehicle ahead under (m)",
  pedestrian_distance: "Pedestrian ahead within (m)",
};

function renderParams() {
  const mode = state.meta.modes.find((m) => m.name === state.mode);
  const box = $("#modeParams");
  box.innerHTML = "";
  const current = (state.params[state.mode] ||= {});
  for (const [key, def] of Object.entries(mode.defaults)) {
    if (Array.isArray(def)) continue; // zones are drawn on the video
    const label = document.createElement("label");
    label.className = "field";
    label.textContent = LABELS[key] || key;
    const input = document.createElement("input");
    input.type = "number";
    input.step = Number.isInteger(def) ? "1" : "0.1";
    input.min = "0";
    input.value = current[key] ?? def;
    input.onchange = () => {
      current[key] = Number(input.value);
      store.set("params", state.params);
      sendConfig();
    };
    label.append(input);
    box.append(label);
  }
  $("#zoneTools").hidden = state.mode !== "safety";
}

function renderModels() {
  const sel = $("#modelSel");
  sel.innerHTML = "";
  for (const m of state.meta.models) sel.append(new Option(m, m));
  sel.value = state.model && state.meta.models.includes(state.model) ? state.model : state.meta.default_model;
  state.model = sel.value;
  sel.onchange = () => { state.model = sel.value; store.set("model", sel.value); sendConfig(); };
}

function renderCalClasses() {
  const sel = $("#calClass");
  for (const [cls, h] of Object.entries(state.meta.calibration_classes)) sel.append(new Option(`${cls} (${h} m)`, cls));
  sel.value = "person";
  const sync = () => ($("#calHeight").value = state.meta.calibration_classes[sel.value]);
  sel.onchange = sync;
  sync();
}

// ------------------------------------------------------------------ controls
function bindControls() {
  $("#startBtn").onclick = startCamera;
  $("#stopBtn").onclick = stopCamera;
  $("#flipBtn").onclick = () => {
    state.facing = state.facing === "user" ? "environment" : "user";
    if (state.running) startCamera();
  };
  $("#describeBtn").onclick = describe;
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, select, textarea")) return;
    if (e.key === "d" || e.key === "D") describe();
    if (e.key === "Escape" && state.drawing) { state.drawing = null; overlay.classList.remove("drawing"); redraw(); }
    if (e.key === "Enter" && state.drawing) finishZone();
  });
  $("#depthToggle").checked = state.useDepth;
  $("#depthToggle").onchange = (e) => {
    state.useDepth = e.target.checked;
    store.set("useDepth", state.useDepth);
    sendConfig();
  };
  $("#conf").oninput = (e) => {
    state.conf = Number(e.target.value);
    $("#confOut").textContent = state.conf.toFixed(2);
    store.set("conf", state.conf);
    sendConfig();
  };

  $("#calibrateBtn").onclick = () => { $("#calMsg").textContent = ""; $("#calDialog").showModal(); };
  $("#calGo").onclick = (e) => {
    e.preventDefault();
    if (!state.running) { $("#calMsg").textContent = "Start the camera first."; return; }
    $("#calMsg").textContent = "Measuring…";
    state.ws.send(JSON.stringify({
      type: "calibrate", cls: $("#calClass").value,
      height_m: Number($("#calHeight").value), distance_m: Number($("#calDist").value),
    }));
  };

  // Zone drawing (Safety mode): click to add points, double-click or Enter to finish.
  $("#drawZoneBtn").onclick = () => {
    state.drawing = [];
    overlay.classList.add("drawing");
    $("#drawZoneBtn").classList.add("on");
  };
  $("#clearZonesBtn").onclick = () => {
    (state.params.safety ||= {}).zones = [];
    store.set("params", state.params);
    sendConfig();
    redraw();
  };
  overlay.addEventListener("click", (e) => {
    if (!state.drawing) return;
    const r = overlay.getBoundingClientRect(), vr = videoRect();
    const x = (e.clientX - r.left - vr.x) / vr.w, y = (e.clientY - r.top - vr.y) / vr.h;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;
    state.drawing.push([+x.toFixed(4), +y.toFixed(4)]);
    redraw();
  });
  overlay.addEventListener("dblclick", finishZone);

  bindImage();
  bindVideo();
  bindSearch();
  $("#refreshEvents").onclick = loadEvents;
}

function finishZone() {
  const pts = state.drawing || [];
  state.drawing = null;
  overlay.classList.remove("drawing");
  $("#drawZoneBtn").classList.remove("on");
  if (pts.length >= 3) {
    const zones = ((state.params.safety ||= {}).zones ||= []);
    zones.push({ name: `Zone ${zones.length + 1}`, points: pts });
    store.set("params", state.params);
    sendConfig();
  }
  redraw();
}

// Rich description: the server runs an open-vocabulary model (thousands of
// object types) on the latest frame and replies with a "description" message.
function describe() {
  if (!state.running || state.ws?.readyState !== WebSocket.OPEN) {
    speak("Start the camera first.", true);
    return;
  }
  $("#describeBtn").disabled = true;
  setTimeout(() => ($("#describeBtn").disabled = false), 4000);
  state.ws.send(JSON.stringify({ type: "describe" }));
}

function bindTabs() {
  document.querySelectorAll(".tab").forEach((t) => {
    t.onclick = () => {
      document.querySelectorAll(".tab").forEach((x) => { x.classList.toggle("active", x === t); x.setAttribute("aria-selected", x === t); });
      document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + t.dataset.tab));
      document.body.dataset.tab = t.dataset.tab;
      if (t.dataset.tab === "events") loadEvents();
      history.replaceState(null, "", "#" + t.dataset.tab);
    };
  });
}

// ------------------------------------------------------------------ image upload
function bindDrop(drop, input, handler) {
  input.onchange = () => input.files[0] && handler(input.files[0]);
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    if (e.dataTransfer.files[0]) handler(e.dataTransfer.files[0]);
  });
}

function query() {
  const q = new URLSearchParams({ mode: state.mode, confidence: state.conf });
  if (state.model) q.set("model", state.model);
  return q;
}

function bindImage() {
  bindDrop($("#imgDrop"), $("#imgInput"), async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    $("#imgDrop").querySelector("strong").textContent = "Detecting…";
    try {
      const r = await fetch("/api/detect?" + query(), { method: "POST", body: fd });
      const res = await r.json();
      if (!r.ok) throw new Error(res.detail);
      $("#imgOut").src = res.image;
      const t = $("#imgTable");
      t.innerHTML = "<tr><th>Object</th><th>Conf</th><th>Distance</th><th>Side</th></tr>";
      for (const d of res.detections) {
        const tr = t.insertRow();
        [d.cls, (d.conf * 100).toFixed(0) + "%", d.distance_m != null ? d.distance_m.toFixed(1) + " m" : "-", d.side]
          .forEach((v) => (tr.insertCell().textContent = v));
      }
      const al = $("#imgAlerts");
      al.innerHTML = "";
      res.alerts.forEach((a) => addFeed(al, a.level, a.message, ""));
      if (!res.alerts.length) addFeed(al, "info", res.summary, "");
      if (res.description) addFeed(al, "info", res.description.text, "");
      $("#imgResult").hidden = false;
    } catch (e) {
      alert("Detection failed: " + e.message);
    } finally {
      $("#imgDrop").querySelector("strong").textContent = "Drop an image";
    }
  });
}

// ------------------------------------------------------------------ video upload
function bindVideo() {
  bindDrop($("#vidDrop"), $("#vidInput"), async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    const prog = $("#vidProgress");
    prog.hidden = false;
    $("#vidResult").hidden = true;
    setProgress(0, "Uploading…");
    try {
      const r = await fetch("/api/video?" + query(), { method: "POST", body: fd });
      const { job, detail } = await r.json();
      if (!r.ok) throw new Error(detail);
      let st;
      do {
        await new Promise((ok) => setTimeout(ok, 800));
        st = await (await fetch(`/api/jobs/${job}`)).json();
        setProgress(st.progress, `Processing… ${(st.progress * 100).toFixed(0)}%`);
      } while (st.status === "running");
      if (st.status !== "done") throw new Error(st.error || "processing failed");
      setProgress(1, `Done: ${st.frames} frames, ${st.alerts.length} alerts${st.truncated ? " (trimmed to time limit)" : ""}`);
      const url = `/api/jobs/${job}/video`;
      $("#vidOut").src = url;
      $("#vidDownload").href = url;
      const list = $("#vidAlerts");
      list.innerHTML = "";
      for (const a of st.alerts) {
        const li = addFeed(list, a.level, a.message, `${a.t.toFixed(1)}s`);
        li.style.cursor = "pointer";
        li.onclick = () => { $("#vidOut").currentTime = a.t; $("#vidOut").play(); };
      }
      if (!st.alerts.length) addFeed(list, "info", "No alerts in this video.", "");
      list.append(...[...list.children].reverse()); // chronological
      $("#vidResult").hidden = false;
    } catch (e) {
      setProgress(0, "Failed: " + e.message);
    }
  });
}

function setProgress(p, text) {
  $("#vidProgress .bar").style.width = (p * 100).toFixed(1) + "%";
  $("#vidProgress span").textContent = text;
}

// ------------------------------------------------------------------ events
async function loadEvents() {
  const list = $("#eventList");
  const rows = await (await fetch(`/api/events?session=${sessionId}`)).json();
  list.innerHTML = rows.length ? "" : '<p class="muted">No events yet.</p>';
  for (const ev of rows) {
    const card = document.createElement("div");
    card.className = "event";
    if (ev.snapshot) {
      const img = document.createElement("img");
      img.src = `/api/snapshots/${ev.snapshot}`;
      img.alt = ev.message;
      img.loading = "lazy";
      card.append(img);
    }
    const info = document.createElement("div");
    info.textContent = `${new Date(ev.ts * 1000).toLocaleString()} · ${ev.message}`;
    card.append(info);
    list.append(card);
  }
}

// ------------------------------------------------------------------ CCTV subject search
const search = { job: null, results: [], active: null, duration: 0 };

function fmtTime(s) {
  s = Math.max(0, s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = Math.floor(s % 60);
  return (h ? `${h}:${String(m).padStart(2, "0")}` : `${m}`) + `:${String(sec).padStart(2, "0")}`;
}

function bindSearch() {
  const cctvProg = $("#cctvProgress");
  const setProg = (p, text) => {
    cctvProg.hidden = false;
    cctvProg.querySelector(".bar").style.width = (p * 100).toFixed(1) + "%";
    cctvProg.querySelector("span").textContent = text;
  };

  bindDrop($("#cctvDrop"), $("#cctvInput"), async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    $("#searchView").hidden = true;
    $("#cctvDrop").classList.remove("done");
    $("#subjectDrop").setAttribute("aria-disabled", "true");
    $("#subjectInput").disabled = true;
    setProg(0, `Uploading ${file.name} (${(file.size / 1e6).toFixed(0)} MB)…`);
    try {
      const r = await fetch("/api/search/index", { method: "POST", body: fd });
      const { job, detail } = await r.json();
      if (!r.ok) throw new Error(detail);
      let st;
      do {
        await new Promise((ok) => setTimeout(ok, 1000));
        st = await (await fetch(`/api/search/${job}`)).json();
        setProg(st.progress, `${st.status_text || "Indexing…"} ${(st.progress * 100).toFixed(0)}%`);
      } while (st.status === "running");
      if (st.status !== "done") throw new Error(st.error || "indexing failed");
      search.job = job;
      search.duration = st.summary.duration_s;
      const by = Object.entries(st.summary.by_class).map(([c, n]) => `${n} ${c}${n > 1 ? "s" : ""}`).join(", ");
      setProg(1, `Indexed ${fmtTime(st.summary.duration_s)} of footage: ${st.summary.tracks} tracked subjects (${by || "none"}).`);
      $("#indexSummary").textContent = "Now upload a photo of who or what you're looking for.";
      $("#cctvVideo").src = `/api/search/${job}/video`;
      $("#cctvDrop").classList.add("done");
      $("#subjectDrop").setAttribute("aria-disabled", "false");
      $("#subjectInput").disabled = false;
      $("#searchView").hidden = false;
      renderResults([]);
    } catch (e) {
      setProg(0, "Failed: " + e.message);
    }
  });

  bindDrop($("#subjectDrop"), $("#subjectInput"), async (file) => {
    if (!search.job) return;
    const fd = new FormData();
    fd.append("file", file);
    $("#results").innerHTML = '<li class="muted">Searching…</li>';
    try {
      const r = await fetch(`/api/search/${search.job}/query`, { method: "POST", body: fd });
      const res = await r.json();
      if (!r.ok) throw new Error(res.detail);
      $("#subjectBox").hidden = false;
      $("#subjectThumb").src = res.subject.thumb;
      $("#subjectInfo").textContent = res.subject.cls
        ? `Detected a ${res.subject.cls} in your photo. Comparing it with every ${res.subject.cls} in the footage.`
        : "No person or vehicle detected in the photo, so the whole image is used.";
      renderResults(res.results);
      const best = res.results.find((x) => x.match !== "weak");
      if (best) selectResult(best, true);
    } catch (e) {
      $("#results").innerHTML = "";
      addFeed($("#results"), "danger", "Search failed: " + e.message, "");
    }
  });

  const v = $("#cctvVideo");
  v.addEventListener("timeupdate", drawSearchOverlay);
  v.addEventListener("seeked", drawSearchOverlay);
  v.addEventListener("loadedmetadata", () => { search.duration = v.duration || search.duration; renderTimeline(); });
  $("#timeline").addEventListener("click", (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    v.currentTime = ((e.clientX - r.left) / r.width) * search.duration;
  });
}

function renderResults(results) {
  search.results = results;
  search.active = null;
  const list = $("#results");
  list.innerHTML = "";
  if (!results.length) {
    list.innerHTML = '<li class="muted">No matching subjects yet.</li>';
  }
  for (const r of results) {
    const li = document.createElement("li");
    li.className = "hit";
    li.innerHTML = `<img alt=""><div><div><span class="t"></span><span class="badge"></span></div>
      <div class="muted s"></div><div class="simbar"><div></div></div></div>`;
    li.querySelector("img").src = r.thumb || "";
    li.querySelector(".t").textContent = `${fmtTime(r.start)} – ${fmtTime(r.end)}`;
    const b = li.querySelector(".badge");
    b.textContent = r.match;
    b.className = "badge " + r.match;
    li.querySelector(".s").textContent = `${r.cls} · similarity ${(r.score * 100).toFixed(0)}%`;
    li.querySelector(".simbar div").style.width = `${Math.max(0, r.score) * 100}%`;
    li.onclick = () => selectResult(r, true);
    r.el = li;
    list.append(li);
  }
  renderTimeline();
  drawSearchOverlay();
}

function renderTimeline() {
  const tl = $("#timeline");
  tl.innerHTML = '<div class="cursor"></div>';
  const dur = search.duration || 1;
  for (const r of search.results) {
    if (r.match === "weak") continue;
    const seg = document.createElement("div");
    seg.className = "seg " + r.match + (search.active === r ? " active" : "");
    seg.style.left = (r.start / dur) * 100 + "%";
    seg.style.width = (Math.max(0.5, r.end - r.start) / dur) * 100 + "%";
    seg.title = `${fmtTime(r.start)} – ${fmtTime(r.end)} (${r.match})`;
    tl.append(seg);
  }
}

function selectResult(r, play) {
  search.active = r;
  search.results.forEach((x) => x.el?.classList.toggle("active", x === r));
  renderTimeline();
  const v = $("#cctvVideo");
  v.currentTime = r.start;
  if (play) v.play().catch(() => {});
}

function drawSearchOverlay() {
  const v = $("#cctvVideo"), c = $("#cctvOverlay");
  const r = c.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  c.width = Math.round(r.width * dpr);
  c.height = Math.round(r.height * dpr);
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, r.width, r.height);
  const cur = $("#timeline .cursor");
  if (cur && search.duration) cur.style.left = (v.currentTime / search.duration) * 100 + "%";
  const t = v.currentTime;
  for (const res of search.results) {
    if (res.match === "weak" && res !== search.active) continue;
    if (t < res.start - 0.3 || t > res.end + 0.3) continue;
    // nearest stored box in time
    let best = null, bd = 1e9;
    for (const b of res.boxes) { const d = Math.abs(b[0] - t); if (d < bd) { bd = d; best = b; } }
    if (!best || bd > 1.0) continue;
    const [, x1, y1, x2, y2] = best;
    const color = res === search.active ? "#34d399" : "#fbbf24";
    g.strokeStyle = color;
    g.lineWidth = 3;
    g.strokeRect(x1 * r.width, y1 * r.height, (x2 - x1) * r.width, (y2 - y1) * r.height);
    g.fillStyle = color;
    g.font = "600 13px system-ui";
    const label = `match ${(res.score * 100).toFixed(0)}%`;
    g.fillRect(x1 * r.width, y1 * r.height - 20, g.measureText(label).width + 10, 20);
    g.fillStyle = "#0b0f14";
    g.fillText(label, x1 * r.width + 5, y1 * r.height - 6);
  }
}
