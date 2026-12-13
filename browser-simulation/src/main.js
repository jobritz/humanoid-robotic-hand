// Einstiegspunkt der Web-Oberfläche: Modell laden, Simulation laufen lassen, Gelenke/Aktuatoren steuern,
// Hand per Webcam erkennen, in Aktuator-Stellungen umrechnen und daraus mit dem Gesten-Modell die Geste erkennen
// (Eingabe wahlweise Aktuatoren oder normierte Landmarken, beide live vergleichbar).
import { Renderer } from './renderer.js';
import {
  getMujoco,
  compileModel,
  listServedModels,
  fetchServedModel,
  readLocalFiles,
  findEntryCandidates,
} from './mujoco.js';
import { HandTracker, drawHand } from './handTracking.js';
import { Camera, FRAME_SIZES, PIXEL_FORMATS, getFrameSize, frameBufferSize } from './camera.js';
import {
  GestureModel,
  GESTURE_INPUTS,
  GESTURE_INPUT_TYPES,
  BUNDLED_GESTURE_MODELS,
  gestureInputs,
  parseLabels,
} from './gestureModel.js';
import { landmarksToActuators, Smoother } from './handMapping.js';
import { TrainingData } from './recording.js';
import { PiLink } from './piLink.js';
import { DEFAULT_GESTURE_THRESHOLD, THRESHOLD_GESTURES, thresholdFor } from './gestureThreshold.js';
import { GestureThresholdSettings } from './gestureThresholdSettings.js';

const $ = (id) => document.getElementById(id);
const ui = {
  modelSelect: $('model-select'),
  entryRow: $('entry-row'),
  entrySelect: $('entry-select'),
  folderInput: $('folder-input'),
  filesInput: $('files-input'),
  modelInfo: $('model-info'),
  play: $('play'),
  reset: $('reset'),
  simInfo: $('sim-info'),
  controlsTitle: $('controls-title'),
  controls: $('controls'),
  groups: $('groups'),
  viewport: $('viewport'),
  status: $('status'),
  dropOverlay: $('drop-overlay'),
  cameraToggle: $('camera-toggle'),
  cameraInfo: $('camera-info'),
  cameraFollow: $('camera-follow'),
  cameraActuators: $('camera-actuators'),
  cameraFrameSize: $('camera-framesize'),
  cameraPixelFormat: $('camera-pixformat'),
  cameraQualityRow: $('camera-quality-row'),
  cameraQuality: $('camera-quality'),
  cameraQualityValue: $('camera-quality-value'),
  cameraFrameInfo: $('camera-frame-info'),
  cameraPreview: $('camera-preview'),
  cameraVideo: $('camera-video'),
  cameraFrame: $('camera-frame'),
  cameraOverlay: $('camera-overlay'),
  gestureModelSelect: $('gesture-model-select'),
  gestureToggle: $('gesture-toggle'),
  gestureOpen: $('gesture-open'),
  gestureFileInput: $('gesture-file-input'),
  gestureInfo: $('gesture-info'),
  gestureResult: $('gesture-result'),
  gestureDetected: $('gesture-detected'),
  gestureOutputs: $('gesture-outputs'),
  gestureStatus: $('gesture-status'),
  gestureWin: $('gesture-win'),
  compareExpected: $('compare-expected'),
  compareToggle: $('compare-toggle'),
  compareReset: $('compare-reset'),
  compareResult: $('compare-result'),
  compareInfo: $('compare-info'),
  piFollow: $('pi-follow'),
  piInfo: $('pi-info'),
  piDetected: $('pi-detected'),
  /** Je Geste mit Schwellenwert { gesture, slider, output }. */
  gestureThresholds: THRESHOLD_GESTURES.map((gesture) => ({
    gesture, slider: $(`gesture-threshold-${gesture}`), output: $(`gesture-threshold-${gesture}-value`),
  })),
  gestureThresholdSave: $('gesture-threshold-save'),
  gestureThresholdStatus: $('gesture-threshold-status'),
  gestureThresholdInfo: $('gesture-threshold-info'),
  recGestures: $('rec-gestures'),
  recSave: $('rec-save'),
  recSeries: $('rec-series'),
  recUndo: $('rec-undo'),
  recClear: $('rec-clear'),
  recDownload: $('rec-download'),
  recCounts: $('rec-counts'),
  recPerson: $('rec-person'),
  recInfo: $('rec-info'),
};

const JOINT = { FREE: 0, BALL: 1, SLIDE: 2, HINGE: 3 };
const MAX_STEPS_PER_FRAME = 200;

const renderer = new Renderer(ui.viewport);
const state = {
  mujoco: null,
  model: null,
  data: null,
  files: null, // aktuell geladene Dateien (für Szenenwechsel)
  paused: false,
  mode: 'physics', // 'physics' | 'kinematic'
  simStartWall: 0,
  simStartTime: 0,
  sliders: [], // { input, output, apply(value), read() }
  hand: null, // letztes Ergebnis des Hand-Trackings (siehe handTracking.js)
  handActuators: null, // daraus berechnete 8 Aktuator-Stellungen in rad (siehe handMapping.js) oder null
};

// ---------------------------------------------------------------------------
// Modell laden
// ---------------------------------------------------------------------------

async function loadFiles(files, label, entry) {
  const candidates = findEntryCandidates(files);
  if (!candidates.length) throw new Error('Keine MJCF-XML-Datei gefunden.');
  entry ??= candidates[0];

  ui.entrySelect.replaceChildren(...candidates.map((p) => new Option(p, p, false, p === entry)));
  ui.entryRow.hidden = candidates.length < 2;

  setStatus(`Kompiliere ${entry}…`);
  const { model, data } = compileModel(state.mujoco, files, entry);

  state.data?.delete();
  state.model?.delete();
  state.model = model;
  state.data = data;
  state.files = files;

  renderer.setModel(model);
  renderer.update(data);
  buildControls();
  buildGroupToggles();
  restartClock();

  ui.modelInfo.classList.remove('error');
  ui.modelInfo.textContent =
    `${label}: ${model.nbody - 1} Körper, ${model.njnt} Gelenke, ` +
    `${model.nu} Aktuatoren, ${model.ngeom} Geoms, ${model.nmesh} Meshes`;
  setStatus('');
}

async function guarded(task) {
  try {
    await task();
  } catch (err) {
    console.error(err);
    ui.modelInfo.classList.add('error');
    ui.modelInfo.textContent = String(err?.message ?? err);
    setStatus('');
  }
}

async function loadServed(folder) {
  const model = state.served.find((m) => m.folder === folder);
  setStatus(`Lade ${folder}…`);
  const files = await fetchServedModel(model);
  await loadFiles(files, folder);
}

/** Pfade relativ zum gemeinsamen Oberordner machen (z. B. "amazing_hand/meshes/a.stl" -> "meshes/a.stl"). */
function stripCommonRoot(list) {
  const first = list[0]?.path.split('/');
  if (!first || first.length < 2) return list;
  const root = `${first[0]}/`;
  if (!list.every((f) => f.path.startsWith(root))) return list;
  return list.map((f) => ({ ...f, path: f.path.slice(root.length) }));
}

async function loadLocal(list, label) {
  if (!list.length) return;
  const files = await readLocalFiles(stripCommonRoot(list));
  ui.modelSelect.value = '';
  await loadFiles(files, label);
}

// Drag & Drop von Ordnern: Verzeichniseinträge rekursiv auslesen.
async function collectDropped(items) {
  const out = [];
  const walk = async (entry, prefix) => {
    if (entry.isFile) {
      const file = await new Promise((res, rej) => entry.file(res, rej));
      out.push({ path: prefix + entry.name, file });
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      let batch;
      do {
        batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        for (const child of batch) await walk(child, `${prefix}${entry.name}/`);
      } while (batch.length);
    }
  };
  const entries = [...items].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
  for (const e of entries) await walk(e, '');
  return out;
}

// ---------------------------------------------------------------------------
// Steuerelemente
// ---------------------------------------------------------------------------

function name(type, id, fallback) {
  return state.mujoco.mj_id2name(state.model, type, id) || fallback;
}

function buildControls() {
  const { mujoco, model } = state;
  const sliders = [];

  if (state.mode === 'physics') {
    ui.controlsTitle.textContent = `Aktuatoren (${model.nu})`;
    const range = model.actuator_ctrlrange;
    const limited = model.actuator_ctrllimited;
    for (let i = 0; i < model.nu; i++) {
      const [lo, hi] = limited[i] ? [range[2 * i], range[2 * i + 1]] : [-1, 1];
      sliders.push({
        label: name(mujoco.mjtObj.mjOBJ_ACTUATOR.value, i, `Aktuator ${i}`),
        min: lo,
        max: hi,
        format: (v) => v.toFixed(3),
        read: () => state.data.ctrl[i],
        apply: (v) => { state.data.ctrl[i] = v; },
      });
    }
  } else {
    const types = model.jnt_type;
    const adr = model.jnt_qposadr;
    const range = model.jnt_range;
    const limited = model.jnt_limited;
    for (let j = 0; j < model.njnt; j++) {
      const type = types[j];
      if (type !== JOINT.HINGE && type !== JOINT.SLIDE) continue; // freie/Kugelgelenke nicht als Slider
      const hinge = type === JOINT.HINGE;
      const [lo, hi] = limited[j] ? [range[2 * j], range[2 * j + 1]] : hinge ? [-Math.PI, Math.PI] : [-1, 1];
      const q = adr[j];
      sliders.push({
        label: name(mujoco.mjtObj.mjOBJ_JOINT.value, j, `Gelenk ${j}`),
        min: lo,
        max: hi,
        format: (v) => (hinge ? `${((v * 180) / Math.PI).toFixed(1)}°` : `${(v * 1000).toFixed(1)} mm`),
        read: () => state.data.qpos[q],
        apply: (v) => { state.data.qpos[q] = v; },
      });
    }
    ui.controlsTitle.textContent = `Gelenke (${sliders.length})`;
  }

  state.sliders = sliders.map((s) => {
    const wrap = document.createElement('div');
    wrap.className = 'control';
    wrap.innerHTML = `<div class="control-head"><span></span><output></output></div><input type="range" />`;
    const [labelEl, output] = wrap.querySelectorAll('span, output');
    const input = wrap.querySelector('input');
    labelEl.textContent = s.label;
    Object.assign(input, { min: s.min, max: s.max, step: (s.max - s.min) / 1000 });
    input.addEventListener('input', () => {
      const v = Number(input.value);
      output.textContent = s.format(v);
      s.apply(v);
      if (state.mode === 'kinematic') forward();
    });
    // Slider aus dem Simulationszustand aktualisieren (z. B. nach window.sim.setJoints).
    const refresh = () => {
      input.value = s.read();
      output.textContent = s.format(s.read());
    };
    refresh();
    return { ...s, wrap, refresh };
  });

  ui.controls.replaceChildren(...state.sliders.map((s) => s.wrap));
  if (!state.sliders.length) {
    ui.controls.innerHTML = `<p class="hint">${state.mode === 'physics' ? 'Das Modell hat keine Aktuatoren – Kinematik-Modus verwenden.' : 'Keine Dreh- oder Schubgelenke vorhanden.'}</p>`;
  }
}

function buildGroupToggles() {
  const used = new Set(state.model.geom_group);
  ui.groups.replaceChildren(
    ...[...used].sort().map((g) => {
      const label = document.createElement('label');
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.checked = renderer.visibleGroups.has(g);
      box.addEventListener('change', () => renderer.setGroupVisible(g, box.checked));
      label.append(box, ` ${g}`);
      return label;
    }),
  );
}

// ---------------------------------------------------------------------------
// Simulationsschleife
// ---------------------------------------------------------------------------

function restartClock() {
  state.simStartWall = performance.now();
  state.simStartTime = state.data.time;
}

function forward() {
  state.data.qvel.fill(0);
  state.mujoco.mj_forward(state.model, state.data);
}

let fps = 0;
let lastFrame = performance.now();

function frame(now) {
  requestAnimationFrame(frame);
  const { mujoco, model, data } = state;
  fps = 0.9 * fps + 0.1 * (1000 / Math.max(1, now - lastFrame));
  lastFrame = now;
  if (!model) return renderer.render();

  if (state.mode === 'physics' && !state.paused) {
    const target = state.simStartTime + (now - state.simStartWall) / 1000;
    let steps = 0;
    while (data.time < target && steps++ < MAX_STEPS_PER_FRAME) mujoco.mj_step(model, data);
    if (steps >= MAX_STEPS_PER_FRAME) restartClock(); // Simulation zu langsam: nicht endlos aufholen
  }

  renderer.update(data);
  renderer.render();
  ui.simInfo.textContent = `t = ${data.time.toFixed(2)} s · ${fps.toFixed(0)} FPS`;
  if (pi.dirty) {
    pi.dirty = false;
    state.sliders.forEach((s) => s.refresh()); // Regler erst jetzt nachziehen, nicht bei jeder Nachricht vom Pi
  }
  runGestureModel();
}

function setPaused(paused) {
  state.paused = paused;
  ui.play.textContent = paused ? 'Start' : 'Pause';
  if (!paused) restartClock();
}

function setMode(mode) {
  state.mode = mode;
  ui.play.disabled = mode === 'kinematic';
  if (state.model) {
    if (mode === 'kinematic') forward();
    else restartClock();
    buildControls();
  }
}

function setStatus(text) {
  ui.status.textContent = text;
}

// ---------------------------------------------------------------------------
// Kamera & Hand-Tracking
// ---------------------------------------------------------------------------

const CAMERA_IDLE_TEXT = ui.cameraInfo.textContent;
const HANDEDNESS = { Left: 'Linke', Right: 'Rechte' };
const BYTES = new Intl.NumberFormat('de-DE');

const tracker = new HandTracker();
const camera = new Camera(ui.cameraVideo, ui.cameraFrame, {
  onFrame(frame) {
    updateFrameInfo();
    // Kleine Auflösungen pixelgenau vergrößern (siehe style.css).
    ui.cameraFrame.classList.toggle('pixelated', ui.cameraFrame.clientWidth * devicePixelRatio >= 2 * frame.width);
    if (tracker.ready) trackHand(frame); // sonst wird das Handmodell noch geladen
  },
  onError(err) {
    console.error(err);
    setCameraActive(false);
    setCameraInfo(err.message, true);
  },
});

/** Glättet die Ansteuerung der simulierten Hand (nicht die Eingabe des Gesten-Modells, die bleibt ungeglättet). */
const followSmoother = new Smoother(0.5);

function trackHand(frame) {
  // Erkannt wird auf dem angezeigten Kamerabild, also mit der eingestellten Auflösung und Farbcodierung.
  const hand = tracker.detect(ui.cameraFrame, frame.timestamp);
  state.hand = hand;
  // Landmarken → 8 Aktuator-Stellungen, gleiche Rechnung wie auf dem Raspberry Pi (hand_mapping.py).
  state.handActuators = hand ? landmarksToActuators(hand.worldLandmarks) : null;
  showHandActuators();
  // Im Gewinnmodus steuert das Gesten-Modell die Hand (Gegenpose), dann folgt sie nicht der Kamera.
  if (!hand) followSmoother.reset();
  else if (ui.cameraFollow.checked && state.model && !gestureState.winEnabled && !piDrivesHand()) {
    const values = followSmoother.next(state.handActuators);
    setControls(Object.fromEntries(GESTURE_INPUTS.map((name, i) => [name, values[i]])));
  }
  drawHand(ui.cameraOverlay, hand);
  runCompare();
  const rate = `${camera.fps.toFixed(0)} FPS (${tracker.delegate})`;
  setCameraInfo(
    hand
      ? `${HANDEDNESS[hand.handedness] ?? hand.handedness} Hand erkannt (${Math.round(hand.score * 100)} %) · ${rate}`
      : `Keine Hand im Bild · ${rate}`,
  );
  recordSeriesFrame();
}

// ---------------------------------------------------------------------------
// Raspberry Pi (siehe piLink.js und piRelay.js): erkennt Hand und Geste und schickt sie über das Relay im Dev-Server
// ---------------------------------------------------------------------------

/** Nach so vielen ms ohne Nachricht gilt der Pi als nicht mehr aktiv (dann folgt die Hand wieder der Kamera). */
const PI_TIMEOUT_MS = 500;

const pi = {
  connected: false, // Relay erreichbar
  count: null, // verbundene Raspberry Pis laut Relay
  lastAt: -Infinity, // Zeitpunkt der letzten Nachricht (performance.now())
  hand: null, // { landmarks (relativ zum Handgelenk), handedness, score } oder null
  actuators: null, // daraus berechnete 8 Aktuator-Stellungen in rad oder null
  gesture: null, // { label, score } vom Gesten-Modell auf dem Pi oder null
  gestureThresholds: null, // Schwellenwerte des Pi { values, saved } oder null (dort läuft kein Gesten-Modell)
  dirty: false, // Regler müssen im nächsten Bild nachgezogen werden
  smoother: new Smoother(0.5), // gleiche Glättung wie bei der Kamera (followSmoother)
};

/** Steuert der Pi gerade die Hand? Dann hat er Vorrang vor der Kamera. */
function piDrivesHand() {
  return ui.piFollow.checked && performance.now() - pi.lastAt < PI_TIMEOUT_MS;
}

/** Setzt die Sollwerte direkt (ohne die Regler umzufärben); die Regler zieht frame() nach. */
function driveActuators(values) {
  const { mujoco, model, data } = state;
  GESTURE_INPUTS.forEach((actName, i) => {
    const id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR.value, actName);
    if (id >= 0) data.ctrl[id] = values[i];
  });
  if (state.mode === 'physics') pi.dirty = true;
}

/** Je Nachricht vom Pi (bis zu mehrere Dutzend pro Sekunde): so wenig Arbeit wie möglich, kein Warten aufs nächste Bild. */
function onPiHand({ hand, gesture, gestureThresholds }) {
  const now = performance.now();
  if (now - pi.lastAt >= PI_TIMEOUT_MS) thresholds.onPiConnected();
  pi.lastAt = now;
  pi.hand = hand;
  pi.gesture = gesture;
  pi.gestureThresholds = gestureThresholds;
  thresholds.onPiReport(gestureThresholds);
  pi.actuators = hand ? landmarksToActuators(hand.landmarks) : null;
  if (!hand) pi.smoother.reset();
  else if (ui.piFollow.checked && state.model && !gestureState.winEnabled) driveActuators(pi.smoother.next(pi.actuators));
  if (thresholds.accepts(gesture) && ui.piFollow.checked && gestureState.winEnabled && state.model && COUNTER_POSES[gesture.label]) {
    setControls(WINNING_POSES[COUNTER_POSES[gesture.label].gesture].controls);
  }
  showPi();
}

let piShown = 0;
/** Aktualisiert die Anzeige höchstens alle 100 ms (Text ändern kostet Zeit, die der Hand-Bewegung fehlen würde). */
function showPi() {
  const now = performance.now();
  if (now - piShown < 100 && pi.connected) return;
  piShown = now;
  showThresholdInfo();
  if (!pi.connected) {
    ui.piInfo.textContent = 'Relay nicht erreichbar (läuft die Seite über npm run dev?). Verbinde erneut…';
    ui.piInfo.classList.add('error');
    ui.piDetected.textContent = '';
    return;
  }
  ui.piInfo.classList.remove('error');
  const active = now - pi.lastAt < PI_TIMEOUT_MS;
  ui.piInfo.textContent = !pi.count
    ? 'Warte auf den Raspberry Pi – Verbindung: ws://<diese-Adresse>:' + (location.port || 80) + '/pi'
    : !active
      ? 'Raspberry Pi verbunden, sendet aber gerade nichts.'
      : pi.hand
        ? `Hand vom Raspberry Pi (${HANDEDNESS[pi.hand.handedness] ?? pi.hand.handedness ?? '?'} Hand${pi.hand.score == null ? '' : `, ${Math.round(pi.hand.score * 100)} %`})`
        : 'Raspberry Pi verbunden, keine Hand im Bild.';
  ui.piDetected.textContent = active && pi.hand ? piGestureText() : '';
}

/** Geste vom Pi: erkannt, unsicher (unter dem Schwellenwert der Simulation) oder keine, die ihren Schwellenwert erreicht. */
function piGestureText() {
  const { gesture } = pi;
  if (thresholds.accepts(gesture)) return `Erkannt: ${GESTURE_NAMES[gesture.label] ?? gesture.label} (${percent(gesture.score)} %)`;
  if (gesture) return uncertainText(gesture.label, gesture.score);
  return pi.gestureThresholds ? 'Keine Geste erreicht ihren Schwellenwert' : '';
}

const piLink = new PiLink({
  onHand: onPiHand,
  onStatus({ connected, pi: count }) {
    pi.connected = connected;
    if (count !== null) pi.count = count;
    if (!connected) pi.count = null;
    piShown = 0;
    showPi();
  },
});
piLink.start();
setInterval(() => showPi(), 500); // „sendet nichts mehr“ erkennen, auch wenn keine Nachricht mehr kommt

// ---------------------------------------------------------------------------
// Schwellenwerte der Gestenerkennung je Geste (siehe gestureThresholdSettings.js): gelten für das Gesten-Modell der Webcam
// und den Pi. Die Regler wirken sofort; „Speichern“ behält die Werte im Browser und auf dem Pi.
// ---------------------------------------------------------------------------

const thresholds = new GestureThresholdSettings({
  storage: () => localStorage,
  send: (message) => piLink.send(message),
  onChange: showThresholds,
});

// Als Funktion, weil showThresholds schon beim Laden der Seite läuft und sie braucht.
function percent(value) {
  return Math.round(value * 100);
}

/** Text für eine Geste unter ihrem Schwellenwert (abgerundet, damit nie „80 % – erst ab 80 %“ dasteht). */
function uncertainText(label, score) {
  const threshold = percent(thresholdFor(thresholds.values, label));
  return `Unsicher: ${GESTURE_NAMES[label] ?? label} (${Math.floor(score * 100 + 1e-9)} %) – erst ab ${threshold} %`;
}

/** Zeigt die Schwellenwerte an den Reglern und als Strich auf den Balken des Gesten-Modells (siehe showGestureModel). */
function showThresholds() {
  for (const { gesture, slider, output } of ui.gestureThresholds) {
    const value = thresholds.values[gesture];
    slider.value = percent(value);
    output.textContent = `${percent(value)} %`;
    ui.gestureOutputs.style.setProperty(`--threshold-${gesture}`, value);
  }
  showThresholdInfo();
}

/** Ob die Schwellenwerte gespeichert sind und für wen sie gerade gelten (bei jeder Änderung und aus showPi). */
function showThresholdInfo() {
  const piActive = pi.connected && performance.now() - pi.lastAt < PI_TIMEOUT_MS;
  const piFilters = piActive && !!pi.gestureThresholds;
  const { isSaved, pending, storageFailed } = thresholds;
  const piFailed = piFilters && thresholds.piFailed;
  ui.gestureThresholdSave.disabled = isSaved && !piFailed && !storageFailed;
  ui.gestureThresholdStatus.classList.toggle('error', piFailed || (isSaved && storageFailed));
  ui.gestureThresholdStatus.textContent = piFailed
    ? 'Der Raspberry Pi hat die Werte nicht gespeichert (Grund: siehe Ausgabe auf dem Pi).'
    : !isSaved
      ? `Nicht gespeichert – gilt nur bis zum ${piFilters ? 'Neustart des Raspberry Pi' : 'Neuladen der Seite'}.`
      : storageFailed
        ? 'Der Browser konnte die Werte nicht speichern.'
        : !pending
          ? 'Gespeichert.'
          : piFilters
            ? 'Wird auf dem Raspberry Pi gespeichert …'
            : 'Im Browser gespeichert. Der Raspberry Pi bekommt die Werte, sobald er verbunden ist.';
  ui.gestureThresholdInfo.textContent = !piActive
    ? 'Gilt für das Gesten-Modell der Webcam und für einen verbundenen Raspberry Pi.'
    : piFilters
      ? 'Der Raspberry Pi schickt nur Gesten ab diesen Werten. Sie gelten auch für die Webcam.'
      : 'Gilt nur für die Webcam: Der Raspberry Pi meldet keine Schwellenwerte (ohne Gesten-Modell oder mit älterem Programm).';
}

for (const { gesture, slider } of ui.gestureThresholds) {
  slider.addEventListener('input', () => thresholds.change({ [gesture]: Number(slider.value) / 100 }));
}
ui.gestureThresholdSave.addEventListener('click', () => thresholds.save());
showThresholds();

async function toggleCamera() {
  if (camera.running) {
    camera.stop();
    setCameraActive(false);
    setCameraInfo(CAMERA_IDLE_TEXT);
    return;
  }
  ui.cameraToggle.disabled = true;
  ui.cameraPreview.hidden = false;
  setCameraInfo('Kamera und Handmodell werden geladen…');
  try {
    await camera.start();
    await tracker.load();
    if (camera.running) setCameraActive(true); // nicht, falls die Kamera inzwischen ausgefallen ist
  } catch (err) {
    console.error(err);
    camera.stop();
    setCameraActive(false);
    setCameraInfo(err.message, true);
  } finally {
    ui.cameraToggle.disabled = false;
  }
}

/** Zeigt Beugung und Spreizung der erkannten Hand in Grad (Zeige-, Mittel-, Ringfinger, Daumen). */
function showHandActuators() {
  const v = state.handActuators;
  const deg = (r) => Math.round((r * 180) / Math.PI);
  ui.cameraActuators.textContent = v
    ? `Beugung ${[0, 2, 4, 6].map((i) => `${deg(v[i])}°`).join(' / ')} · Spreizung ${[1, 3, 5, 7].map((i) => `${deg(v[i])}°`).join(' / ')}` +
      ' (Zeige / Mittel / Ring / Daumen)'
    : '';
}

function setCameraActive(active) {
  ui.cameraToggle.textContent = active ? 'Kamera beenden' : 'Kamera aktivieren';
  ui.cameraPreview.hidden = !active;
  if (!active) {
    state.hand = null;
    state.handActuators = null;
    showHandActuators();
    drawHand(ui.cameraOverlay, null);
    updateFrameInfo();
    if (rec.series) stopSeries('Serie abgebrochen – die Kamera ist aus.', true);
  }
}

function setCameraInfo(text, isError = false) {
  ui.cameraInfo.textContent = text;
  ui.cameraInfo.classList.toggle('error', isError);
}

/** Übernimmt eine (Teil-)Einstellung der Kamera, auch während sie läuft; wirft bei ungültigen Werten. */
function setCameraConfig(changes) {
  camera.setConfig(changes);
  showCameraConfig();
}

function showCameraConfig() {
  const { frameSize, pixelFormat, jpegQuality } = camera.config;
  ui.cameraFrameSize.value = frameSize;
  ui.cameraPixelFormat.value = pixelFormat;
  ui.cameraQuality.value = jpegQuality;
  ui.cameraQualityValue.textContent = jpegQuality;
  ui.cameraQualityRow.hidden = pixelFormat !== 'JPEG';
  updateFrameInfo();
}

/** Größe des Kamerabildes; bei laufender Kamera die des letzten Bildes und die Webcam-Auflösung. */
function updateFrameInfo() {
  const { frame, webcam, config } = camera;
  if (frame) {
    const source = `Webcam ${webcam.width}×${webcam.height}${webcam.upscaled ? ' (hochskaliert)' : ''}`;
    ui.cameraFrameInfo.textContent =
      `${frame.width}×${frame.height} ${frame.format}: ${BYTES.format(frame.len)} Byte pro Bild · ${source}`;
    return;
  }
  const { width, height } = getFrameSize(config.frameSize);
  const bytes = frameBufferSize(config);
  ui.cameraFrameInfo.textContent =
    `${width}×${height} ${config.pixelFormat}: ${bytes ? `${BYTES.format(bytes)} Byte pro Bild` : 'Größe je nach Bildinhalt'}`;
}

ui.cameraFrameSize.replaceChildren(
  ...FRAME_SIZES.map((s) => new Option(`${s.name} – ${s.width}×${s.height}`, s.name)),
);
ui.cameraPixelFormat.replaceChildren(
  ...PIXEL_FORMATS.map((f) => new Option(`${f.name} – ${f.description}`, f.name)),
);
showCameraConfig();

// ---------------------------------------------------------------------------
// Schere, Stein, Papier: Posen der simulierten Hand und Gegenpose zum Gewinnen
// ---------------------------------------------------------------------------

const WINNING_POSES = {
  rock: {
    name: 'Stein',
    controls: {
      index_flex: 1.571, index_abd: 0,
      middle_flex: 1.571, middle_abd: 0,
      ring_flex: 1.571, ring_abd: 0,
      thumb_flex: 1.571, thumb_abd: 0,
    },
  },
  paper: {
    name: 'Papier',
    controls: {
      index_flex: 0, index_abd: 0,
      middle_flex: 0, middle_abd: 0,
      ring_flex: 0, ring_abd: 0,
      thumb_flex: 0, thumb_abd: 0,
    },
  },
  scissors: {
    name: 'Schere',
    controls: {
      index_flex: 0, index_abd: 0.157,
      middle_flex: 0, middle_abd: -0.157,
      ring_flex: 1.571, ring_abd: 0,
      thumb_flex: 1.571, thumb_abd: 0,
    },
  },
};

const COUNTER_POSES = {
  rock: { gesture: 'paper', name: 'Papier' },
  paper: { gesture: 'scissors', name: 'Schere' },
  scissors: { gesture: 'rock', name: 'Stein' },
};

// ---------------------------------------------------------------------------
// Gesten-Modell, Eingabe Aktuatoren oder normierte Landmarken (siehe gestureModel.js)
// ---------------------------------------------------------------------------

const GESTURE_NAMES = { rock: 'Stein', paper: 'Papier', scissors: 'Schere', nothing: 'Keine Geste' };

const gestureState = {
  /** Auswahl im Panel: mitgelieferte Modelle (model/gesture/output/<ordner>/) und geöffnete Dateien. */
  sources: BUNDLED_GESTURE_MODELS.map((b) => ({
    label: `output/${b.folder}/gesture.tflite${b.placeholder ? ' – Platzhalter (künstliche Daten)' : ''}`,
    source: b.url,
    name: `${b.folder}/gesture.tflite${b.placeholder ? ' (Platzhalter)' : ''}`,
    labels: b.labels,
  })),
  model: null, // geladenes GestureModel
  labels: [],
  enabled: false,
  running: null, // laufende Auswertung (Promise); solange wird kein neuer Durchlauf gestartet
  result: null, // { inputs, values, label, score, inferenceMs }
  bars: [],
  winEnabled: false, // Gewinnmodus: simulierte Hand zeigt die Gegenpose zur erkannten Geste
};

async function loadGestureModel({ source, name, labels = [] }) {
  setGestureInfo(`Lade ${name}…`);
  ui.gestureToggle.disabled = true;
  try {
    const model = await GestureModel.load(source, { name });
    const old = gestureState.model;
    gestureState.model = null;
    await gestureState.running;
    old?.delete();
    gestureState.model = model;
    gestureState.labels = labels;
    gestureState.result = null;
    showGestureModel();
  } finally {
    ui.gestureToggle.disabled = false;
  }
}

function loadSelectedGestureModel() {
  const selected = gestureState.sources[ui.gestureModelSelect.value];
  if (!selected) throw new Error('Kein Gesten-Modell vorhanden – mit „Datei öffnen…“ gesture.tflite und labels.txt wählen.');
  return loadGestureModel(selected);
}

async function toggleGestureModel() {
  if (gestureState.enabled) return setGestureEnabled(false);
  if (!gestureState.model) await loadSelectedGestureModel();
  setGestureEnabled(true);
}

function setGestureEnabled(enabled) {
  gestureState.enabled = enabled;
  ui.gestureToggle.textContent = enabled ? 'Modell stoppen' : 'Modell starten';
  ui.gestureResult.hidden = !enabled;
  if (!enabled) {
    ui.gestureStatus.textContent = '';
    setGestureWinEnabled(false);
  }
}

function setGestureInfo(text, isError = false) {
  ui.gestureInfo.textContent = text;
  ui.gestureInfo.classList.toggle('error', isError);
}

function showGestureError(err) {
  console.error(err);
  setGestureEnabled(false);
  setGestureInfo(err.message, true);
}

function showGestureModel() {
  const { name, size, outputs, operators } = gestureState.model;
  const count = outputs.reduce((n, o) => n + o.shape.reduce((a, b) => a * b, 1), 0);
  const missing = gestureState.labels.length ? '' : ' · ohne labels.txt';
  const input = GESTURE_INPUT_TYPES[gestureState.model.inputType].description;
  setGestureInfo(`${name}, ${BYTES.format(size)} Byte · Eingabe ${input} · ${count} Gesten · Operatoren: ${operators.join(', ')}${missing}`);
  gestureState.bars = Array.from({ length: count }, (_, i) => {
    const wrap = document.createElement('div');
    wrap.className = 'control';
    wrap.innerHTML = `<div class="control-head"><span></span><output>–</output></div><div class="prob-bar"><span></span></div>`;
    const label = gestureState.labels[i];
    wrap.querySelector('span').textContent = label ? (GESTURE_NAMES[label] ?? label) : `Output[${i}]`;
    if (label !== 'nothing') { // „Keine Geste“ hat keinen Schwellenwert
      const threshold = THRESHOLD_GESTURES.includes(label) ? `var(--threshold-${label})` : DEFAULT_GESTURE_THRESHOLD;
      wrap.querySelector('.prob-bar').style.setProperty('--threshold', threshold);
    }
    return { wrap, output: wrap.querySelector('output'), bar: wrap.querySelector('.prob-bar span') };
  });
  ui.gestureOutputs.replaceChildren(...gestureState.bars.map((b) => b.wrap));
}

/**
 * Wertet die echte Hand aus, sofern das Modell läuft und gerade frei ist (aufgerufen je Bild der Simulation).
 * Eingabe sind – je nach Modell – die aus der Kamera berechneten Aktuator-Stellungen oder die normierten Landmarken,
 * direkt und ohne Umweg über die simulierte Hand, wie auf dem Raspberry Pi.
 */
function runGestureModel() {
  const { model } = gestureState;
  if (!gestureState.enabled || !model || gestureState.running || !state.model) return;
  const inputs = state.hand && gestureInputs(model.inputType, state.hand);
  if (!inputs) {
    ui.gestureDetected.textContent = '';
    ui.gestureStatus.textContent = camera.running
      ? 'Keine Hand im Bild.'
      : 'Wartet auf die Kamera – oben bei „Kamera & Hand-Tracking“ aktivieren.';
    return;
  }
  gestureState.running = model
    .run(inputs)
    .then(({ values, inferenceMs }) => {
      if (gestureState.model === model && gestureState.enabled) showGestureResult(inputs, values, inferenceMs);
    })
    .catch((err) => showGestureError(new Error(`Auswertung fehlgeschlagen: ${err?.message ?? err}`, { cause: err })))
    .finally(() => {
      gestureState.running = null;
    });
}

function showGestureResult(inputs, values, inferenceMs) {
  const best = values.reduce((b, v, i) => (v > values[b] ? i : b), 0);
  const label = gestureState.labels[best] ?? `Output[${best}]`;
  const confident = thresholds.accepts({ label, score: values[best] }); // unter dem Schwellenwert: nur anzeigen, nicht reagieren
  gestureState.result = { inputs, values, label, score: values[best], confident, inferenceMs };
  values.forEach((v, i) => {
    if (!gestureState.bars[i]) return;
    gestureState.bars[i].output.textContent = v.toFixed(3);
    gestureState.bars[i].bar.style.width = `${Math.min(1, Math.max(0, v)) * 100}%`;
  });
  ui.gestureDetected.textContent = confident
    ? `Erkannt: ${GESTURE_NAMES[label] ?? label} (${(values[best] * 100).toFixed(0)} %)`
    : uncertainText(label, values[best]);
  ui.gestureDetected.classList.toggle('uncertain', !confident);
  let status = `${inferenceMs.toFixed(2)} ms pro Auswertung im Browser`;
  if (gestureState.winEnabled && state.model) {
    const counter = confident && COUNTER_POSES[label];
    if (counter) {
      setControls(WINNING_POSES[counter.gesture].controls);
      status += ` · Hand zeigt ${counter.name} und gewinnt`;
    } else {
      status += ' · Warte auf Stein, Schere oder Papier';
    }
  }
  ui.gestureStatus.textContent = status;
}

/** Gewinnmodus: Die simulierte Hand zeigt die Geste, die gegen die erkannte Geste der echten Hand gewinnt. */
function setGestureWinEnabled(enabled) {
  gestureState.winEnabled = enabled;
  ui.gestureWin.textContent = enabled ? 'Gewinnmodus beenden' : 'Schere, Stein, Papier gewinnen';
}

function fillGestureModelSelect(selected = 0) {
  ui.gestureModelSelect.replaceChildren(
    ...(gestureState.sources.length
      ? gestureState.sources.map((s, i) => new Option(s.label, i, false, i === selected))
      : [new Option('– noch kein Modell trainiert –', '')]),
  );
}

// Standard: das Aktuatoren-Modell (output/actuators/), falls vorhanden, sonst das erste mitgelieferte.
fillGestureModelSelect(Math.max(0, BUNDLED_GESTURE_MODELS.findIndex((b) => b.folder === 'actuators')));

// ---------------------------------------------------------------------------
// Modellvergleich (live): alle mitgelieferten Modelle werten dieselbe Hand aus (SCRUM-43)
// ---------------------------------------------------------------------------

const compare = {
  enabled: false,
  entries: [], // { title, model, labels, stats }
  running: null, // laufende Auswertung (Promise); Kamerabilder in der Zwischenzeit werden ausgelassen
  expected: '', // gezeigte Geste laut Auswahl ('' = keine Angabe)
};

const newCompareStats = () => ({ frames: 0, hits: 0, scoreSum: 0, msSum: 0, switches: 0, label: null, score: 0 });

async function toggleCompare() {
  if (compare.enabled) return setCompareEnabled(false);
  if (!compare.entries.length) {
    if (!BUNDLED_GESTURE_MODELS.length) throw new Error('Keine mitgelieferten Modelle – erst trainieren (model/gesture).');
    setCompareInfo('Lade die Modelle…');
    ui.compareToggle.disabled = true;
    try {
      compare.entries = await Promise.all(
        BUNDLED_GESTURE_MODELS.map(async (b) => {
          const model = await GestureModel.load(b.url, { name: b.folder });
          const title = `${GESTURE_INPUT_TYPES[model.inputType].name} (output/${b.folder})${b.placeholder ? ' – Platzhalter' : ''}`;
          return { title, model, labels: b.labels, stats: newCompareStats() };
        }),
      );
    } finally {
      ui.compareToggle.disabled = false;
    }
  }
  setCompareEnabled(true);
}

function setCompareEnabled(enabled) {
  compare.enabled = enabled;
  ui.compareToggle.textContent = enabled ? 'Vergleich stoppen' : 'Vergleich starten';
  ui.compareResult.hidden = !enabled;
  if (enabled) showCompare();
  setCompareInfo(enabled && !camera.running ? 'Wartet auf die Kamera – oben bei „Kamera & Hand-Tracking“ aktivieren.' : '');
}

function resetCompare() {
  compare.entries.forEach((e) => { e.stats = newCompareStats(); });
  showCompare();
}

function setCompareInfo(text, isError = false) {
  ui.compareInfo.textContent = text;
  ui.compareInfo.classList.toggle('error', isError);
}

/** Je Kamerabild mit Hand: alle Modelle werten dieselbe Hand aus, die Statistik zählt jedes Bild einmal. */
function runCompare() {
  if (!compare.enabled || compare.running) return;
  const hand = state.hand;
  if (!hand) return setCompareInfo(camera.running ? 'Keine Hand im Bild.' : '');
  setCompareInfo('');
  compare.running = Promise.all(compare.entries.map((e) => e.model.runHand(hand)))
    .then((results) => {
      if (!compare.enabled) return;
      results.forEach(({ values, inferenceMs }, i) => {
        const entry = compare.entries[i];
        const best = values.reduce((b, v, k) => (v > values[b] ? k : b), 0);
        const label = entry.labels[best] ?? `Output[${best}]`;
        const s = entry.stats;
        if (s.label !== null && s.label !== label) s.switches++;
        s.frames++;
        s.hits += label === compare.expected ? 1 : 0;
        s.scoreSum += values[best];
        s.msSum += inferenceMs;
        s.label = label;
        s.score = values[best];
      });
      showCompare(false);
    })
    .catch((err) => {
      console.error(err);
      setCompareEnabled(false);
      setCompareInfo(`Vergleich fehlgeschlagen: ${err?.message ?? err}`, true);
    })
    .finally(() => {
      compare.running = null;
    });
}

let compareShown = 0;
/** Anzeige höchstens alle 150 ms neu aufbauen (die Statistik zählt trotzdem jedes Bild). */
function showCompare(force = true) {
  const now = performance.now();
  if (!force && now - compareShown < 150) return;
  compareShown = now;
  const pct = (v) => `${Math.round(v * 100)} %`;
  ui.compareResult.replaceChildren(
    ...compare.entries.map(({ title, stats: s }) => {
      const block = document.createElement('div');
      block.className = 'compare-entry';
      block.innerHTML = '<div class="compare-head"><span></span><strong></strong></div><div class="info"></div>';
      block.querySelector('span').textContent = title;
      block.querySelector('strong').textContent = s.label ? `${GESTURE_NAMES[s.label] ?? s.label} ${pct(s.score)}` : '–';
      const parts = s.frames
        ? [
            compare.expected ? `Treffer ${pct(s.hits / s.frames)}` : null,
            `Ø Sicherheit ${pct(s.scoreSum / s.frames)}`,
            `${s.switches} Wechsel`,
            `${s.frames} Bilder`,
            `${(s.msSum / s.frames).toFixed(2)} ms`,
          ]
        : ['noch keine Bilder ausgewertet'];
      block.querySelector('.info').textContent = parts.filter(Boolean).join(' · ');
      return block;
    }),
  );
}

ui.compareExpected.replaceChildren(
  new Option('– keine Angabe –', ''),
  ...Object.entries(GESTURE_NAMES).map(([label, name]) => new Option(name, label)),
);

// ---------------------------------------------------------------------------
// Trainingsdaten für das Gesten-Modell aufnehmen (siehe recording.js)
// ---------------------------------------------------------------------------

/** Gesten zur Auswahl; Tasten 1–4 wie bei model/capture_images.py (1 Stein, 2 Schere, 3 Papier, 4 nichts). */
const REC_GESTURES = ['rock', 'scissors', 'paper', 'nothing'];
/** Serie: so viele Datensätze, höchstens einer je Intervall (nur mit erkannter Hand), nach einem Countdown. */
const SERIES = { count: 50, intervalMs: 200, countdownMs: 3000 };

const trainingData = new TrainingData(GESTURE_INPUTS);
trainingData.person = ui.recPerson.value.trim(); // falls der Browser das Feld nach dem Neuladen wiederherstellt
const rec = {
  label: null, // gewählte Geste (Label in der CSV, wie labels.txt des Modells)
  series: null, // laufende Serie { startAt, saved, lastAt } oder null
};

function buildRecGestures() {
  ui.recGestures.replaceChildren(
    ...REC_GESTURES.map((label, i) => {
      const option = document.createElement('label');
      option.innerHTML = '<input type="radio" name="rec-gesture" /><span></span><kbd></kbd>';
      const input = option.querySelector('input');
      input.value = label;
      input.addEventListener('change', () => selectRecGesture(label));
      option.querySelector('span').textContent = GESTURE_NAMES[label];
      option.querySelector('kbd').textContent = i + 1;
      return option;
    }),
  );
}

function selectRecGesture(label) {
  if (rec.series) return; // während einer Serie bleibt die Geste fest
  rec.label = label;
  ui.recGestures.querySelector(`input[value="${label}"]`).checked = true;
  setRecInfo(`Geste: ${GESTURE_NAMES[label]} – jetzt mit der Hand zeigen und speichern.`);
  updateRecUi();
}

/** Speichert die gerade erkannte Hand mit der gewählten Geste; meldet, warum nicht, und gibt dann false zurück. */
function saveRecSample() {
  const problem = !rec.label
    ? 'Erst eine Geste wählen (Tasten 1–4).'
    : !camera.running
      ? 'Kamera aktivieren – gespeichert wird die Hand vor der Kamera.'
      : !state.hand
        ? 'Keine Hand erkannt – nichts gespeichert.'
        : null;
  if (problem) {
    setRecInfo(problem, true);
    return false;
  }
  trainingData.add(rec.label, state.hand, state.handActuators);
  // Aufleuchten der Kameravorschau als Bestätigung (Animation neu starten)
  ui.cameraPreview.classList.remove('saved');
  void ui.cameraPreview.offsetWidth;
  ui.cameraPreview.classList.add('saved');
  const hand = HANDEDNESS[state.hand.handedness] ?? state.hand.handedness;
  setRecInfo(`Gespeichert: ${GESTURE_NAMES[rec.label]} (${hand} Hand)`);
  updateRecUi();
  return true;
}

function toggleSeries() {
  if (rec.series) return stopSeries('Serie abgebrochen.');
  if (!rec.label) return setRecInfo('Erst eine Geste wählen (Tasten 1–4).', true);
  if (!camera.running) return setRecInfo('Kamera aktivieren – gespeichert wird die Hand vor der Kamera.', true);
  rec.series = { startAt: performance.now() + SERIES.countdownMs, saved: 0, lastAt: -Infinity };
  updateRecUi();
}

function stopSeries(message, isError = false) {
  rec.series = null;
  setRecInfo(message, isError);
  updateRecUi();
}

/** Je Kamerabild aufgerufen: nimmt während einer Serie höchstens alle SERIES.intervalMs einen Datensatz auf. */
function recordSeriesFrame() {
  const series = rec.series;
  if (!series) return;
  const now = performance.now();
  if (now >= series.startAt && now - series.lastAt >= SERIES.intervalMs && state.hand) {
    series.lastAt = now;
    if (saveRecSample()) series.saved++;
    if (series.saved >= SERIES.count) {
      return stopSeries(`Serie fertig: ${SERIES.count} Datensätze ${GESTURE_NAMES[rec.label]}.`);
    }
  }
  updateRecUi();
}

function setRecInfo(text, isError = false) {
  ui.recInfo.textContent = text;
  ui.recInfo.classList.toggle('error', isError);
}

function updateRecUi() {
  const { series } = rec;
  const name = rec.label && GESTURE_NAMES[rec.label];
  const empty = trainingData.length === 0;
  ui.recSave.textContent = name ? `Als ${name} speichern (Leertaste)` : 'Speichern (Leertaste)';
  ui.recSave.disabled = !rec.label || !!series;
  ui.recSeries.textContent = series ? 'Serie abbrechen' : `Serie: ${SERIES.count} Datensätze, ${1000 / SERIES.intervalMs} pro Sekunde`;
  ui.recSeries.disabled = !rec.label && !series;
  ui.recUndo.disabled = empty || !!series;
  ui.recClear.disabled = empty || !!series;
  ui.recDownload.disabled = empty;
  ui.recGestures.querySelectorAll('input').forEach((input) => { input.disabled = !!series; });

  const counts = trainingData.counts();
  const perGesture = REC_GESTURES.map((label) => `${GESTURE_NAMES[label]} ${counts.get(label) ?? 0}`).join(' · ');
  const pending = trainingData.changed && !empty ? ' – noch nicht heruntergeladen' : '';
  ui.recCounts.textContent = `${perGesture} (gesamt ${trainingData.length})${pending}`;

  if (series) {
    const wait = series.startAt - performance.now();
    setRecInfo(
      wait > 0
        ? `Serie startet in ${Math.ceil(wait / 1000)} s – ${name} zeigen und die Hand dabei etwas bewegen.`
        : `Serie läuft: ${series.saved}/${SERIES.count} ${name}${state.hand ? '' : ' · keine Hand im Bild, warte…'}`,
    );
  }
}

function undoRecSample() {
  const sample = trainingData.undo();
  if (sample) setRecInfo(`Gelöscht: letzter Datensatz (${GESTURE_NAMES[sample.label] ?? sample.label}).`);
  updateRecUi();
}

function clearRecSamples() {
  if (!trainingData.length) return;
  if (!confirm(`Alle ${trainingData.length} aufgenommenen Datensätze verwerfen?`)) return;
  trainingData.clear();
  setRecInfo('Alle Datensätze verworfen.');
  updateRecUi();
}

function downloadRecCsv() {
  const pad = (n) => String(n).padStart(2, '0');
  const d = new Date();
  const name = `gesten_${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}_${pad(d.getHours())}-${pad(d.getMinutes())}-${pad(d.getSeconds())}.csv`;
  const url = URL.createObjectURL(new Blob([trainingData.toCsv()], { type: 'text/csv' }));
  const link = Object.assign(document.createElement('a'), { href: url, download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  trainingData.markDownloaded();
  setRecInfo(`${trainingData.length} Datensätze als ${name} heruntergeladen – trainieren mit model/gesture/train_gesture_model.py.`);
  updateRecUi();
}

/** Tastatur nicht abfangen, solange in ein Textfeld oder eine Auswahl getippt wird. */
function isTyping(target) {
  if (target instanceof HTMLSelectElement || target instanceof HTMLTextAreaElement || target?.isContentEditable) return true;
  return target instanceof HTMLInputElement && !['checkbox', 'radio', 'range', 'button'].includes(target.type);
}

buildRecGestures();
updateRecUi();

// ---------------------------------------------------------------------------
// Ereignisse
// ---------------------------------------------------------------------------

ui.play.addEventListener('click', () => setPaused(!state.paused));
ui.reset.addEventListener('click', () => {
  if (!state.model) return;
  state.mujoco.mj_resetData(state.model, state.data);
  state.mujoco.mj_forward(state.model, state.data);
  restartClock();
  buildControls();
});
document.querySelectorAll('input[name="mode"]').forEach((r) =>
  r.addEventListener('change', () => setMode(r.value)),
);
ui.cameraToggle.addEventListener('click', toggleCamera);
ui.cameraFrameSize.addEventListener('change', () => setCameraConfig({ frameSize: ui.cameraFrameSize.value }));
ui.cameraPixelFormat.addEventListener('change', () => setCameraConfig({ pixelFormat: ui.cameraPixelFormat.value }));
ui.cameraQuality.addEventListener('input', () => setCameraConfig({ jpegQuality: Number(ui.cameraQuality.value) }));

ui.gestureWin.addEventListener('click', async () => {
  if (gestureState.winEnabled) return setGestureWinEnabled(false);
  try {
    if (!gestureState.model) await loadSelectedGestureModel();
    setGestureEnabled(true);
    setGestureWinEnabled(true);
  } catch (err) {
    showGestureError(err);
  }
});

ui.compareToggle.addEventListener('click', () =>
  toggleCompare().catch((err) => {
    console.error(err);
    setCompareInfo(err.message, true);
  }),
);
ui.compareReset.addEventListener('click', resetCompare);
ui.compareExpected.addEventListener('change', () => {
  compare.expected = ui.compareExpected.value;
  resetCompare();
});

ui.recPerson.addEventListener('input', () => { trainingData.person = ui.recPerson.value.trim(); });
ui.recSave.addEventListener('click', saveRecSample);
ui.recSeries.addEventListener('click', toggleSeries);
ui.recUndo.addEventListener('click', undoRecSample);
ui.recClear.addEventListener('click', clearRecSamples);
ui.recDownload.addEventListener('click', downloadRecCsv);
// Leertaste speichert, 1–4 wählen die Geste. Die Leertaste würde sonst die Seite scrollen bzw. den gerade fokussierten
// Knopf oder Schalter auslösen, deshalb wird sie auch beim Loslassen abgefangen.
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.altKey || e.metaKey || isTyping(e.target)) return;
  if (e.code === 'Space') {
    e.preventDefault();
    if (!e.repeat && !rec.series) saveRecSample();
  } else if (REC_GESTURES[Number(e.key) - 1]) {
    selectRecGesture(REC_GESTURES[Number(e.key) - 1]);
  }
});
document.addEventListener('keyup', (e) => {
  if (e.code === 'Space' && !isTyping(e.target)) e.preventDefault();
});
// Warnt vor dem Schließen oder Neuladen, solange Aufnahmen nicht heruntergeladen sind.
window.addEventListener('beforeunload', (e) => {
  if (trainingData.changed && trainingData.length) e.preventDefault();
});

ui.gestureToggle.addEventListener('click', () => toggleGestureModel().catch(showGestureError));
ui.gestureModelSelect.addEventListener('change', () =>
  loadSelectedGestureModel().then(() => setGestureEnabled(true)).catch(showGestureError),
);
ui.gestureOpen.addEventListener('click', () => ui.gestureFileInput.click());
ui.gestureFileInput.addEventListener('change', async () => {
  const files = [...ui.gestureFileInput.files];
  ui.gestureFileInput.value = '';
  const file = files.find((f) => f.name.toLowerCase().endsWith('.tflite'));
  const labelsFile = files.find((f) => f.name.toLowerCase().endsWith('.txt'));
  if (!file) return showGestureError(new Error('Bitte eine .tflite-Datei auswählen (dazu optional labels.txt).'));
  const labels = labelsFile ? parseLabels(await labelsFile.text()) : [];
  gestureState.sources.push({ label: `Datei: ${file.name}`, source: file, name: file.name, labels });
  fillGestureModelSelect(gestureState.sources.length - 1);
  loadSelectedGestureModel().then(() => setGestureEnabled(true)).catch(showGestureError);
});

ui.modelSelect.addEventListener('change', () => {
  if (ui.modelSelect.value) guarded(() => loadServed(ui.modelSelect.value));
});
ui.entrySelect.addEventListener('change', () =>
  guarded(() => loadFiles(state.files, ui.entrySelect.value, ui.entrySelect.value)),
);

$('open-folder').addEventListener('click', () => ui.folderInput.click());
$('open-files').addEventListener('click', () => ui.filesInput.click());
ui.folderInput.addEventListener('change', () => {
  const list = [...ui.folderInput.files].map((file) => ({ path: file.webkitRelativePath, file }));
  guarded(() => loadLocal(list, list[0]?.path.split('/')[0] ?? 'Ordner'));
  ui.folderInput.value = '';
});
ui.filesInput.addEventListener('change', () => {
  const list = [...ui.filesInput.files].map((file) => ({ path: file.name, file }));
  guarded(() => loadLocal(list, 'Lokale Dateien'));
  ui.filesInput.value = '';
});

let dragDepth = 0;
ui.viewport.addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; ui.dropOverlay.hidden = false; });
ui.viewport.addEventListener('dragleave', () => { if (--dragDepth <= 0) ui.dropOverlay.hidden = true; });
ui.viewport.addEventListener('dragover', (e) => e.preventDefault());
ui.viewport.addEventListener('drop', (e) => {
  e.preventDefault();
  dragDepth = 0;
  ui.dropOverlay.hidden = true;
  const items = e.dataTransfer.items;
  guarded(async () => {
    const list = await collectDropped(items);
    await loadLocal(list, list[0]?.path.split('/')[0] ?? 'Abgelegte Dateien');
  });
});

/** Setzt Aktuator-Sollwerte nach Name (wirksam im Physik-Modus). */
function setControls(values) {
  const { mujoco, model, data } = state;
  for (const [actName, v] of Object.entries(values)) {
    const id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR.value, actName);
    if (id >= 0) data.ctrl[id] = v;
  }
  if (state.mode === 'physics') state.sliders.forEach((s) => s.refresh());
}

// Schnittstelle für spätere Anbindung (z. B. Posenschätzung): window.sim.setJoints({ index_mcp: 0.5 })
window.sim = {
  get model() { return state.model; },
  get data() { return state.data; },
  get mujoco() { return state.mujoco; },
  /** Zuletzt erkannte Hand der Kamera ({ landmarks, worldLandmarks, handedness, score }) oder null. */
  get hand() { return state.hand; },
  /** Daraus berechnete 8 Aktuator-Stellungen in rad (Reihenfolge wie gestureModel.inputs) oder null. */
  get handActuators() { return state.handActuators; },
  /** Raspberry Pi (siehe piLink.js): Hand relativ zum Handgelenk, daraus berechnete Aktuator-Stellungen, Geste. */
  pi: {
    /** Relay erreichbar? */
    get connected() { return pi.connected; },
    /** Zuletzt gesendete Hand { landmarks, handedness, score } oder null. */
    get hand() { return pi.hand; },
    /** Daraus berechnete 8 Aktuator-Stellungen in rad (Reihenfolge wie gestureModel.inputs) oder null. */
    get actuators() { return pi.actuators; },
    /** Zuletzt erkannte Geste { label, score } oder null. */
    get gesture() { return pi.gesture; },
    /** Steuert der Pi gerade die Hand? */
    get active() { return piDrivesHand(); },
    /** Vom Pi gemeldete Schwellenwerte { values, saved } je Geste oder null (dort läuft kein Gesten-Modell). */
    get gestureThresholds() { return pi.gestureThresholds; },
  },
  /** Schwellenwerte der Gestenerkennung (0–1) für das Gesten-Modell der Webcam und den Pi: { rock, paper, scissors }. */
  get gestureThresholds() { return { ...thresholds.values }; },
  /** Ändert Schwellenwerte wie die Regler, auch auf dem Pi, z. B. setGestureThresholds({ rock: 0.7 }). */
  setGestureThresholds(changes) {
    thresholds.change(changes);
    return this.gestureThresholds;
  },
  /** Behält die Schwellenwerte wie „Speichern“, im Browser und auf dem Pi. */
  saveGestureThresholds() { thresholds.save(); },
  /** Kamera (siehe camera.js). */
  camera: {
    /** Läuft die Kamera? */
    get running() { return camera.running; },
    /** Einstellung { frameSize, pixelFormat, jpegQuality }. */
    get config() { return { ...camera.config }; },
    /** Letztes Kamerabild ({ buf, len, width, height, format, timestamp }) oder null. */
    get frame() { return camera.frame; },
    /** Ändert die Einstellung, auch bei laufender Kamera, z. B. setConfig({ frameSize: 'HD', pixelFormat: 'JPEG' }). */
    setConfig(changes) {
      setCameraConfig(changes);
      return { ...camera.config };
    },
  },
  /** Setzt Gelenkwinkel (rad bzw. m) nach Name und aktualisiert die Kinematik. */
  setJoints(values) {
    const { mujoco, model, data } = state;
    for (const [jointName, v] of Object.entries(values)) {
      const id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT.value, jointName);
      if (id >= 0) data.qpos[model.jnt_qposadr[id]] = v;
    }
    forward();
    if (state.mode === 'kinematic') state.sliders.forEach((s) => s.refresh());
  },
  /** Setzt Aktuator-Sollwerte nach Name (wirksam im Physik-Modus). */
  setControls,
  /** Gesten-Modell, Eingabe Aktuatoren oder normierte Landmarken (siehe gestureModel.js). */
  gestureModel: {
    /** Reihenfolge der Eingabe bei Modellen mit Aktuatoren als Eingabe. */
    inputs: GESTURE_INPUTS,
    /** Geladenes Modell { name, size, inputType, labels, operators } oder null. */
    get info() {
      const m = gestureState.model;
      return m && { name: m.name, size: m.size, inputType: m.inputType, labels: [...gestureState.labels], operators: m.operators };
    },
    /** Letztes Ergebnis { inputs, values, label, score, inferenceMs } oder null. */
    get result() { return gestureState.result; },
    /** Lädt ein Modell (URL, File oder Uint8Array) mit Beschriftung (labels.txt-Text oder Array) und startet es. */
    async load(source, labels = [], name = String(source)) {
      await loadGestureModel({ source, name, labels: typeof labels === 'string' ? parseLabels(labels) : labels });
      setGestureEnabled(true);
      return this.info;
    },
    /**
     * Wertet eigene Werte aus (8 Aktuator-Stellungen in rad bzw. 63 normierte Landmarken, je nach Modell);
     * ohne Argument die zuletzt von der Kamera erkannte Hand.
     */
    async run(values) {
      if (!gestureState.model) throw new Error('Kein Gesten-Modell geladen.');
      values ??= state.hand && gestureInputs(gestureState.model.inputType, state.hand);
      if (!values) throw new Error('Keine Werte übergeben und keine Hand von der Kamera erkannt.');
      const { values: scores } = await gestureState.model.run(values);
      const best = scores.reduce((b, v, i) => (v > scores[b] ? i : b), 0);
      return { values: scores, label: gestureState.labels[best] ?? `Output[${best}]`, score: scores[best] };
    },
  },
  /** Modellvergleich (live): je mitgeliefertem Modell { title, inputType, stats } mit der Statistik seit dem Start. */
  get compare() {
    return compare.entries.map(({ title, model, stats }) => ({ title, inputType: model.inputType, stats: { ...stats } }));
  },
  /** Aufgenommene Trainingsdaten für das Gesten-Modell (siehe recording.js). */
  recording: {
    /** Anzahl Datensätze. */
    get count() { return trainingData.length; },
    /** Anzahl je Geste, z. B. { rock: 50, paper: 12 }. */
    get counts() { return Object.fromEntries(trainingData.counts()); },
    /** Inhalt der CSV-Datei, wie „CSV herunterladen“ sie speichert. */
    toCsv() { return trainingData.toCsv(); },
  },
};

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------

requestAnimationFrame(frame);

guarded(async () => {
  state.mujoco = await getMujoco();
  state.served = await listServedModels();
  ui.modelSelect.replaceChildren(
    new Option('– auswählen –', ''),
    ...state.served.map((m) => new Option(m.folder, m.folder)),
  );
  // Startmodell: ?model=<ordner> in der URL, sonst die Amazing Hand, sonst demo_hand.
  const wanted = [new URLSearchParams(location.search).get('model'), 'amazing_hand', 'demo_hand'];
  const initial =
    wanted.map((f) => state.served.find((m) => m.folder === f)).find(Boolean) ?? state.served[0];
  if (initial) {
    ui.modelSelect.value = initial.folder;
    await loadServed(initial.folder);
  } else {
    setStatus('Kein Modell in public/models gefunden – Ordner öffnen oder hierher ziehen.');
  }
});
