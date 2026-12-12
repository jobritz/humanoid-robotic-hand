// Gesten-Modell (erzeugt mit model/gesture/train_gesture_model.py): Hand rein, je Geste eine Wahrscheinlichkeit raus.
// Läuft im Browser mit LiteRT.js. Zwei Eingabe-Varianten (SCRUM-43), erkannt an der Eingabegröße des Modells:
//   actuators  [1, 8]   Aktuator-Stellungen in rad (handMapping.js: landmarksToActuators)
//   landmarks  [1, 63]  21 Landmarken normiert (handMapping.js: landmarksToFeatures)
import { loadLiteRt, loadAndCompile, Tensor } from '@litertjs/core';
import { readTfliteInfo, withStaticShapes } from './tfliteInfo.js';
import { landmarksToActuators, landmarksToFeatures, LANDMARK_FEATURE_COUNT } from './handMapping.js';

let liteRtPromise;

/** Lädt die WASM-Laufzeit von LiteRT.js genau einmal (bereitgestellt unter /litert/, siehe vite.config.js). */
function getLiteRt() {
  liteRtPromise ??= loadLiteRt(`${import.meta.env.BASE_URL}litert/`).catch((err) => {
    liteRtPromise = undefined; // beim nächsten Versuch erneut laden
    throw new Error(`LiteRT.js konnte nicht geladen werden: ${err?.message ?? err}`, { cause: err });
  });
  return liteRtPromise;
}

async function readBytes(source) {
  if (source instanceof Uint8Array) return source;
  if (source instanceof Blob) return new Uint8Array(await source.arrayBuffer());
  const res = await fetch(source);
  if (!res.ok) throw new Error(`Modell nicht gefunden: ${source} (HTTP ${res.status})`);
  return new Uint8Array(await res.arrayBuffer());
}

/** Reihenfolge der Eingabe – wie ACTUATORS in model/gesture/gesture_common.py und die Aktuatoren in MuJoCo.xml. */
export const GESTURE_INPUTS = [
  'index_flex', 'index_abd',
  'middle_flex', 'middle_abd',
  'ring_flex', 'ring_abd',
  'thumb_flex', 'thumb_abd',
];

/** Eingabe-Varianten, Schlüssel wie INPUT_TYPES in model/gesture/gesture_common.py. */
export const GESTURE_INPUT_TYPES = {
  actuators: { size: GESTURE_INPUTS.length, name: 'Aktuatoren', description: '8 Aktuator-Stellungen' },
  landmarks: { size: LANDMARK_FEATURE_COUNT, name: 'Landmarken', description: '21 Landmarken normiert' },
};

/** Eingabe des Modells für eine erkannte Hand (handTracking.js: { worldLandmarks, handedness }). */
export function gestureInputs(inputType, hand) {
  return inputType === 'landmarks'
    ? landmarksToFeatures(hand.worldLandmarks, hand.handedness)
    : landmarksToActuators(hand.worldLandmarks);
}

// Mitgelieferte Modelle: je Unterordner von model/gesture/output/ (z. B. actuators/, landmarks/) ein gesture.tflite mit
// labels.txt daneben. Liegt dort eine PLATZHALTER.md, ist das Modell nur mit künstlichen Daten trainiert.
const OUTPUT = '../../model/gesture/output/';
const bundled = import.meta.glob('../../model/gesture/output/*/gesture.tflite', { query: '?url', import: 'default', eager: true });
const bundledLabels = import.meta.glob('../../model/gesture/output/*/labels.txt', { query: '?raw', import: 'default', eager: true });
const bundledPlaceholders = import.meta.glob('../../model/gesture/output/*/PLATZHALTER.md', { query: '?raw', eager: true });

/** Mitgelieferte Modelle: [{ folder, url, labels, placeholder }], sortiert nach Ordner (sonst leer → „Datei öffnen…“). */
export const BUNDLED_GESTURE_MODELS = Object.entries(bundled)
  .map(([path, url]) => {
    const folder = path.slice(OUTPUT.length, -'/gesture.tflite'.length);
    return {
      folder,
      url,
      labels: parseLabels(bundledLabels[`${OUTPUT}${folder}/labels.txt`] ?? ''),
      placeholder: `${OUTPUT}${folder}/PLATZHALTER.md` in bundledPlaceholders,
    };
  })
  .sort((a, b) => a.folder.localeCompare(b.folder));

export function parseLabels(text) {
  return text
    .split(/\r?\n/)
    .filter((line) => line.includes('='))
    .map((line) => line.replace(/^Output\[\d+\]\s*=\s*/, '').trim());
}

export class GestureModel {
  /** @param {string | URL | Blob | Uint8Array} source URL, Datei oder Inhalt der .tflite-Datei */
  static async load(source, { name = String(source) } = {}) {
    const bytes = await readBytes(source);
    const info = readTfliteInfo(bytes);
    const input = checkInput(info);
    await getLiteRt();
    const compiled = await loadAndCompile(withStaticShapes(bytes), { accelerator: 'wasm' });
    return new GestureModel(compiled, { ...info, input, name, size: bytes.length });
  }

  constructor(compiled, { input, outputs, operators, name, size }) {
    Object.assign(this, { compiled, input, outputs, operators, name, size });
  }

  /** Eingabe-Variante: 'actuators' oder 'landmarks' (siehe GESTURE_INPUT_TYPES). */
  get inputType() {
    return this.input.type;
  }

  /** Wertet eine erkannte Hand aus (Vorverarbeitung passend zur Eingabe-Variante). */
  runHand(hand) {
    return this.run(gestureInputs(this.inputType, hand));
  }

  /**
   * @param {number[]} values Eingabe des Modells: 8 Stellungen in rad (Reihenfolge wie GESTURE_INPUTS) bzw. 63 normierte
   *   Landmarken – je nach inputType
   * @returns {Promise<{values: number[], inferenceMs: number}>} Wahrscheinlichkeit je Geste
   */
  async run(values) {
    if (values.length !== this.input.size) {
      throw new Error(`Das Modell erwartet ${this.input.size} Eingabewerte, erhalten: ${values.length}`);
    }
    const data = this.input.dtype === 'float32' ? Float32Array.from(values) : quantize(values, this.input);
    const tensor = new Tensor(data, [1, this.input.size]);
    const start = performance.now();
    let results;
    try {
      results = await this.compiled.run(tensor);
    } finally {
      tensor.delete();
    }
    const out = results.flatMap((t, i) => {
      const raw = Array.from(t.toTypedArray());
      t.delete();
      const { scale: s, zeroPoint: z } = this.outputs[i];
      return s ? raw.map((q) => (q - z) * s) : raw;
    });
    return { values: out, inferenceMs: performance.now() - start };
  }

  delete() {
    this.compiled.delete();
  }
}

/** Erwartet genau eine Eingabe [1, 8] oder [1, 63] (float32 oder quantisiert int8/uint8). */
function checkInput({ inputs }) {
  if (inputs.length !== 1) throw new Error(`Das Modell hat ${inputs.length} Eingaben, erwartet wird genau eine.`);
  const [{ shape, dtype, scale, zeroPoint }] = inputs;
  const type = Object.keys(GESTURE_INPUT_TYPES).find((t) => GESTURE_INPUT_TYPES[t].size === shape[1]);
  if (shape.length !== 2 || shape[0] !== 1 || !type) {
    const expected = Object.values(GESTURE_INPUT_TYPES).map((t) => `[1, ${t.size}] (${t.description})`).join(' oder ');
    throw new Error(`Eingabe [${shape}] passt nicht – erwartet wird ${expected}. Ist das vielleicht ein Bildmodell?`);
  }
  if (!['float32', 'int8', 'uint8'].includes(dtype)) throw new Error(`Eingabetyp ${dtype} nicht unterstützt.`);
  return { type, size: shape[1], dtype, scale, zeroPoint };
}

function quantize(values, { dtype, scale, zeroPoint }) {
  const [min, max, Arr] = dtype === 'int8' ? [-128, 127, Int8Array] : [0, 255, Uint8Array];
  return Arr.from(values, (v) => Math.min(max, Math.max(min, Math.round(v / (scale || 1)) + zeroPoint)));
}
