// Schwellenwerte der Gestenerkennung (SCRUM-44), einer je Geste: Eine erkannte Geste zählt erst ab dieser Sicherheit
// (Score 0–1, „ab“ heißt: Score >= Schwellenwert). Darunter schickt der Raspberry Pi sie nicht weiter (später auch nicht
// an die Amazing Hand), und die Simulation reagiert nicht darauf. „Keine Geste“ (nothing) braucht keinen Schwellenwert.
//
// Der Pi meldet seine Werte in jeder Nachricht ("gestureThresholds", siehe piLink.js). Die Simulation ändert sie über das
// Relay mit
//   { "type": "gestureThresholds", "values": { "rock": 0.7, "paper": 0.8, "scissors": 0.8 }, "save": false }
// "save": true heißt, dass der Pi die Werte auch für den nächsten Start behält.
// Diese Datei läuft im Browser und im Relay (Node.js). Ändern und Speichern: siehe gestureThresholdSettings.js.

/** Gesten mit Schwellenwert und Standardwert, gleich wie in pi/gesture_threshold.py. */
export const THRESHOLD_GESTURES = ['rock', 'paper', 'scissors'];
export const DEFAULT_GESTURE_THRESHOLD = 0.8;
const NO_GESTURE = 'nothing';

const TYPE = 'gestureThresholds';

/** Gültiger Schwellenwert: eine Zahl von 0 bis 1. */
export const isGestureThreshold = (value) => Number.isFinite(value) && value >= 0 && value <= 1;

/** Gleicher Schwellenwert für alle Gesten. */
export const uniformThresholds = (value) => Object.fromEntries(THRESHOLD_GESTURES.map((gesture) => [gesture, value]));

/** Prüft Werte für alle Gesten und gibt sie ohne weitere Felder zurück, sonst null. */
export function parseThresholds(values) {
  if (!THRESHOLD_GESTURES.every((gesture) => isGestureThreshold(values?.[gesture]))) return null;
  return Object.fromEntries(THRESHOLD_GESTURES.map((gesture) => [gesture, values[gesture]]));
}

export const sameThresholds = (a, b) => THRESHOLD_GESTURES.every((gesture) => a[gesture] === b[gesture]);

/** Schwellenwert für eine Geste; Gesten eines anderen Modells haben den Standardwert. */
export function thresholdFor(values, label) {
  if (label === NO_GESTURE) return 0;
  return THRESHOLD_GESTURES.includes(label) ? values[label] : DEFAULT_GESTURE_THRESHOLD;
}

/** Nachricht Simulation → Pi, die die Schwellenwerte setzt und auf Wunsch speichert. */
export function gestureThresholdsMessage(values, save = false) {
  const valid = parseThresholds(values);
  if (!valid) throw new RangeError('Je Geste ist ein Schwellenwert von 0 bis 1 nötig.');
  return JSON.stringify({ type: TYPE, values: valid, save });
}

/**
 * Prüft eine Nachricht der Simulation an den Pi (im Relay) und gibt sie neu verpackt zurück, sonst null. So erreicht den
 * Pi nie etwas anderes als gültige Schwellenwerte.
 * @param {string} text
 */
export function parseGestureThresholdsMessage(text) {
  let msg;
  try {
    msg = JSON.parse(text);
  } catch {
    return null;
  }
  return msg?.type === TYPE && parseThresholds(msg.values) ? gestureThresholdsMessage(msg.values, msg.save === true) : null;
}
