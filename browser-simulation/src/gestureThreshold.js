// Schwellenwert der Gestenerkennung (SCRUM-44): Eine erkannte Geste zählt erst ab dieser Sicherheit (Score 0–1, „ab“
// heißt: Score >= Schwellenwert). Darunter schickt der Raspberry Pi sie nicht weiter (später auch nicht an die Amazing
// Hand), und die Simulation reagiert nicht darauf.
//
// Festgelegt wird der Wert auf dem Pi (run_hand_tracking.py --gesture-threshold). Der Pi meldet ihn in jeder Nachricht
// ("gestureThreshold", siehe piLink.js). Die Simulation kann ihn ändern und schickt dafür über das Relay
//   { "type": "gestureThreshold", "value": 0.7 }
// an den Pi. Diese Datei läuft im Browser und im Relay (Node.js).

/** Standardwert, gleich wie DEFAULT_THRESHOLD in pi/gesture_threshold.py. */
export const DEFAULT_GESTURE_THRESHOLD = 0.8;

const TYPE = 'gestureThreshold';

/** Gültiger Schwellenwert: eine Zahl von 0 bis 1. */
export const isGestureThreshold = (value) => Number.isFinite(value) && value >= 0 && value <= 1;

/** Nachricht Simulation → Pi, die den Schwellenwert setzt. */
export function gestureThresholdMessage(value) {
  if (!isGestureThreshold(value)) throw new RangeError(`Der Schwellenwert muss zwischen 0 und 1 liegen: ${value}`);
  return JSON.stringify({ type: TYPE, value });
}

/**
 * Prüft eine Nachricht der Simulation an den Pi (im Relay) und gibt sie neu verpackt zurück, sonst null. So erreicht den
 * Pi nie etwas anderes als ein gültiger Schwellenwert.
 * @param {string} text
 */
export function parseGestureThresholdMessage(text) {
  let msg;
  try {
    msg = JSON.parse(text);
  } catch {
    return null;
  }
  return msg?.type === TYPE && isGestureThreshold(msg.value) ? gestureThresholdMessage(msg.value) : null;
}
