// Verbindung zum Raspberry Pi über das Relay im Dev-Server (siehe piRelay.js): Der Pi erkennt die Hand und die Geste und
// schickt beides per WebSocket; die Simulation lässt ihre Hand damit der echten Hand folgen.
//
// Nachricht vom Pi (JSON-Text):
//   { "type": "hand",
//     "hand": { "relativeLandmarks": [[x, y, z] × 21], "handedness": "Right", "score": 0.98 } | null,
//     "gesture": { "label": "rock", "score": 0.97 } | null,
//     "gestureThresholds": { "values": { "rock": 0.7, "paper": 0.8, "scissors": 0.8 }, "saved": { … } } }
// relativeLandmarks sind die MediaPipe-worldLandmarks in m, bezogen auf das Handgelenk (Landmarke 0 abgezogen, also
// Handgelenk = [0, 0, 0]). Die Umrechnung in Aktuator-Stellungen (handMapping.js) nutzt nur Differenzen und liefert mit
// diesen Werten dasselbe wie mit den Original-worldLandmarks.
// gestureThresholds sind die Schwellenwerte des Pi je Geste (siehe gestureThreshold.js): die gerade gültigen (values) und
// die nach einem Neustart (saved). Gesten mit geringerer Sicherheit schickt er nicht (gesture = null). Das Feld fehlt, wenn
// auf dem Pi kein Gesten-Modell läuft.
// Vom Relay kommt außerdem { "type": "status", "pi": n, "sim": m }: Anzahl verbundener Raspberry Pis und Simulationen.
// In die Gegenrichtung gehen nur neue Schwellenwerte (gestureThresholdsMessage in gestureThreshold.js).

import { parseThresholds } from './gestureThreshold.js';

export const SIM_PATH = '/sim';
const LANDMARK_COUNT = 21;
const RETRY_MS = [250, 500, 1000, 2000, 5000];

const isPoint = (p) => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite);

/**
 * Prüft eine Nachricht vom Relay und gibt sie als Objekt zurück, oder null, wenn sie ungültig ist.
 * Ungültige Nachrichten werden verworfen, damit nie halbe Daten die Hand verstellen.
 * @param {string} text
 * @returns {{type: 'hand', hand: {landmarks: number[][], handedness: string|null, score: number|null}|null,
 *            gesture: {label: string, score: number}|null, gestureThresholds: {values: object, saved: object}|null}
 *          | {type: 'status', pi: number, sim: number} | null}
 */
export function parsePiMessage(text) {
  let msg;
  try {
    msg = JSON.parse(text);
  } catch {
    return null;
  }
  if (msg?.type === 'status') {
    return Number.isInteger(msg.pi) && Number.isInteger(msg.sim) ? { type: 'status', pi: msg.pi, sim: msg.sim } : null;
  }
  if (msg?.type !== 'hand') return null;

  let hand = null;
  if (msg.hand != null) {
    const points = msg.hand.relativeLandmarks;
    if (!Array.isArray(points) || points.length !== LANDMARK_COUNT || !points.every(isPoint)) return null;
    hand = {
      landmarks: points,
      handedness: typeof msg.hand.handedness === 'string' ? msg.hand.handedness : null,
      score: Number.isFinite(msg.hand.score) ? msg.hand.score : null,
    };
  }
  const g = msg.gesture;
  const gesture = g && typeof g.label === 'string' && Number.isFinite(g.score) ? { label: g.label, score: g.score } : null;
  const values = parseThresholds(msg.gestureThresholds?.values);
  const saved = parseThresholds(msg.gestureThresholds?.saved);
  return { type: 'hand', hand, gesture, gestureThresholds: values && saved && { values, saved } };
}

/** WebSocket-Verbindung zum Relay mit automatischem Wiederverbinden. */
export class PiLink {
  /**
   * @param {object} handlers
   * @param {(msg: object) => void} handlers.onHand  je Nachricht mit Handdaten (siehe parsePiMessage)
   * @param {(info: {connected: boolean, pi: number|null}) => void} handlers.onStatus  Relay erreichbar? Pis verbunden?
   */
  constructor({ onHand, onStatus }, url = defaultUrl()) {
    Object.assign(this, { onHand, onStatus, url });
    this.socket = null;
    this.timer = null;
    this.attempt = 0;
    this.closed = true;
  }

  start() {
    if (!this.closed) return;
    this.closed = false;
    this.connect();
  }

  stop() {
    this.closed = true;
    clearTimeout(this.timer);
    this.socket?.close();
    this.socket = null;
  }

  /** Schickt dem Pi (über das Relay) eine Nachricht; ohne Verbindung zum Relay geht sie verloren. */
  send(message) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(message);
  }

  connect() {
    const socket = new WebSocket(this.url);
    this.socket = socket;
    socket.onopen = () => {
      this.attempt = 0;
      this.onStatus({ connected: true, pi: null });
    };
    socket.onmessage = (event) => {
      if (typeof event.data !== 'string') return;
      const msg = parsePiMessage(event.data);
      if (msg?.type === 'hand') this.onHand(msg);
      else if (msg?.type === 'status') this.onStatus({ connected: true, pi: msg.pi });
    };
    socket.onclose = () => {
      if (this.socket !== socket) return; // alte, bereits ersetzte Verbindung
      this.socket = null;
      this.onStatus({ connected: false, pi: null });
      if (this.closed) return;
      this.timer = setTimeout(() => this.connect(), RETRY_MS[Math.min(this.attempt++, RETRY_MS.length - 1)]);
    };
    socket.onerror = () => {}; // onclose folgt und kümmert sich um alles
  }
}

function defaultUrl() {
  return `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${SIM_PATH}`;
}
