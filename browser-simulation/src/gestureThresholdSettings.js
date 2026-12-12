// Verwaltet die Schwellenwerte der Gestenerkennung in der Simulation: ändern, speichern und mit dem Raspberry Pi abgleichen.
//
// Eine Änderung gilt sofort, auch auf dem Pi, aber nur bis zum Neuladen der Seite bzw. Neustart des Pi. Erst save() behält
// die Werte: im Browser (localStorage) und auf dem Pi (Datei, siehe pi/gesture_threshold.py).
// Solange ein Pi Schwellenwerte meldet, gelten dessen Werte. Ausnahme: Wurde gespeichert, ohne dass der Pi es bestätigt hat
// (z. B. weil er aus war), bekommt er die gespeicherten Werte, sobald er sich meldet.

import {
  DEFAULT_GESTURE_THRESHOLD, gestureThresholdsMessage, parseThresholds, sameThresholds, thresholdFor, uniformThresholds,
} from './gestureThreshold.js';

const STORAGE_KEY = 'gestureThresholds';
/**
 * So lange nach einer Änderung gilt der eigene Wert, auch wenn der Pi noch den alten meldet (er übernimmt den neuen erst mit
 * seinem nächsten Bild). Danach gilt wieder der Wert des Pi, falls er die Änderung nicht übernommen hat.
 */
const HOLD_MS = 1000;
/** Bestätigt der Pi das Speichern nicht, wird es im Abstand HOLD_MS insgesamt so oft versucht. */
const MAX_ATTEMPTS = 3;

export class GestureThresholdSettings {
  /**
   * @param {object} options
   * @param {() => Storage} options.storage  liefert localStorage (als Funktion, weil schon der Zugriff verboten sein kann)
   * @param {(message: string) => void} options.send  schickt eine Nachricht an den Pi (ohne Verbindung: nichts)
   * @param {() => void} options.onChange  nach jeder Änderung von values, saved oder pending
   * @param {() => number} [options.now]  Uhr in ms
   */
  constructor({ storage, send, onChange, now = () => performance.now() }) {
    Object.assign(this, { storage, send, onChange, now });
    const stored = this.load();
    this.saved = stored?.values ?? uniformThresholds(DEFAULT_GESTURE_THRESHOLD);
    this.values = this.saved; // gerade gültige Werte; wird nur als Ganzes ersetzt
    this.pending = stored?.pending ?? false; // gespeichert, aber noch nicht vom Pi bestätigt
    this.storageFailed = false; // der Browser hat das Speichern abgelehnt
    this.changedAt = -Infinity;
    this.sentAt = -Infinity;
    this.attempts = 0;
  }

  get isSaved() { return sameThresholds(this.values, this.saved); }

  /** Der Pi ist verbunden, hat das Speichern aber trotz mehrerer Versuche nicht bestätigt. */
  get piFailed() { return this.pending && this.attempts >= MAX_ATTEMPTS && this.now() - this.sentAt >= HOLD_MS; }

  /** Erreicht die Geste ({ label, score } oder null) ihren Schwellenwert? */
  accepts(gesture) { return !!gesture && gesture.score >= thresholdFor(this.values, gesture.label); }

  /** Ändert die Werte einzelner oder aller Gesten, z. B. change({ rock: 0.7 }); gilt sofort, auch auf dem Pi. */
  change(changes) {
    const values = parseThresholds({ ...this.values, ...changes });
    if (!values) throw new RangeError('Ein Schwellenwert muss eine Zahl von 0 bis 1 sein.');
    this.values = values;
    this.changedAt = this.now();
    this.send(gestureThresholdsMessage(values));
    this.onChange();
  }

  /** Behält die aktuellen Werte im Browser und auf dem Pi. */
  save() {
    this.saved = this.values;
    this.pending = true;
    this.attempts = 0;
    this.store();
    this.sendSaved();
    this.onChange();
  }

  /** Der Pi meldet sich (wieder): ausstehendes Speichern von vorn versuchen. */
  onPiConnected() { this.attempts = 0; }

  /** Je Nachricht vom Pi: report = { values, saved } oder null (dort läuft kein Gesten-Modell). */
  onPiReport(report) {
    if (!report) return;
    if (!sameThresholds(report.saved, this.saved)) {
      if (!this.pending) {
        this.saved = report.saved; // auf dem Pi gespeichert, z. B. von einem anderen Browser aus
        this.store();
        this.onChange();
      } else if (!this.piFailed) {
        if (this.attempts < MAX_ATTEMPTS && this.now() - this.sentAt >= HOLD_MS) this.sendSaved();
        return; // die eigenen Werte gelten, bis der Pi sie übernommen hat
      }
    } else if (this.pending) {
      this.pending = false;
      this.store();
      this.onChange();
    }
    if (sameThresholds(report.values, this.values) || this.now() - this.changedAt < HOLD_MS) return;
    this.values = report.values;
    this.onChange();
  }

  sendSaved() {
    this.attempts++;
    this.sentAt = this.now();
    this.send(gestureThresholdsMessage(this.saved, true));
  }

  store() {
    try {
      this.storage().setItem(STORAGE_KEY, JSON.stringify({ values: this.saved, pending: this.pending }));
      this.storageFailed = false;
    } catch (err) {
      console.warn('Schwellenwerte konnten im Browser nicht gespeichert werden:', err);
      this.storageFailed = true;
    }
  }

  load() {
    try {
      const stored = JSON.parse(this.storage().getItem(STORAGE_KEY));
      const values = parseThresholds(stored?.values);
      return values && { values, pending: stored.pending === true };
    } catch {
      return null; // nichts Lesbares gespeichert: Standardwerte
    }
  }
}
