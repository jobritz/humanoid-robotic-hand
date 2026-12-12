// Prüft die Schwellenwerte der Gestenerkennung (src/gestureThreshold.js): Werte je Geste, Nachricht Simulation → Pi.
// Ausführen: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_GESTURE_THRESHOLD,
  gestureThresholdsMessage,
  isGestureThreshold,
  parseGestureThresholdsMessage,
  parseThresholds,
  thresholdFor,
  uniformThresholds,
} from '../src/gestureThreshold.js';

const values = { rock: 0.6, paper: 0.7, scissors: 0.9 };

test('gültige Schwellenwerte: Zahlen von 0 bis 1', () => {
  for (const value of [0, 0.5, DEFAULT_GESTURE_THRESHOLD, 1]) assert.ok(isGestureThreshold(value), String(value));
  for (const value of [-0.01, 1.01, NaN, Infinity, '0.8', null, undefined, true]) {
    assert.ok(!isGestureThreshold(value), String(value));
  }
});

test('Werte für alle Gesten nötig, weitere Felder entfallen', () => {
  assert.deepEqual(parseThresholds({ ...values, fist: 0.5 }), values);
  for (const bad of [null, undefined, 0.8, 'x', {}, { rock: 0.5 }, { ...values, paper: 2 }]) {
    assert.equal(parseThresholds(bad), null, JSON.stringify(bad));
  }
});

test('Schwellenwert je Geste: „Keine Geste“ hat keinen, unbekannte Gesten haben den Standardwert', () => {
  assert.equal(thresholdFor(values, 'rock'), 0.6);
  assert.equal(thresholdFor(values, 'scissors'), 0.9);
  assert.equal(thresholdFor(values, 'nothing'), 0);
  assert.equal(thresholdFor(values, 'toString'), DEFAULT_GESTURE_THRESHOLD);
});

test('Nachricht an den Pi', () => {
  const text = '"values":{"rock":0.6,"paper":0.7,"scissors":0.9}';
  assert.equal(gestureThresholdsMessage(values), `{"type":"gestureThresholds",${text},"save":false}`);
  assert.equal(gestureThresholdsMessage(values, true), `{"type":"gestureThresholds",${text},"save":true}`);
  assert.throws(() => gestureThresholdsMessage(uniformThresholds(1.5)), RangeError);
});

test('Relay: nur gültige Schwellenwerte, neu verpackt ohne weitere Felder', () => {
  const relay = (msg) => parseGestureThresholdsMessage(JSON.stringify(msg));
  const type = 'gestureThresholds';
  assert.equal(relay({ type, values: { ...values, a: 1 }, save: true, b: 2 }), gestureThresholdsMessage(values, true));
  assert.equal(relay({ type, values, save: 'ja' }), gestureThresholdsMessage(values, false));
  for (const msg of [null, 0.7, { type: 'hand', hand: null }, { type }, { type, values: { rock: 0.5 } }, { type, values: uniformThresholds('0.5') }]) {
    assert.equal(relay(msg), null, JSON.stringify(msg));
  }
  assert.equal(parseGestureThresholdsMessage('kein json'), null);
});
