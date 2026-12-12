// Prüft den Schwellenwert der Gestenerkennung (src/gestureThreshold.js): Nachricht Simulation → Pi. Ausführen: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_GESTURE_THRESHOLD,
  isGestureThreshold,
  gestureThresholdMessage,
  parseGestureThresholdMessage,
} from '../src/gestureThreshold.js';

test('gültige Schwellenwerte: Zahlen von 0 bis 1', () => {
  for (const value of [0, 0.5, DEFAULT_GESTURE_THRESHOLD, 1]) assert.ok(isGestureThreshold(value), String(value));
  for (const value of [-0.01, 1.01, NaN, Infinity, '0.8', null, undefined, true]) {
    assert.ok(!isGestureThreshold(value), String(value));
  }
});

test('Nachricht an den Pi', () => {
  assert.equal(gestureThresholdMessage(0.7), '{"type":"gestureThreshold","value":0.7}');
  assert.equal(gestureThresholdMessage(0), '{"type":"gestureThreshold","value":0}');
  assert.throws(() => gestureThresholdMessage(1.5), RangeError);
  assert.throws(() => gestureThresholdMessage(NaN), RangeError);
});

test('Relay: nur gültige Schwellenwerte, neu verpackt ohne weitere Felder', () => {
  assert.equal(parseGestureThresholdMessage('{"type":"gestureThreshold","value":0.65}'), '{"type":"gestureThreshold","value":0.65}');
  assert.equal(
    parseGestureThresholdMessage('{"type":"gestureThreshold","value":1,"extra":{"a":1}}'),
    '{"type":"gestureThreshold","value":1}',
  );
  for (const text of [
    'kein json',
    'null',
    '0.7',
    '{"type":"hand","hand":null}',
    '{"type":"gestureThreshold"}',
    '{"type":"gestureThreshold","value":"0.7"}',
    '{"type":"gestureThreshold","value":1.2}',
    '{"type":"gestureThreshold","value":-0.1}',
    '{"type":"gestureThreshold","value":null}',
  ]) {
    assert.equal(parseGestureThresholdMessage(text), null, text);
  }
});
