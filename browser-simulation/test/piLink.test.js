// Prüft das Nachrichtenformat vom Raspberry Pi (src/piLink.js). Ausführen: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parsePiMessage } from '../src/piLink.js';

const points = Array.from({ length: 21 }, (_, i) => [(i + 1) / 100, -(i + 1) / 200, 0.001 * (i + 1)]);
const hand = (overrides = {}) =>
  JSON.stringify({ type: 'hand', hand: { relativeLandmarks: points, handedness: 'Right', score: 0.98 }, gesture: { label: 'rock', score: 0.9 }, ...overrides });

test('gültige Handnachricht wird übernommen', () => {
  assert.deepEqual(parsePiMessage(hand()), {
    type: 'hand',
    hand: { landmarks: points, handedness: 'Right', score: 0.98 },
    gesture: { label: 'rock', score: 0.9 },
  });
});

test('keine Hand im Bild: hand = null, Geste optional', () => {
  assert.deepEqual(parsePiMessage(JSON.stringify({ type: 'hand', hand: null })), { type: 'hand', hand: null, gesture: null });
});

test('Statusnachricht des Relays', () => {
  assert.deepEqual(parsePiMessage('{"type":"status","pi":1,"sim":2}'), { type: 'status', pi: 1, sim: 2 });
});

test('ungültige Nachrichten werden verworfen', () => {
  assert.equal(parsePiMessage('kein json'), null);
  assert.equal(parsePiMessage('{"type":"unbekannt"}'), null);
  assert.equal(parsePiMessage('{"type":"status","pi":"x","sim":0}'), null);
  const bad = (relativeLandmarks) => JSON.stringify({ type: 'hand', hand: { relativeLandmarks } });
  assert.equal(parsePiMessage(bad(points.slice(0, 20))), null, 'zu wenige Punkte');
  assert.equal(parsePiMessage(bad([...points.slice(0, 20), [0, 0]])), null, 'Punkt ohne z');
  assert.equal(parsePiMessage(bad([...points.slice(0, 20), [0, 0, null]])), null, 'Punkt mit null (NaN auf dem Pi)');
});

test('ungültige Geste wird ignoriert, die Hand bleibt gültig', () => {
  const msg = parsePiMessage(hand({ gesture: { label: 5 } }));
  assert.equal(msg.gesture, null);
  assert.equal(msg.hand.landmarks.length, 21);
});
