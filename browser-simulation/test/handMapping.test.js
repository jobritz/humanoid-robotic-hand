// Prüft, dass handMapping.js genauso rechnet wie model/gesture/hand_mapping.py (Raspberry Pi):
// beide werden gegen dieselben Testdaten geprüft – Aktuator-Stellungen und normierte Landmarken. Ausführen: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  landmarksToActuators,
  landmarksToFeatures,
  LANDMARK_FEATURE_COUNT,
  MIRRORED_HANDEDNESS,
} from '../src/handMapping.js';

const data = JSON.parse(readFileSync(new URL('../../model/gesture/hand_mapping_testdata.json', import.meta.url), 'utf8'));

test('handMapping.js liefert dieselben Werte wie hand_mapping.py', () => {
  assert.ok(data.cases.length > 0);
  for (const [i, { landmarks, actuators }] of data.cases.entries()) {
    const got = landmarksToActuators(landmarks);
    got.forEach((v, k) => {
      assert.ok(Math.abs(v - actuators[k]) <= data.tolerance, `Fall ${i}, Wert ${k}: ${v} statt ${actuators[k]}`);
    });
  }
});

test('Landmarken als {x, y, z}-Objekte (wie von MediaPipe) ergeben dasselbe wie Arrays', () => {
  const { landmarks } = data.cases[0];
  const objects = landmarks.map(([x, y, z]) => ({ x, y, z }));
  assert.deepEqual(landmarksToActuators(objects), landmarksToActuators(landmarks));
});

test('falsche Anzahl Landmarken wird abgelehnt', () => {
  assert.throws(() => landmarksToActuators(data.cases[0].landmarks.slice(0, 20)), /21 Landmarken/);
});

test('Verschieben aller Punkte ändert nichts (relativ zum Handgelenk wie auf dem Raspberry Pi)', () => {
  for (const { landmarks, actuators } of data.cases) {
    const wrist = landmarks[0];
    const relative = landmarks.map((p) => [p[0] - wrist[0], p[1] - wrist[1], p[2] - wrist[2]]);
    landmarksToActuators(relative).forEach((v, k) => {
      assert.ok(Math.abs(v - actuators[k]) <= data.tolerance, `Wert ${k}: ${v} statt ${actuators[k]}`);
    });
  }
});

const near = (got, expected, tolerance, what) =>
  got.forEach((v, k) => assert.ok(Math.abs(v - expected[k]) <= tolerance, `${what}, Wert ${k}: ${v} statt ${expected[k]}`));

test('landmarksToFeatures liefert dieselben normierten Landmarken wie hand_mapping.py', () => {
  assert.ok(new Set(data.cases.map((c) => c.handedness)).size === 2, 'Testdaten mit linker und rechter Hand');
  for (const [i, { landmarks, handedness, features }] of data.cases.entries()) {
    const got = landmarksToFeatures(landmarks, handedness);
    assert.equal(got.length, LANDMARK_FEATURE_COUNT);
    near(got, features, data.tolerance, `Fall ${i}`);
  }
});

test('gespiegelte Hand mit umgekehrter Händigkeit ergibt dieselben normierten Landmarken', () => {
  for (const { landmarks, handedness, features } of data.cases) {
    const other = handedness === MIRRORED_HANDEDNESS ? 'Right' : MIRRORED_HANDEDNESS;
    near(landmarksToFeatures(landmarks.map(([x, y, z]) => [-x, y, z]), other), features, 1e-9, 'gespiegelt');
  }
});

test('normierte Landmarken hängen nicht von Lage und Größe der Hand ab', () => {
  for (const { landmarks, handedness, features } of data.cases) {
    const moved = landmarks.map(([x, y, z]) => [-2 * y + 0.3, 2 * x - 0.1, 2 * z + 0.5]); // gedreht, doppelt, verschoben
    near(landmarksToFeatures(moved, handedness), features, 1e-9, 'verschoben/gedreht/skaliert');
  }
});
