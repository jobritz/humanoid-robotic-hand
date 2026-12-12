// Prüft Ändern, Speichern und Abgleich der Schwellenwerte mit dem Pi (src/gestureThresholdSettings.js). Ausführen: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { uniformThresholds } from '../src/gestureThreshold.js';
import { GestureThresholdSettings } from '../src/gestureThresholdSettings.js';

const DEFAULTS = uniformThresholds(0.8);

/** Browser mit eigenem Speicher und stellbarer Uhr; open() entspricht dem (Neu-)Laden der Seite. */
function browser() {
  const items = new Map();
  const env = {
    time: 0,
    sent: [],
    storage: { getItem: (key) => items.get(key) ?? null, setItem: (key, text) => items.set(key, text) },
    items,
    open: () => new GestureThresholdSettings({
      storage: () => env.storage,
      send: (message) => env.sent.push(JSON.parse(message)),
      onChange: () => {},
      now: () => env.time,
    }),
  };
  return env;
}

test('ohne Speichern gelten nach dem Neuladen wieder die Standardwerte, mit Speichern die eigenen', () => {
  const env = browser();
  const first = env.open();
  assert.deepEqual(first.values, DEFAULTS);
  first.change({ rock: 0.6 });
  assert.deepEqual(first.values, { ...DEFAULTS, rock: 0.6 });
  assert.equal(first.isSaved, false);
  assert.deepEqual(env.open().values, DEFAULTS);
  first.save();
  assert.equal(first.isSaved, true);
  assert.deepEqual(env.open().values, { ...DEFAULTS, rock: 0.6 });
});

test('jede Geste hat ihren eigenen Schwellenwert', () => {
  const settings = browser().open();
  settings.change({ rock: 0.6, scissors: 0.9 });
  assert.ok(settings.accepts({ label: 'rock', score: 0.6 }));
  assert.ok(!settings.accepts({ label: 'rock', score: 0.59 }));
  assert.ok(!settings.accepts({ label: 'paper', score: 0.7 }));
  assert.ok(!settings.accepts({ label: 'scissors', score: 0.89 }));
  assert.ok(settings.accepts({ label: 'nothing', score: 0.3 }));
  assert.ok(!settings.accepts(null));
  assert.throws(() => settings.change({ rock: 2 }), RangeError);
});

test('Änderungen gehen sofort an den Pi, sein alter Wert überschreibt sie nicht', () => {
  const env = browser();
  const settings = env.open();
  settings.change({ paper: 0.5 });
  assert.deepEqual(env.sent, [{ type: 'gestureThresholds', values: { ...DEFAULTS, paper: 0.5 }, save: false }]);
  settings.onPiReport({ values: DEFAULTS, saved: DEFAULTS });
  assert.equal(settings.values.paper, 0.5);
  env.time = 1000; // der Pi hat die Änderung nicht übernommen: wieder sein Wert
  settings.onPiReport({ values: DEFAULTS, saved: DEFAULTS });
  assert.equal(settings.values.paper, 0.8);
});

test('Werte des Pi gelten in der Simulation; was er gespeichert hat, behält auch der Browser', () => {
  const env = browser();
  const settings = env.open();
  const saved = { ...DEFAULTS, rock: 0.5 };
  settings.onPiReport({ values: uniformThresholds(0.9), saved });
  assert.deepEqual(settings.values, uniformThresholds(0.9));
  assert.equal(settings.isSaved, false); // auf dem Pi per --gesture-threshold gestartet
  assert.deepEqual(env.open().values, saved);
  assert.deepEqual(env.sent, []);
});

test('ohne Pi gespeichert: Der Pi bekommt die Werte, sobald er sich meldet, auch nach dem Neuladen', () => {
  const env = browser();
  const before = env.open();
  const own = { ...DEFAULTS, scissors: 0.65 };
  before.change({ scissors: 0.65 });
  before.save();
  env.sent.length = 0;
  env.time = 5000;

  const settings = env.open();
  assert.equal(settings.pending, true);
  settings.onPiConnected();
  settings.onPiReport(null); // Pi ohne Gesten-Modell: nichts zu tun
  assert.deepEqual(env.sent, []);
  settings.onPiReport({ values: DEFAULTS, saved: DEFAULTS });
  settings.onPiReport({ values: DEFAULTS, saved: DEFAULTS }); // nächstes Bild: nicht noch einmal schicken
  assert.deepEqual(env.sent, [{ type: 'gestureThresholds', values: own, save: true }]);
  assert.deepEqual(settings.values, own); // springt nicht auf 80 % zurück
  settings.onPiReport({ values: own, saved: own });
  assert.equal(settings.pending, false);
  assert.equal(env.open().pending, false);
});

test('eine Änderung direkt nach dem Speichern geht nicht verloren', () => {
  const env = browser();
  const settings = env.open();
  settings.change({ rock: 0.6 });
  settings.save();
  settings.change({ rock: 0.4 });
  env.time = 2000; // der Pi hat beides verarbeitet, bevor er sich wieder meldet
  settings.onPiReport({ values: { ...DEFAULTS, rock: 0.4 }, saved: { ...DEFAULTS, rock: 0.6 } });
  assert.equal(settings.values.rock, 0.4);
  assert.equal(settings.isSaved, false);
  assert.equal(env.sent.length, 3);
});

test('speichert der Pi nicht, wird es begrenzt oft versucht und dann gemeldet', () => {
  const env = browser();
  const settings = env.open();
  settings.change({ rock: 0.6 });
  settings.save();
  env.sent.length = 0;
  const report = { values: { ...DEFAULTS, rock: 0.6 }, saved: DEFAULTS };
  for (env.time = 0; env.time < 10_000; env.time += 100) settings.onPiReport(report);
  assert.equal(env.sent.length, 2); // nach dem ersten Versuch durch save()
  assert.equal(settings.piFailed, true);
  settings.onPiConnected(); // Pi neu gestartet: von vorn
  settings.onPiReport(report);
  assert.equal(env.sent.length, 3);
});

test('Speicher des Browsers gesperrt oder unlesbar', (t) => {
  t.mock.method(console, 'warn', () => {});
  const env = browser();
  for (const text of ['kein json', 'null', '{"values":{"rock":5}}']) {
    env.items.set('gestureThresholds', text);
    assert.deepEqual(env.open().values, DEFAULTS, text);
  }
  env.storage = { getItem() { throw new Error('gesperrt'); }, setItem() { throw new Error('gesperrt'); } };
  const settings = env.open();
  settings.change({ rock: 0.6 });
  settings.save();
  assert.equal(settings.values.rock, 0.6);
  assert.equal(settings.storageFailed, true);
});
