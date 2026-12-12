// Prüft das Relay (piRelay.js) mit echten WebSocket-Verbindungen: Pi → Simulation, Status, Fremd-Pfade. Ausführen: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { WebSocket } from 'ws';
import { attachPiRelay, PI_PATH, SIM_PATH } from '../piRelay.js';

async function setup() {
  const http = createServer();
  http.listen(0, '127.0.0.1');
  await once(http, 'listening');
  const relay = attachPiRelay(http);
  // Wie in Vite würde sonst ein anderer Handler fremde Pfade beantworten; hier gibt es keinen, also Verbindung kappen.
  http.on('upgrade', (request, socket) => {
    if (![PI_PATH, SIM_PATH].includes(request.url)) socket.destroy();
  });
  const base = `ws://127.0.0.1:${http.address().port}`;
  const sockets = [];
  /** Öffnet eine Verbindung und sammelt alle Nachrichten (Text) in `messages`. */
  const connect = async (path) => {
    const ws = new WebSocket(base + path);
    ws.messages = [];
    ws.on('message', (data) => ws.messages.push(data.toString()));
    await once(ws, 'open');
    sockets.push(ws);
    return ws;
  };
  const close = async () => {
    sockets.forEach((ws) => ws.terminate());
    relay.close();
    http.close();
  };
  return { relay, base, connect, close };
}

const until = async (condition) => {
  for (let i = 0; i < 200 && !condition(); i++) await new Promise((r) => setTimeout(r, 10));
  assert.ok(condition(), 'Bedingung nicht rechtzeitig erfüllt');
};
const statuses = (ws) => ws.messages.filter((m) => m.includes('"status"')).map((m) => JSON.parse(m));

test('Nachrichten vom Pi kommen unverändert bei allen Simulationen an, nicht beim Pi selbst', async () => {
  const { connect, close } = await setup();
  try {
    const sim1 = await connect(SIM_PATH);
    const sim2 = await connect(SIM_PATH);
    const pi = await connect(PI_PATH);
    const frame = JSON.stringify({ type: 'hand', hand: null, gesture: { label: 'paper', score: 1 } });
    pi.send(frame);
    await until(() => sim1.messages.includes(frame) && sim2.messages.includes(frame));
    assert.ok(!pi.messages.includes(frame));
  } finally {
    await close();
  }
});

test('Nachrichten von der Simulation erreichen den Pi nicht', async () => {
  const { connect, close } = await setup();
  try {
    const sim = await connect(SIM_PATH);
    const pi = await connect(PI_PATH);
    sim.send('{"type":"hand"}');
    await new Promise((r) => setTimeout(r, 100));
    assert.ok(!pi.messages.includes('{"type":"hand"}'));
  } finally {
    await close();
  }
});

test('Schwellenwerte von der Simulation erreichen den Pi, geprüft und neu verpackt; nicht die anderen Simulationen', async () => {
  const { connect, close } = await setup();
  try {
    const sim = await connect(SIM_PATH);
    const otherSim = await connect(SIM_PATH);
    const pi = await connect(PI_PATH);
    const thresholds = (ws) => ws.messages.filter((m) => m.includes('gestureThreshold'));
    const message = (rock, more) => JSON.stringify({ type: 'gestureThresholds', values: { rock, paper: 0.8, scissors: 0.8 }, ...more });
    sim.send(message(2)); // ungültig: verworfen
    sim.send(message('0.5')); // ungültig: verworfen
    sim.send(Buffer.from(message(0.5))); // binär: verworfen
    sim.send(message(0.65, { save: true, extra: true }));
    await until(() => thresholds(pi).length >= 1);
    await new Promise((r) => setTimeout(r, 50));
    assert.deepEqual(thresholds(pi), [message(0.65, { save: true })]);
    assert.deepEqual(thresholds(otherSim), []);
    assert.deepEqual(thresholds(sim), []);
  } finally {
    await close();
  }
});

test('Status: beide Seiten erfahren, wer verbunden ist', async () => {
  const { connect, close } = await setup();
  try {
    const sim = await connect(SIM_PATH);
    await until(() => statuses(sim).length >= 1);
    assert.deepEqual(statuses(sim).at(-1), { type: 'status', pi: 0, sim: 1 });
    const pi = await connect(PI_PATH);
    await until(() => statuses(sim).at(-1)?.pi === 1 && statuses(pi).at(-1)?.sim === 1);
    pi.close();
    await until(() => statuses(sim).at(-1)?.pi === 0);
  } finally {
    await close();
  }
});

test('unbekannte Pfade werden nicht angenommen', async () => {
  const { base, close } = await setup();
  try {
    const ws = new WebSocket(`${base}/anderer-pfad`);
    ws.on('error', () => {});
    await once(ws, 'close').catch(() => {});
    assert.notEqual(ws.readyState, WebSocket.OPEN);
  } finally {
    await close();
  }
});
