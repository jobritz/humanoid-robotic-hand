// Relay zwischen Raspberry Pi und Simulation (läuft im Vite-Dev-/Preview-Server, Node.js).
//
// Ein Browser kann selbst keine Verbindungen annehmen. Deshalb nimmt der Server der Simulation zwei WebSocket-Endpunkte an:
//   /pi   Raspberry Pi (Sender): schickt je Kamerabild die Hand-Daten
//   /sim  Browser mit der Simulation (Empfänger)
// Nachrichten vom Pi werden unverändert an alle Simulationen weitergereicht (kein Parsen, kein Umkopieren: geringste
// Latenz). Ist eine Simulation zu langsam und staut sich der Sendepuffer, wird für sie ein veraltetes Bild ausgelassen
// statt eine Warteschlange aufzubauen; so zeigt die Hand immer den neuesten Stand.
// Von einer Simulation zum Pi gehen nur die Schwellenwerte der Gestenerkennung (src/gestureThreshold.js), geprüft und neu
// verpackt; alles andere wird verworfen.
// Protokoll: siehe README.md, Abschnitt „Raspberry Pi anbinden“.
import { WebSocketServer } from 'ws';
import { parseGestureThresholdsMessage } from './src/gestureThreshold.js';

export const PI_PATH = '/pi';
export const SIM_PATH = '/sim';

/** Steht mehr als so viele Byte im Sendepuffer einer Simulation, wird ein Bild für sie ausgelassen. */
const MAX_BUFFERED_BYTES = 64 * 1024;
/** Eine Handnachricht ist < 2 KB; größere Nachrichten sind ein Fehler. */
const MAX_PAYLOAD_BYTES = 64 * 1024;
/** Abstand der Ping-Nachrichten, mit denen abgebrochene Verbindungen (Stromausfall, WLAN weg) erkannt werden. */
const HEARTBEAT_MS = 10_000;

/**
 * Hängt die WebSocket-Endpunkte an einen laufenden HTTP-Server (Vite). Andere Upgrade-Anfragen (Vite-HMR) bleiben
 * unberührt.
 * @param {import('node:http').Server} httpServer
 * @returns {{ close(): void, counts(): { pi: number, sim: number } }}
 */
export function attachPiRelay(httpServer) {
  const options = { noServer: true, perMessageDeflate: false, maxPayload: MAX_PAYLOAD_BYTES };
  const piServer = new WebSocketServer(options);
  const simServer = new WebSocketServer(options);
  const counts = () => ({ pi: piServer.clients.size, sim: simServer.clients.size });

  /** Teilt allen Beteiligten mit, wer verbunden ist (der Pi sieht, ob eine Simulation zuhört, und umgekehrt). */
  const broadcastStatus = () => {
    const message = JSON.stringify({ type: 'status', ...counts() });
    for (const server of [piServer, simServer]) {
      for (const client of server.clients) if (client.readyState === client.OPEN) client.send(message);
    }
  };

  piServer.on('connection', (socket) => {
    socket.on('message', (data, isBinary) => {
      for (const client of simServer.clients) {
        if (client.readyState === client.OPEN && client.bufferedAmount <= MAX_BUFFERED_BYTES) {
          client.send(data, { binary: isBinary });
        }
      }
    });
  });

  simServer.on('connection', (socket) => {
    socket.on('message', (data, isBinary) => {
      const message = isBinary ? null : parseGestureThresholdsMessage(data.toString());
      if (!message) return;
      for (const client of piServer.clients) if (client.readyState === client.OPEN) client.send(message);
    });
  });

  for (const server of [piServer, simServer]) {
    server.on('connection', (socket) => {
      socket.isAlive = true;
      socket.on('pong', () => { socket.isAlive = true; });
      socket.on('error', () => socket.terminate());
      socket.on('close', broadcastStatus);
      broadcastStatus();
    });
  }

  const heartbeat = setInterval(() => {
    for (const server of [piServer, simServer]) {
      for (const socket of server.clients) {
        if (!socket.isAlive) {
          socket.terminate();
          continue;
        }
        socket.isAlive = false;
        socket.ping();
      }
    }
  }, HEARTBEAT_MS);
  heartbeat.unref();

  const onUpgrade = (request, socket, head) => {
    const { pathname } = new URL(request.url, 'http://localhost');
    const server = pathname === PI_PATH ? piServer : pathname === SIM_PATH ? simServer : null;
    if (!server) return;
    server.handleUpgrade(request, socket, head, (ws) => server.emit('connection', ws, request));
  };
  httpServer.on('upgrade', onUpgrade);

  return {
    counts,
    close() {
      clearInterval(heartbeat);
      httpServer.off('upgrade', onUpgrade);
      for (const server of [piServer, simServer]) {
        for (const client of server.clients) client.terminate();
        server.close();
      }
    },
  };
}

/** Vite-Plugin: aktiviert das Relay im Dev-Server (`npm run dev`) und im Preview-Server (`npm run preview`). */
export function piRelay() {
  let relay = null;
  const attach = (server) => {
    relay = attachPiRelay(server.httpServer);
    server.httpServer.once('close', () => relay?.close());
  };
  return {
    name: 'pi-relay',
    configureServer: attach,
    configurePreviewServer: attach,
  };
}
