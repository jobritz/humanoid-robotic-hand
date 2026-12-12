"""Send hand data and the recognised gesture from the Raspberry Pi to the browser simulation.

The simulation runs in a browser and cannot accept connections, so the Vite server of the simulation
(browser-simulation/piRelay.js) offers a WebSocket endpoint ``/pi`` and forwards every message to the open simulation.
Message format and details: browser-simulation/README.md, section "Raspberry Pi".

Design for a fluent motion:
* ``SimulationLink.send()`` never blocks. A background thread owns the connection and always sends only the newest
  frame; frames that are overtaken (slow network, reconnecting) are dropped instead of queued, so the simulated hand
  never lags behind.
* TCP_NODELAY and no compression: every message leaves immediately.
* The connection is re-established automatically.

Gesture threshold (gesture_threshold.py): when ``gesture_threshold`` is set, every message reports its value, and the
simulation can change it with ``{"type": "gestureThreshold", "value": 0.7}``, which the relay forwards to the Pi.
"""

import json
import socket
import threading
from urllib.parse import urlsplit

from gesture_threshold import parse_threshold

DEFAULT_PORT = 5173  # Vite dev server of the simulation
PI_PATH = "/pi"
RETRY_SECONDS = (0.25, 0.5, 1.0, 2.0, 5.0)


def simulation_url(value):
    """Complete ``host``, ``host:port`` or a full ``ws://host:port/pi`` URL to the WebSocket URL of the simulation."""
    value = value.strip()
    if "://" not in value:
        value = f"ws://{value}"
    parts = urlsplit(value)
    if parts.scheme != "ws":
        raise ValueError(f"Only ws:// is supported (the simulation runs in the local network), got: {value}")
    if not parts.hostname:
        raise ValueError(f"No host in simulation address: {value}")
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname  # IPv6
    return f"ws://{host}:{parts.port or DEFAULT_PORT}{parts.path if parts.path not in ('', '/') else PI_PATH}"


def build_message(hand_data, gesture=None, gesture_threshold=None):
    """JSON text for one camera frame.

    ``hand_data`` is the result of ``HandTracker.detect()`` (or None without a hand), ``gesture`` a tuple
    ``(label, score)`` or None. The hand is sent as 21 points relative to the wrist (``relativeLandmarks``), rounded to
    0.01 mm, which keeps a message below 1 kB. ``gesture_threshold`` (0 to 1) is only included if it is given, i.e.
    when a gesture model runs.
    """
    hand = None
    if hand_data is not None:
        hand = {
            "relativeLandmarks": [
                [round(p["x"], 5), round(p["y"], 5), round(p["z"], 5)] for p in hand_data["relativeLandmarks"]
            ],
            "handedness": hand_data["handedness"],
            "score": round(float(hand_data["score"]), 3),
        }
    message = {
        "type": "hand",
        "hand": hand,
        "gesture": None if gesture is None else {"label": gesture[0], "score": round(float(gesture[1]), 3)},
    }
    if gesture_threshold is not None:
        message["gestureThreshold"] = float(gesture_threshold)
    return json.dumps(message, separators=(",", ":"))


class SimulationLink:
    """Non-blocking sender with automatic reconnect. Use ``close()`` (or ``with``) to stop it."""

    def __init__(self, url, on_event=None):
        self.url = simulation_url(url)
        self._on_event = on_event or (lambda text: None)
        self._pending = None
        self._condition = threading.Condition()
        self._stopped = False
        self.connected = False
        # gesture_threshold.GestureThreshold while a gesture model runs, otherwise None: its value is sent with every
        # frame, and the simulation may change it.
        self.gesture_threshold = None
        self._thread = threading.Thread(target=self._run, name="simulation-link", daemon=True)
        self._thread.start()

    def send(self, hand_data, gesture=None):
        """Queue the newest frame (replaces a frame that has not been sent yet). Returns immediately."""
        threshold = self.gesture_threshold
        message = build_message(hand_data, gesture, None if threshold is None else threshold.value)
        with self._condition:
            self._pending = message
            self._condition.notify()

    def close(self):
        with self._condition:
            self._stopped = True
            self._condition.notify()
        self._thread.join(timeout=2)

    def __enter__(self):
        return self

    def __exit__(self, _exception_type, _exception, _traceback):
        self.close()

    # -- background thread ---------------------------------------------------------------------------------------

    def _open(self):
        from websockets.sync.client import connect

        parts = urlsplit(self.url)
        sock = socket.create_connection((parts.hostname, parts.port), timeout=2)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(None)
        return connect(self.url, sock=sock, compression=None, open_timeout=2, close_timeout=1)

    def _next_message(self):
        with self._condition:
            if self._pending is None and not self._stopped:
                self._condition.wait(timeout=1.0)
            message, self._pending = self._pending, None
            return message

    def _drain(self, ws):
        """Read the messages of the relay: its status and gesture thresholds set in the simulation. This also notices a
        connection that was closed from the other side."""
        while True:
            try:
                text = ws.recv(timeout=0)
            except TimeoutError:
                return
            try:
                message = json.loads(text)
            except (TypeError, ValueError):
                continue
            if not isinstance(message, dict):
                continue
            if message.get("type") == "status":
                self._on_event(f"{message.get('sim', '?')} simulation(s) connected to the relay")
            elif message.get("type") == "gestureThreshold":
                self._set_gesture_threshold(message.get("value"))

    def _set_gesture_threshold(self, value):
        threshold = self.gesture_threshold
        if threshold is None:
            return  # no gesture model: there is nothing to filter
        try:
            threshold.value = parse_threshold(value)
        except ValueError as error:
            self._on_event(f"Ignored gesture threshold from the simulation: {error}")
            return
        self._on_event(f"Gesture threshold set to {threshold.value:.0%} by the simulation")

    def _run(self):
        attempt = 0
        while not self._stopped:
            try:
                ws = self._open()
            except Exception as error:  # noqa: BLE001 - any network error means: try again later
                if attempt == 0:
                    self._on_event(f"Simulation not reachable ({self.url}): {error}. Retrying...")
                with self._condition:
                    self._condition.wait(timeout=RETRY_SECONDS[min(attempt, len(RETRY_SECONDS) - 1)])
                attempt += 1
                continue

            attempt = 0
            self.connected = True
            self._on_event(f"Connected to {self.url}")
            try:
                while not self._stopped:
                    message = self._next_message()
                    if message is not None:
                        ws.send(message)
                    self._drain(ws)
            except Exception as error:  # noqa: BLE001 - connection lost: reconnect
                if not self._stopped:
                    self._on_event(f"Connection lost: {error}. Reconnecting...")
            finally:
                self.connected = False
                try:
                    ws.close()
                except Exception:  # noqa: BLE001
                    pass
