"""Write completed hand-tracking latency samples to CSV without blocking websocket sends."""

import csv
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from threading import Thread


CSV_FIELDS = (
    "sent_at_utc",
    "session_label",
    "display_enabled",
    "camera_width",
    "camera_height",
    "camera_fps",
    "camera_ev",
    "frame_id",
    "hand_detected",
    "gesture",
    "gesture_confidence",
    "camera_read_ms",
    "hand_detection_ms",
    "gesture_classification_ms",
    "display_ms",
    "queue_ms",
    "queue_to_send_ms",
    "total_capture_to_send_ms",
)


class LatencyCsvRecorder:
    """Append one CSV row for each frame whose websocket send completes."""

    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_FIELDS)
        if self._file.tell() == 0:
            self._writer.writeheader()
            self._file.flush()
        self._queue = Queue()
        self._thread = Thread(target=self._write_rows, name="latency-csv-writer")
        self._thread.start()

    def record(self, timing):
        self._queue.put(
            {
                **timing,
                "sent_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )

    def close(self):
        self._queue.put(None)
        self._thread.join()
        self._file.close()

    def _write_rows(self):
        rows_since_flush = 0
        while True:
            timing = self._queue.get()
            if timing is None:
                self._file.flush()
                return

            row = {
                field: timing.get(field, "")
                for field in CSV_FIELDS
            }
            self._writer.writerow(row)
            rows_since_flush += 1
            if rows_since_flush >= 30:
                self._file.flush()
                rows_since_flush = 0
