"""Tests for latency CSV output. Run: python -m unittest test_latency_metrics"""

import csv
import tempfile
import unittest
from pathlib import Path

from latency_metrics import LatencyCsvRecorder


class LatencyCsvRecorderTest(unittest.TestCase):
    def test_records_completed_send_measurements(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "measurements.csv"
            recorder = LatencyCsvRecorder(path)
            recorder.record(
                {
                    "session_label": "headless",
                    "display_enabled": False,
                    "frame_id": 7,
                    "hand_detected": True,
                    "gesture": "fist",
                    "total_capture_to_send_ms": 42.5,
                }
            )
            recorder.close()

            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["session_label"], "headless")
            self.assertEqual(rows[0]["frame_id"], "7")
            self.assertEqual(rows[0]["gesture"], "fist")
            self.assertEqual(rows[0]["total_capture_to_send_ms"], "42.5")
            self.assertTrue(rows[0]["sent_at_utc"])


if __name__ == "__main__":
    unittest.main()
