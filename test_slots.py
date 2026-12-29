"""Rolling admission, STOP, nonfinite error isolation, and checkpoint-before-commit ordering for 4 concurrent Path-X/GRU workers."""

import concurrent.futures
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.dict(os.environ, START=str(int(time.time())), LIMIT="36000"):
    import main


class Slots(unittest.TestCase):
    def simulate(self, code, elapsed, pause_all=True, error_idx=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            starts, exits, receipts, events = [], [], [], []

            class Link:
                token = "offline"

                def put(self, path, key):
                    receipts.append(key)
                    return "ok"

                def event(self, **event):
                    events.append(event)
                    return False

            class Child:
                def __init__(self, args, **kw):
                    self.i = int(args[-2])
                    starts.append(self.i)
                    self.stdin = io.BytesIO()
                    key = main.output_key(self.i)
                    f = root / (key + ".json")
                    f.parent.mkdir(parents=True, exist_ok=True)
                    if error_idx is not None and self.i == error_idx:
                        f.write_text(json.dumps({"error": "nonfinite gradient/loss"}))
                    else:
                        f.with_suffix(".pt").write_bytes(b"state")
                        f.write_text(json.dumps({"record": {"epoch": 25}}))

                def poll(self):
                    if len(starts) < 4:
                        return None
                    exits.append(self.i)
                    return code if pause_all or self.i == 0 else 0

            with (
                patch.object(main, "OUT", root),
                patch.object(main, "START", time.time() - elapsed),
                patch.object(main, "STOP", root / "STOP"),
                patch.object(main, "stats", return_value={"free_mib": 130000}),
                patch.object(main, "stage", return_value=1),
                patch.object(
                    main.shutil,
                    "disk_usage",
                    return_value=type("Disk", (), {"free": 2**36}),
                ),
                patch.object(main.subprocess, "Popen", Child),
                patch.object(time, "sleep"),
                concurrent.futures.ThreadPoolExecutor(4) as pool,
            ):
                self.assertEqual(main.supervise(root, Link(), pool), 0)
            return starts, exits, receipts, events[-1]

    def test_admission_bounds(self):
        self.assertTrue(main.admit(0, 40960))
        self.assertTrue(main.admit(3, 40960))
        self.assertFalse(main.admit(4, 130000))
        self.assertFalse(main.admit(0, 40959))

    def test_four_simultaneous_complete(self):
        starts, exits, receipts, final = self.simulate(0, 100, pause_all=False)
        self.assertEqual(starts, [0, 1, 2, 3])
        self.assertEqual(len(receipts), 8)
        self.assertEqual(final["phase"], "complete")
        self.assertEqual(sorted(final["done"]), [0, 1, 2, 3])
        self.assertEqual(final["errored"], [])
        self.assertEqual(final["paused"], [])

    def test_nonfinite_error_json_does_not_crash_siblings(self):
        starts, exits, receipts, final = self.simulate(
            0, 100, pause_all=False, error_idx=1
        )
        self.assertEqual(starts, [0, 1, 2, 3])
        self.assertEqual(len(receipts), 7)  # 3*(.pt+.json) + 1*(error .json only)
        self.assertNotIn(main.output_key(1) + ".pt", receipts)
        self.assertIn(main.output_key(1) + ".json", receipts)
        self.assertEqual(final["phase"], "complete")
        self.assertEqual(sorted(final["done"]), [0, 2, 3])
        self.assertEqual(final["errored"], [1])
        self.assertEqual(final["failed"], [])

    def test_stop_before_start_defers_all_four(self):
        starts, exits, receipts, final = self.simulate(75, 34201, pause_all=True)
        self.assertEqual(starts, [])
        self.assertEqual(receipts, [])
        self.assertEqual(final["phase"], "stopped")
        self.assertEqual(sorted(final["pending"]), [0, 1, 2, 3])
        self.assertEqual(final["done"], [])

    def test_late_pause_defers(self):
        starts, exits, receipts, final = self.simulate(75, 29000, pause_all=True)
        self.assertEqual(starts, [0, 1, 2, 3])
        self.assertEqual(receipts, [])
        self.assertEqual(final["phase"], "stopped")
        self.assertEqual(sorted(final["paused"]), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
