"""Rolling admission, STOP and checkpoint-before-commit ordering for 3 concurrent refit workers."""

import concurrent.futures
import io
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.dict(os.environ, START=str(int(time.time())), LIMIT="36000"):
    import main


class Slots(unittest.TestCase):
    def simulate(self, code, elapsed, pause_all=True):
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

                def poll(self):
                    if len(starts) < 3:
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
        self.assertTrue(main.admit(2, 40960))
        self.assertFalse(main.admit(3, 130000))
        self.assertFalse(main.admit(0, 40959))

    def test_three_simultaneous_complete(self):
        starts, exits, receipts, final = self.simulate(0, 100, pause_all=False)
        self.assertEqual(starts, [0, 1, 2])
        self.assertEqual(len(receipts), 6)
        self.assertEqual(final["phase"], "complete")
        self.assertEqual(sorted(final["done"]), [0, 1, 2])
        self.assertEqual(final["paused"], [])

    def test_stop_before_start_defers_all_three(self):
        starts, exits, receipts, final = self.simulate(75, 34201, pause_all=True)
        self.assertEqual(starts, [])
        self.assertEqual(receipts, [])
        self.assertEqual(final["phase"], "stopped")
        self.assertEqual(sorted(final["pending"]), [0, 1, 2])
        self.assertEqual(final["done"], [])

    def test_late_pause_defers(self):
        starts, exits, receipts, final = self.simulate(75, 29000, pause_all=True)
        self.assertEqual(starts, [0, 1, 2])
        self.assertEqual(receipts, [])
        self.assertEqual(final["phase"], "stopped")
        self.assertEqual(sorted(final["paused"]), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
