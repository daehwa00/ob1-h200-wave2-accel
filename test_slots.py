"""Rolling admission, STOP and checkpoint-before-commit ordering."""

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
    def simulate(self, first, code, elapsed, pause_all=False):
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
                    starts.append((self.i, tuple(exits)))
                    self.stdin = io.BytesIO()

                def poll(self):
                    if not exits and self.i != first:
                        return None
                    if self.i != first and len(starts) == 4 and elapsed < 22200:
                        return None
                    exits.append(self.i)
                    return code if self.i == first or pause_all else 0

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
            if elapsed < 34200:
                self.assertEqual(starts[:4], [(i, ()) for i in range(4)])
            self.assertEqual(
                receipts,
                [
                    main.output_key(i) + s
                    for i in exits
                    if (i != first and not pause_all) or code == 0
                    for s in (".pt", ".json")
                ],
            )
            return starts, events[-1]

    def test_any_completed_trial_frees_slot(self):
        for first in range(4):
            starts, summary = self.simulate(first, 0, 1200)
            self.assertEqual(starts[4], (4, (first,)))
            self.assertEqual(summary["phase"], "complete")
            self.assertEqual(summary["returned"], 10)

    def test_pause_with_time_left(self):
        starts, summary = self.simulate(0, 75, 21000)
        self.assertEqual(starts[4], (4, (0,)))
        self.assertEqual(summary["paused"], [0])
        self.assertEqual(summary["returned"], 8)

    def test_c04_margin_after_pause(self):
        starts, summary = self.simulate(0, 75, 22190)
        self.assertEqual(starts[4], (4, (0,)))
        self.assertEqual(summary["paused"], [0])

    def test_c04_waits_when_only_late_pauses(self):
        starts, summary = self.simulate(0, 75, 22210, pause_all=True)
        self.assertEqual(len(starts), 4)
        self.assertEqual(summary["paused"], [0, 1, 2, 3])
        self.assertEqual(summary["pending"], [4, 0, 1, 2, 3])
        self.assertEqual(summary["returned"], 0)

    def test_graceful_stop(self):
        starts, summary = self.simulate(0, 75, 34200)
        self.assertEqual(len(starts), 0)
        self.assertEqual(summary["phase"], "stopped")
