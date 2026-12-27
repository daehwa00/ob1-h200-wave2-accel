"""Rolling admission, STOP and checkpoint-before-commit ordering for 1 immediate worker."""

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
    def simulate(self, code, elapsed):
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
                    exits.append(self.i)
                    return code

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
                self.assertEqual(starts, [(0, ())])
            self.assertEqual(
                receipts,
                [
                    main.output_key(i) + s
                    for i in exits
                    if code == 0
                    for s in (".pt", ".json")
                ],
            )
            return starts, events[-1]

    def test_complete(self):
        starts, summary = self.simulate(0, 1200)
        self.assertEqual(len(starts), 1)
        self.assertEqual(summary["phase"], "complete")
        self.assertEqual(summary["done"], [0])
        self.assertEqual(summary["returned"], 2)

    def test_paused(self):
        starts, summary = self.simulate(75, 22210)
        self.assertEqual(len(starts), 1)
        self.assertEqual(summary["paused"], [0])
        self.assertEqual(summary["pending"], [0])
        self.assertEqual(summary["returned"], 0)

    def test_graceful_stop(self):
        starts, summary = self.simulate(75, 34200)
        self.assertEqual(len(starts), 0)
        self.assertEqual(summary["phase"], "stopped")
        self.assertEqual(summary["pending"], [0])
