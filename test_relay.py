"""Offline regression tests for supervisor and journal relay outages."""

import concurrent.futures
import http.client
import io
import json
import os
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from link import Link, sha
from resume import Journal

with patch.dict(os.environ, START=str(int(time.time())), LIMIT="36000"):
    import main


class Response(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {"X-SHA256": sha(data)}


class TestRelay(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.failures = {}
        self.saved = {}
        self.events = []
        self.link = Link.__new__(Link)
        self.link.base = "https://offline.invalid/"
        self.link.token = "offline"
        self.link.opener = self
        sleeper = patch("time.sleep")
        self.sleep = sleeper.start()
        self.addCleanup(sleeper.stop)

    def open(self, req, timeout):
        route = req.selector[1:]
        self.assertTrue(0 < timeout <= (30 if route == "event" else 120))
        event = json.loads(req.data) if route == "event" else None
        name = event["phase"] if event else route
        if self.failures.get(name):
            raise self.failures[name].pop(0)
        if event:
            self.events.append(name)
            return Response(b"continue")
        if req.data is None:
            return Response(b"null")
        self.saved[route] = req.data
        return Response(sha(req.data).encode())

    def run_supervisor(self, failures):
        self.failures["heartbeat"] = failures
        self.failures["result/" + main.output_key(0) + ".pt"] = [TimeoutError()]
        self.failures["result/" + main.output_key(0) + ".json"] = [TimeoutError()]

        def spawn(args, **kw):
            i = int(args[-2])
            f = self.out / (main.output_key(i) + ".json")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.with_suffix(".pt").write_bytes(b"state")
            f.write_bytes(b'{"status":"done"}')
            return type("Worker", (), {"stdin": io.BytesIO(), "poll": lambda self: 0})()

        with (
            patch.object(main, "OUT", self.out),
            patch.object(main, "STOP", self.out / "STOP"),
            patch.object(main, "stats", return_value={"free_mib": 139000}),
            patch.object(main, "stage", return_value=1),
            patch.object(
                main.shutil,
                "disk_usage",
                return_value=type("Disk", (), {"free": 2**36}),
            ),
            patch.object(main.subprocess, "Popen", spawn),
            concurrent.futures.ThreadPoolExecutor(4) as pool,
        ):
            self.assertEqual(main.supervise(self.out, self.link, pool), 0)
        self.assertEqual(
            list(self.saved),
            [
                "result/" + main.output_key(i) + ext
                for i in range(5)
                for ext in (".pt", ".json")
            ],
        )
        self.assertEqual(self.events[-1], "complete")

    def test_heartbeat_and_final_retries(self):
        self.run_supervisor([TimeoutError()])
        self.assertIn("heartbeat", self.events)

    def test_heartbeat_exhaustion(self):
        self.run_supervisor([TimeoutError()] * 8)
        self.assertFalse(self.failures["heartbeat"])

    def test_checkpoint_exhaustion_and_recovery(self):
        j = Journal(
            self.link, self.out / "a.json", main.PLAN, main.JOBS[0], lambda: False
        )
        route = "resume/" + j.name + "/state.pt"
        j.signature = ()
        self.failures[route] = [TimeoutError()] * 8
        j.snapshot(epoch=1, offset=64)
        self.assertTrue(j.path.is_file())
        self.assertFalse(self.saved or self.events)
        self.assertEqual(
            [c.args[0] for c in self.sleep.call_args_list], [1, 2, 4, 8, 16, 32, 48]
        )
        self.failures[route] = [
            TimeoutError(),
            urllib.error.URLError("offline"),
            ConnectionResetError(),
            http.client.IncompleteRead(b""),
            urllib.error.HTTPError("", 503, "busy", {}, None),
        ]
        with patch("time.monotonic", return_value=j.due_at + 1):
            self.assertTrue(j.due())
            j.snapshot(epoch=1, offset=128)
        self.assertEqual(self.saved[route], j.path.read_bytes())
        self.assertEqual(self.events, ["checkpoint"])
        j.stop = lambda: True
        self.failures[route] = [TimeoutError()] * 8
        with self.assertRaises(TimeoutError):
            j.snapshot(epoch=1, offset=192)

    def test_rejection_and_final_failure_propagate(self):
        self.failures["register"] = [
            urllib.error.HTTPError("", 403, "rejected", {}, None)
        ]
        with self.assertRaises(urllib.error.HTTPError):
            self.link.request("register", b"pod")
        self.sleep.assert_not_called()
        self.failures["result/final"] = [TimeoutError()] * 8
        with self.assertRaises(TimeoutError):
            self.link.put(Path("manifest.json"), "final")


if __name__ == "__main__":
    unittest.main()
