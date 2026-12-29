import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import shard
import torch
from link import sha


class Transport:
    def __init__(self, fail=0):
        self.saved = None
        self.fail = fail
        self.epochs = []

    def event(self, **kw):
        if kw["phase"] == "shard_checkpoint":
            self.epochs.append(kw["epoch"])
        return False

    def request(self, key, data=None):
        if data:
            if self.fail:
                self.fail -= 1
                raise TimeoutError()
            self.saved = data
            return sha(data).encode()
        if key.endswith("meta.json"):
            return json.dumps(
                dict(size=len(self.saved), sha256=sha(self.saved))
                if self.saved
                else None
            )
        return self.saved


class TestShard(unittest.TestCase):
    def test_manifest_fields(self):
        entries = json.loads(Path("manifest.json").read_bytes())["entries"]
        self.assertEqual(
            [e["spec"]["name"] for e in entries],
            ["c02-s7-e25", "c03-s7-e25", "c04-s7-e25", "c05-s7-e25"],
        )
        self.assertEqual([e["epoch"] for e in entries], [0, 0, 0, 0])
        for e in entries:
            self.assertIsNone(e["restore"])
            self.assertFalse(e["spec"]["final"])
            self.assertEqual(e["spec"]["seed"], 7)
            self.assertEqual(e["spec"]["limit"], 25)

    def test_fresh_start_and_stop_replay_all_four(self):
        torch.set_num_threads(1)
        entries = json.loads(Path("manifest.json").read_bytes())["entries"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            link = Transport(2)
            with self.assertRaises(TimeoutError):
                shard.run(
                    entries[0],
                    None,
                    root,
                    link,
                    lambda: False,
                    float("inf"),
                    True,
                    "cpu",
                )
            for i, e in enumerate(entries):
                link = Transport(int(i == 0))
                row = shard.run(
                    e,
                    None,
                    root / str(i),
                    link,
                    lambda: False,
                    float("inf"),
                    True,
                    "cpu",
                )
                self.assertEqual(link.epochs[:2], [2, 3] if not i else [1, 2])
                self.assertEqual(row["record"]["seed"], 7)
                self.assertEqual(row["record"]["batch"], 64)
                self.assertTrue(1 <= row["record"]["epoch"] <= 25)
                self.assertTrue(
                    row["record"]["epoch"] == 25 or row["record"]["stopped"] is True
                )
                self.assertEqual(row["spec"], e["spec"])
                pt = (
                    root
                    / str(i)
                    / "shards/lra6--Path-X--GRU"
                    / (e["spec"]["name"] + ".pt")
                )
                self.assertTrue(pt.is_file())
                self.assertEqual(sha(pt.read_bytes()), row["sha256"])

    def test_nonfinite_error_isolated_without_pt(self):
        torch.set_num_threads(1)
        e = json.loads(Path("manifest.json").read_bytes())["entries"][0]

        class DummyData:
            y = [0] * 180000
            cut = 160000

            def config(self):
                return shard.DATA_CONFIG

        class DummySplit:
            train = range(160000)
            val = range(20000)

        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            link = Transport()

            def boom(*args, **kwargs):
                raise FloatingPointError("nonfinite gradient/loss")

            with (
                patch.object(shard.h, "load", return_value=DummyData()),
                patch.object(shard.h, "Prepared", return_value=DummySplit()),
                patch.object(shard.train, "run_trial", side_effect=boom),
            ):
                row = shard.run(
                    e, out, out, link, lambda: False, float("inf"), False, "cpu"
                )
            self.assertEqual(row["error"], "nonfinite gradient/loss")
            self.assertNotIn("record", row)
            self.assertNotIn("sha256", row)
            base = out / "shards/lra6--Path-X--GRU" / e["spec"]["name"]
            self.assertTrue(base.with_suffix(".json").is_file())
            self.assertFalse(base.with_suffix(".pt").exists())

    def test_real_data_assertion_rejects_bad_shape(self):
        e = json.loads(Path("manifest.json").read_bytes())["entries"][0]

        class DummyData:
            y = [0] * 10
            cut = 5

            def config(self):
                return shard.DATA_CONFIG

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(shard.h, "load", return_value=DummyData()),
        ):
            with self.assertRaises(AssertionError):
                shard.run(
                    e, Path(d), Path(d), Transport(), lambda: False, float("inf"), False, "cpu"
                )

    def test_epoch_boundary_mid_checkpoint_roundtrip(self):
        import numpy as np
        from scripts.overnight.data import Dataset

        torch.set_num_threads(1)
        e = json.loads(Path("manifest.json").read_bytes())["entries"][0]
        spec = e["spec"]
        name = spec["name"]
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, (192, 32, 1)).astype(np.float32)
        data = Dataset(x, np.arange(192) % 2, cut=128)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            link = Transport()
            row = shard.run(
                e, None, out, link, lambda: False, float("inf"), True, "cpu"
            )
            self.assertIsNotNone(link.saved)
            mid = shard.validate(spec, data.config(), io.BytesIO(link.saved), True)
            self.assertTrue(1 <= mid["epoch"] < 25)
            self.assertIn("best_epoch", mid["best"])
            pt = out / "shards/lra6--Path-X--GRU" / (name + ".pt")
            ck = shard.validate(spec, data.config(), pt, False)
            self.assertEqual(ck["epoch"], row["record"]["epoch"])


if __name__ == "__main__":
    unittest.main()
