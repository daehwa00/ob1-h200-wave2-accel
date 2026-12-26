import json, tempfile, unittest, torch
from pathlib import Path
from link import sha
import shard
from unittest.mock import patch, Mock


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
    def test_late_slot_stop_retains_original_epoch(self):
        entry = json.loads(Path("manifest.json").read_bytes())["entries"][-1]
        self.assertEqual(entry["spec"]["name"], "c04-s7-e40")
        link = Transport()
        link.saved = b"initial epoch"
        entry["restore"] = sha(link.saved)
        data = Mock(cut=147086, y=range(165176))
        data.config.return_value = {"paired": True}
        state = {"epoch": 19, "opt": {"state": {0: {"step": torch.tensor(19 * 2299)}}}}

        def run_epoch(*args, **kwargs):
            progress = shard.train.Progress.__new__(shard.train.Progress)
            progress.step(None, None, None, 20, 64, 147086)
            self.fail("missed STOP")

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(shard.h, "load", return_value=data),
            patch.object(shard, "validate", return_value=state),
            patch.object(shard.train, "train", side_effect=run_epoch),
            patch.object(shard.progress.Progress, "step"),
            patch.object(link, "event", wraps=link.event) as event,
            self.assertRaises(SystemExit) as result,
        ):
            shard.run(entry, None, Path(d), link, lambda: True, 0, device="cpu")
        self.assertEqual(result.exception.code, 75)
        self.assertEqual(link.saved, b"initial epoch")
        self.assertEqual(link.epochs, [19])
        receipt = event.call_args.kwargs
        self.assertTrue(receipt["required"] and receipt["retained"])
        self.assertEqual(receipt["sha256"], entry["restore"])

    def test_protocol(self):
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
                assert link.epochs[:2] == ([2, 3] if not i else [1, 2])
                assert row["record"]["epoch"] >= 9
                assert row["spec"] == e["spec"]
