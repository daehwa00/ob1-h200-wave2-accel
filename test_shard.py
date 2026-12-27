import json, tempfile, unittest, torch
from pathlib import Path
from link import sha
import shard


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
    def test_refit_protocol_all_three(self):
        torch.set_num_threads(1)
        entries = json.loads(Path("manifest.json").read_bytes())["entries"]
        self.assertEqual([e["spec"]["name"] for e in entries], ["refit-23", "refit-31", "refit-43"])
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
                self.assertEqual(row["record"]["epoch"], 36)
                self.assertEqual(row["record"]["seed"], e["spec"]["seed"])
                self.assertFalse(row["record"]["stopped"])
                self.assertEqual(row["spec"], e["spec"])
                pt = root / str(i) / "shards/lra6--Retrieval--GRU" / (e["spec"]["name"] + ".pt")
                self.assertTrue(pt.is_file())
                self.assertFalse((root / str(i) / "shards/lra6--Retrieval--GRU" / (e["spec"]["name"] + f".{e['spec']['seed']}.pt")).exists())
                self.assertEqual(sha(pt.read_bytes()), row["sha256"])


if __name__ == "__main__":
    unittest.main()
