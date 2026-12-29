import json, tempfile, unittest, torch
from pathlib import Path
from unittest.mock import patch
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
    def test_refit_resume_manifest_fields(self):
        entries = json.loads(Path("manifest.json").read_bytes())["entries"]
        self.assertEqual([e["spec"]["name"] for e in entries], ["refit-23", "refit-31", "refit-43"])
        self.assertEqual([e["epoch"] for e in entries], [32, 32, 32])
        for e in entries:
            self.assertEqual(len(e["restore"]), 64)
            self.assertTrue(e["spec"]["final"])
            self.assertEqual(e["spec"]["limit"], 36)

    def test_refit_protocol_all_three(self):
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
                self.assertEqual(row["record"]["epoch"], 36)
                self.assertEqual(row["record"]["seed"], e["spec"]["seed"])
                self.assertFalse(row["record"]["stopped"])
                self.assertEqual(row["spec"], e["spec"])
                pt = root / str(i) / "shards/lra6--Retrieval--GRU" / (e["spec"]["name"] + ".pt")
                self.assertTrue(pt.is_file())
                self.assertFalse((root / str(i) / "shards/lra6--Retrieval--GRU" / (e["spec"]["name"] + f".{e['spec']['seed']}.pt")).exists())
                self.assertEqual(sha(pt.read_bytes()), row["sha256"])

    def test_real_restore_rejects_bad_digest(self):
        entries = json.loads(Path("manifest.json").read_bytes())["entries"]
        e = entries[0]
        class BadLink(Transport):
            def request(self, key, data=None):
                if key.endswith("meta.json"):
                    return json.dumps(dict(size=4, sha256=e["restore"]))
                return b"evil"
        class DummyData:
            y = [0] * 165176
            cut = 147086
            def config(self):
                return dict(paired=True)
        with tempfile.TemporaryDirectory() as d, patch.object(shard.h, "load", return_value=DummyData()):
            with self.assertRaises(AssertionError):
                shard.run(e, Path(d), Path(d), BadLink(), lambda: False, float("inf"), False, "cpu")

    def test_final_completion_from_epoch32_to_36(self):
        """Verify epoch 32->36 completion writes final .pt and .json, clears .mid.pt, and validates strictly."""
        import numpy as np
        from scripts.overnight.data import Dataset
        torch.set_num_threads(1)
        e = json.loads(Path("manifest.json").read_bytes())["entries"][0]
        spec = e["spec"]
        name = spec["name"]
        seed = spec["seed"]
        x = np.random.default_rng(7).integers(0, 256, (192, 32, 1), dtype=np.int16)
        data = Dataset(
            x,
            np.arange(192) % 2,
            cut=128,
            vocab=257,
            pair=x[::-1].copy(),
            pair_lengths=np.full(192, 32),
        )
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            directory = out / "shards/lra6--Retrieval--GRU"
            directory.mkdir(parents=True, exist_ok=True)
            # First run synthetic to epoch 2, then rewrite saved checkpoint to epoch 32
            link = Transport()
            row0 = shard.run(e, None, out / "seed", link, lambda: False, float("inf"), True, "cpu")
            self.assertEqual(row0["record"]["epoch"], 36)
            mid_seed = out / "seed" / "shards/lra6--Retrieval--GRU" / f"{name}.mid.pt"
            self.assertFalse(mid_seed.exists())
            import io
            buf = io.BytesIO(link.saved)
            mid_obj = torch.load(buf, weights_only=True, map_location="cpu")
            mid_obj["epoch"] = 32
            for st in mid_obj["opt"]["state"].values():
                st["step"] = torch.tensor(32 * 3, dtype=st["step"].dtype)
            out_buf = io.BytesIO()
            torch.save(mid_obj, out_buf)
            ep32_bytes = out_buf.getvalue()
            # Validate epoch-32 checkpoint strictly on CPU
            validated = shard.validate(spec, data.config(), io.BytesIO(ep32_bytes), True)
            self.assertEqual(validated["epoch"], 32)
            # Resume directly from epoch 32 to final limit=36 via real train.train()
            mid_path = directory / (name + ".mid.pt")
            mid_path.write_bytes(ep32_bytes)
            seen_epochs = []
            class Epoch32Remote(shard.progress.Progress):
                def end_epoch(self, model, opt, best, epoch, batch, scan):
                    seen_epochs.append(epoch)
                    self.save(model, opt, best, epoch, batch, scan)
            with patch.object(shard.train, "Progress", Epoch32Remote):
                row = shard.train.train(
                    spec,
                    directory,
                    directory / name,
                    torch.device("cpu"),
                    float("inf"),
                    data=data,
                    every=180,
                )
            self.assertEqual(seen_epochs, [33, 34, 35])
            self.assertEqual(row["record"]["epoch"], 36)
            self.assertEqual(row["record"]["seed"], seed)
            self.assertEqual(row["record"]["batch"], 64)
            self.assertFalse(row["record"]["stopped"])
            self.assertFalse(mid_path.exists())
            save = directory / f"{name}.{seed}.pt"
            final_pt = directory / f"{name}.pt"
            final_json = directory / f"{name}.json"
            self.assertTrue(save.is_file() and final_json.is_file())
            import os
            os.replace(save, final_pt)
            self.assertEqual(sha(final_pt.read_bytes()), row["sha256"])
            ck = shard.validate(spec, data.config(), final_pt, False)
            self.assertEqual(ck["record"], row["record"])
            self.assertEqual(json.loads(final_json.read_bytes())["sha256"], row["sha256"])


if __name__ == "__main__":
    unittest.main()
