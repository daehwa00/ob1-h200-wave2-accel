"""Transport adapter around the unmodified R3 planner, trial and trainer."""

import sys
from pathlib import Path
from link import sha, notify, NETWORK_ERRORS
from resume import fetch, push, restore_file

sys.path.insert(0, str(Path(__file__).resolve().parent / "r3"))
import train, plan, progress
from plan import torch, h


def validate(spec, data, path, mid):
    d = torch.load(path, weights_only=True, map_location="cpu")
    if mid:
        assert (
            d["spec"] == spec
            and d["offset"] == 0
            and d["batch"] == 64
            and not d["scan"]
        )
    else:
        assert set(d) == {"model", "opt", "best", "epoch"}
    assert 1 <= d["epoch"] <= 40
    cfg = {
        k: v
        for k, v in spec["cfg"].items()
        if k not in ("lr", "grad_clip", "weight_decay")
    }
    model = h.build_model("GRU", **data, **cfg, official=True, compile_scan=False)
    model.load_state_dict(d["model"], strict=True)
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())
    assert d["opt"]["state"] and all(
        torch.isfinite(v).all() for u in d["opt"]["state"].values() for v in u.values()
    )
    return d


def run(entry, root, out, link, stop, deadline, synthetic=False, device="cuda"):
    spec = entry["spec"]
    job = entry["job"]
    key = plan.key(job)
    name = spec["name"]
    ident = key + "--" + name
    assert key == "lra6--Retrieval--GRU" and spec in plan.plan(job, {})[0][1:6]
    directory = out / "shards" / key
    directory.mkdir(parents=True, exist_ok=True)
    mid = directory / (name + ".mid.pt")
    if synthetic:
        import numpy as np
        from scripts.overnight.data import Dataset

        x = np.random.default_rng(7).integers(0, 256, (192, 32, 1), dtype=np.int16)
        data = Dataset(
            x,
            np.arange(192) % 2,
            cut=128,
            vocab=257,
            pair=x[::-1].copy(),
            pair_lengths=np.full(192, 32),
        )
    else:
        data = h.load(root, "lra6", "Retrieval")
        assert (len(data.y), data.cut) == (165176, 147086) and data.config()["paired"]

    def restore(expected):
        b = fetch(link, ident)
        if expected is None:
            assert b is None
            epoch = 0
        else:
            assert sha(b) == expected
            restore_file(mid, b)
            state = validate(spec, data.config(), mid, True)
            assert device == "cpu" or state["cuda"] is not None
            epoch = state["epoch"]
            if not synthetic:
                assert epoch == entry["epoch"]
                assert all(
                    v["step"].item() == epoch * 2299
                    for v in state["opt"]["state"].values()
                )
        assert not link.event(
            phase="shard_restore", job=ident, epoch=epoch, sha256=expected, batch=64
        )
        return epoch

    restore(None if synthetic else entry["restore"])

    class Remote(progress.Progress):
        def __init__(self, *args):
            super().__init__(*args)
            self.partial = False

        def begin(self, batch, scan):
            assert batch == 64 and not scan
            return super().begin(batch, scan)

        def step(self, model, opt, best, epoch, offset, n, *args):
            super().step(model, opt, best, epoch, offset, n, *args)
            # A late final commit can admit c04 with less than one epoch left.
            # At STOP retain the verified epoch boundary, never a partial GRU.
            if (
                not synthetic and name == "c04-s7-e40"
                and epoch == entry["epoch"] + 1 and offset < n and stop()
            ):
                original = mid.read_bytes()
                assert sha(original) == entry["restore"]
                push(link, ident, original)
                link.event(
                    phase="shard_checkpoint", job=ident, epoch=entry["epoch"],
                    offset=0, batch=64, sha256=entry["restore"], size=len(original),
                    required=True, retained=True,
                )
                raise progress.Pause

        def end_epoch(self, model, opt, best, epoch, batch, scan):
            self.save(model, opt, best, epoch, batch, scan)
            must = (
                stop()
                or self.last + 1.2 * (self.last - self.started) >= self.deadline
                or (synthetic and epoch == 2 and not replay)
            )
            b = self.path.read_bytes()
            try:
                push(link, ident, b)
            except NETWORK_ERRORS as exc:
                if must or stop():
                    raise
                print("deferred", ident, type(exc).__name__, flush=True)
                return
            requested = notify(
                link,
                phase="shard_checkpoint",
                job=ident,
                epoch=epoch,
                offset=0,
                batch=batch,
                sha256=sha(b),
                size=len(b),
                required=must,
            )
            if must or requested or stop():
                raise progress.Pause

    train.Progress = Remote

    def attempt():
        return train.train(
            spec,
            directory,
            out / "unused.json",
            torch.device(device),
            deadline,
            data=data,
            every=180,
        )

    replay = False
    if synthetic:
        try:
            attempt()
        except progress.Pause:
            pass
        else:
            raise AssertionError("STOP ignored")
        digest = sha(mid.read_bytes())
        mid.unlink()
        assert restore(digest) == 2
        replay = True
    try:
        row = attempt()
    except progress.Pause:
        assert not synthetic
        raise SystemExit(75)
    assert row["record"]["batch"] == 64 and row["spec"] == spec
    path = directory / (name + ".pt")
    assert sha(path.read_bytes()) == row["sha256"]
    state = validate(spec, data.config(), path, False)
    assert row["record"]["epoch"] == state["epoch"]
    assert all(row["record"][k] == v for k, v in state["best"].items())
    plan.plan(job, {name: row})
    if device == "cuda":
        assert not torch.cuda.memory_stats()["num_ooms"]
    return row
