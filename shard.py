"""Transport adapter around the unmodified R3 planner, trial and trainer for Wave 3a Path-X/GRU (c02-c05, seed=7, limit=25, final=false)."""

import math
import os
import sys
from pathlib import Path

from link import NETWORK_ERRORS, notify, sha
from resume import fetch, push, restore_file

sys.path.insert(0, str(Path(__file__).resolve().parent / "r3"))
import plan
import progress
import train
from plan import h, torch

KEY = "lra6--Path-X--GRU"
SEED = 7
LIMIT_EPOCHS = 25
STEPS_PER_EPOCH = 2500
DATA_CONFIG = {
    "channels": 1,
    "outputs": 2,
    "length": 16384,
    "has_missing": False,
    "irregular": False,
    "paired": False,
    "vocab": 0,
}
CANDIDATES = {
    "c02-s7-e25": {
        "d_model": 32,
        "depth": 3,
        "lr": 0.004952708782069002,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "grad_clip": 0.5,
    },
    "c03-s7-e25": {
        "d_model": 64,
        "depth": 2,
        "lr": 0.00415241727533537,
        "weight_decay": 0.0,
        "dropout": 0.1,
        "grad_clip": 2.0,
    },
    "c04-s7-e25": {
        "d_model": 64,
        "depth": 4,
        "lr": 0.0005356089979683216,
        "weight_decay": 0.001,
        "dropout": 0.1,
        "grad_clip": 0.5,
    },
    "c05-s7-e25": {
        "d_model": 64,
        "depth": 3,
        "lr": 0.004952708782069002,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "grad_clip": 0.5,
    },
}


def _check_spec(spec):
    job = spec["job"]
    assert plan.key(job) == KEY
    assert spec["final"] is False
    assert spec["previous"] is None
    assert spec["seed"] == SEED
    assert spec["limit"] == LIMIT_EPOCHS
    assert spec["name"] in CANDIDATES
    assert spec["cfg"] == CANDIDATES[spec["name"]]


def _check_best(best, epoch):
    assert isinstance(best, dict)
    assert isinstance(best.get("best_epoch"), int)
    assert 1 <= best["best_epoch"] <= epoch
    for k, v in best.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            assert math.isfinite(v), (k, v)


def validate(spec, data, path, mid):
    _check_spec(spec)
    d = torch.load(path, weights_only=True, map_location="cpu")
    cfg = {
        k: v
        for k, v in spec["cfg"].items()
        if k not in ("lr", "grad_clip", "weight_decay")
    }
    if mid:
        assert (
            d["spec"] == spec
            and d["offset"] == 0
            and d["batch"] == 64
            and not d["scan"]
        )
        assert 1 <= d["epoch"] < spec["limit"]
        _check_best(d["best"], d["epoch"])
    else:
        assert set(d) == {"model", "opt", "best", "epoch"}
        assert 1 <= d["epoch"] <= spec["limit"]
        _check_best(d["best"], d["epoch"])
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
    seed = spec["seed"]
    ident = key + "--" + name
    assert job == spec["job"]
    _check_spec(spec)
    assert entry["seeds"] == [SEED]
    if entry["restore"] is None:
        assert entry["epoch"] == 0
    else:
        assert (
            isinstance(entry["restore"], str)
            and len(entry["restore"]) == 64
            and 1 <= entry["epoch"] < LIMIT_EPOCHS
        )
    directory = out / "shards" / key
    directory.mkdir(parents=True, exist_ok=True)
    mid = directory / (name + ".mid.pt")
    if synthetic:
        import numpy as np
        from scripts.overnight.data import Dataset

        # Continuous grayscale-like inputs matching Path-X (vocab=0, channels=1, outputs=2)
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, (192, 32, 1)).astype(np.float32)
        data = Dataset(x, np.arange(192) % 2, cut=128)
        steps_per_epoch = 2
    else:
        data = h.load(root, "lra6", "Path-X")
        assert (len(data.y), data.cut) == (180000, 160000)
        assert data.config() == DATA_CONFIG
        steps_per_epoch = STEPS_PER_EPOCH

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
                    v["step"].item() == epoch * steps_per_epoch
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
            # cuDNN GRU cannot resume mid-epoch. If STOP hits mid-epoch, retain the
            # last verified epoch-boundary checkpoint cleanly and pause.
            if not synthetic and epoch >= 1 and offset < n and stop():
                if self.path.exists():
                    prior_bytes = self.path.read_bytes()
                    push(link, ident, prior_bytes)
                    link.event(
                        phase="shard_checkpoint",
                        job=ident,
                        epoch=epoch - 1,
                        offset=0,
                        batch=64,
                        sha256=sha(prior_bytes),
                        size=len(prior_bytes),
                        required=True,
                        retained=True,
                    )
                else:
                    link.event(
                        phase="shard_stop_no_checkpoint",
                        job=ident,
                        epoch=epoch,
                        offset=offset,
                        batch=64,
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
            directory / name,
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

    # Deterministic OB1 nonfinite gradient/loss or OOM recorded cleanly without crashing pod
    if "error" in row:
        assert not spec["final"]
        assert isinstance(row["error"], str) and row["error"]
        assert row["spec"] == spec
        assert "record" not in row and "sha256" not in row
        assert not (directory / (name + ".pt")).exists()
        assert (directory / (name + ".json")).is_file()
        return row

    assert row["record"]["batch"] == 64 and row["record"]["seed"] == seed
    assert 1 <= row["record"]["epoch"] <= LIMIT_EPOCHS
    assert isinstance(row["record"]["stopped"], bool)
    assert row["record"]["epoch"] == LIMIT_EPOCHS or row["record"]["stopped"] is True
    assert row["spec"] == spec
    path = directory / (name + ".pt")
    assert path.is_file()
    assert sha(path.read_bytes()) == row["sha256"]
    ck = validate(spec, data.config(), path, False)
    assert ck["epoch"] == row["record"]["epoch"]
    assert ck["best"]["best_epoch"] == row["record"]["best_epoch"]
    if device == "cuda":
        assert not torch.cuda.memory_stats()["num_ooms"]
    return row
