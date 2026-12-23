"""Replay the exact pinned HPO selector with lazy, filesystem-backed trials."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from scripts.overnight import hpo as h
import torch

BENCH = ROOT.parent / "ob1_bench"
OUTPUT = BENCH / "results_tail_r2/overnight_v1"
DATA = BENCH / "data"
SHARDS = ROOT / "shards"
ORDER = "CWRU PhysioNet2019 Text Image ListOps PathFinder Sleep-EDF Retrieval Path-X".split()


def key(job):
    return "--".join(job[k] for k in ("suite", "task", "model"))


def output(job, base=OUTPUT):
    return base / job["suite"] / job["task"] / (job["model"] + ".json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jobs():
    p = ROOT / "manifest.json"
    assert sha(p) == "40feb04de6e45bd562ad509b250b862ca4ddafc306c80284d7d986bd9f85aaa1"
    rows = json.loads(p.read_text())
    assert len(set(map(key, rows))) == len(rows) == 28
    assert all(
        j["model"] not in h.WAVE2_MODELS and j["cluster"] == "hangang" for j in rows
    )
    return sorted(rows, key=lambda j: ORDER.index(j["task"]))


def scan(j):
    return j["model"] in ("Mamba2", "Mamba3", "GDN", "GDN2")


def profile(j, data=None):
    # All 28 are large-N. Only CWRU falls outside LRA and CLINICAL[:5].
    # Reject any discrepancy with the real dataset before starting training.
    shape = SimpleNamespace(y=range(3000), x=SimpleNamespace(shape=(3000, 1024, 1)))
    expected = h.profile(j, shape)
    assert expected[0] is j["heavy"]
    if data is not None:
        assert len(data.y) > 150 and h.profile(j, data) == expected
    return expected


@lru_cache(None)
def candidates(model, heavy):
    return list(h.configs(model, heavy, small=False))


@lru_cache(None)
def read_record(p):
    # Immutable after the JSON commit, under the shard lease.
    return json.loads(p.read_text())


class Barrier(Exception):
    pass


def plan(j, records):
    """Return the ready DAG frontier or a completed hpo.execute-style report.

    Supply only the split seed and prior state ID to hpo.select. The actual
    split/weights live in the child. Block rank/score on missing trial results.
    """
    heavy, epochs, seeds = profile(j)
    cfgs = candidates(j["model"], heavy)
    requested, used, pending, selection = [], [], [], []

    def lookup(spec):
        name = spec["name"]
        requested.append(name)
        if name not in records:
            pending.append(spec)
            return {"stopped": False}
        row = records[name]
        assert row["spec"] == spec
        used.append(row)
        if "error" in row:
            raise FloatingPointError(row["error"])
        return row["record"]

    def trial(
        job, split, cfg, seed, limit, max_epochs, heavy, resume=None, compile_scan=True
    ):
        assert seed == split and compile_scan == scan(j) and max_epochs == epochs
        i = cfgs.index(cfg)
        name = f"c{i:02d}-s{seed}-e{limit}"
        record = lookup(
            dict(
                job=j,
                name=name,
                cfg=cfg,
                seed=seed,
                limit=limit,
                previous=resume,
                final=False,
            )
        )
        return record, name if limit < max_epochs and not record["stopped"] else None

    def guard(f):
        def call(x):
            if pending:
                raise Barrier
            return f(x)

        return call

    # Private globals, never patch the original selector or its module.
    select = FunctionType(
        h.select.__code__,
        dict(
            h.select.__globals__,
            Prepared=lambda data, seed, device: seed,
            configs=lambda name, heavy, small: cfgs,
            run_trial=trial,
            rank=guard(h.rank),
            score=guard(h.score),
        ),
    )
    try:
        winner, length = select(
            j, SimpleNamespace(y=range(3000)), None, heavy, epochs, selection, scan(j)
        )
        assert not pending
        refits = [
            lookup(
                dict(
                    job=j,
                    name=f"refit-{s}",
                    cfg=winner,
                    seed=s,
                    limit=length,
                    previous=None,
                    final=True,
                )
            )
            for s in seeds
        ]
    except (Barrier, FloatingPointError):
        if not pending:
            raise
    if pending:
        return pending, None
    assert set(requested) == set(records)
    meta = used[0]["meta"]
    assert all(r["meta"] == meta for r in used)
    return [], dict(
        job=j,
        selection=selection,
        test_access=False,
        **meta,
        status="done",
        winner=winner,
        refits=refits,
        seconds=max(r["end"] for r in used) - min(r["start"] for r in used),
    )


def verify_pt(path, job, record, expected=None):
    digest = sha(path)
    assert expected is None or digest == expected, path
    ck = torch.load(path, weights_only=True, map_location="cpu")
    assert set(ck) == {
        "record",
        "weights",
        "mean",
        "scale",
        "target_mean",
        "target_std",
        "labels",
    }
    assert ck["record"] == record and record["epoch"] >= 1
    for t in [
        *ck["weights"].values(),
        ck["mean"],
        ck["scale"],
        ck["target_mean"],
        ck["target_std"],
    ]:
        assert torch.isfinite(torch.as_tensor(t)).all(), path
    assert (ck["scale"] > 0).all() and ck["target_std"] > 0
    # Hangang is aarch64, so Mamba2 is the torch implementation.
    model = h.build_model(
        job["model"], **record["config"], official=False, compile_scan=False
    )
    model.load_state_dict(ck["weights"], strict=True)
    return digest


def verify(j, report, out, hashes):
    heavy, _, seeds = profile(j)
    assert (
        report["status"] == "done"
        and report["job"] == j
        and report["test_access"] is False
    )
    assert report["profile"] == ("heavy" if heavy else "standard") and report["n"] > 150
    assert [r["seed"] for r in report["refits"]] == list(seeds)
    json.dumps(report, allow_nan=False)
    return {
        str(r["seed"]): verify_pt(
            out.with_suffix(".%s.pt" % r["seed"]), j, r, hashes[str(r["seed"])]
        )
        for r in report["refits"]
    }
