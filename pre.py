import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import zlib
from pathlib import Path
from types import SimpleNamespace

import torch
from link import Link, sha
from overnight.smoke_test import CASES, run
from overnight.wave2 import LRU


def resume_probe(link, out, job, device="cuda"):
    import numpy as np
    from overnight import hpo
    from overnight.data import Dataset, Prepared
    from resume import Journal

    d = Dataset(
        np.random.default_rng(7).normal(size=(192, 16, 1)).astype("f"),
        np.arange(192) % 2,
    )
    split = Prepared(d, 7, torch.device(device))
    cfg = hpo.wave2_candidates(job["model"], d, True, [])[0]
    plan = {"inputs": {}}
    first = Journal(link, out / "first.json", plan, job, lambda: True)
    try:
        first(job, split, cfg, 7, 2, 2, True, compile_scan=False)
    except SystemExit as e:
        assert e.code == 75
    else:
        raise AssertionError("checkpoint STOP ignored")
    second = Journal(link, out / "second.json", plan, job, lambda: False)
    assert second.state["current"]["partial"]["offset"] == 64
    result, _ = second(job, split, cfg, 7, 2, 2, True, compile_scan=False)
    assert result["epoch"] == 2 and result["batch"] == 64
    third = Journal(link, out / "third.json", plan, job, lambda: False)
    assert third(job, split, cfg, 7, 2, 2, True, compile_scan=False)[0] == result
    assert len(third.state["completed"]) == 1
    assert third.path.read_bytes() == second.path.read_bytes()


def gpu():
    assert (
        os.environ["NVIDIA_TF32_OVERRIDE"]
        == os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"]
        == "0"
    )
    assert os.environ["TF32"] == "0"
    assert os.environ["test_access"] == "false"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert (
        not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32
    )
    assert torch.cuda.device_count() == 1
    assert torch.version.cuda.split(".")[0] == "13"
    p = torch.cuda.get_device_properties(0)
    assert "H200" in p.name and p.total_memory > 130 * 2**30
    return {
        "device": p.name,
        "mib": p.total_memory // 2**20,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "tf32": False,
        "test_access": False,
    }


def smoke(d):
    times = {}
    for m in ("LRU", "CNN1D", "TCN", "iTransformer", "LSTM"):
        times[m] = {c: round(run(m, c, d, 1, False, False), 2) for c in CASES}
    layer = LRU(32, 16, 0.99).to(d)
    x = torch.randn(2, 129, 32, device=d)
    valid = torch.arange(129, device=d)[None, :] < torch.tensor(
        [[129], [117]], device=d
    )
    y = layer(x, valid, prefix_valid=True)
    ref = layer(x, valid, initial=torch.zeros(2, 16, dtype=torch.complex64, device=d))
    torch.testing.assert_close(y, ref, atol=3e-5, rtol=3e-5)
    return times, layer, (y - ref).abs().max().item()


def synthetic(index, out, main, device="cuda"):
    from overnight.hpo import atomic, profile
    from overnight.models import build_model

    if device == "cuda":
        gpu()
        torch.cuda.set_per_process_memory_fraction(
            main.LIMIT_GIB * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
    job = main.JOBS[index]
    if index:
        from shard import run

        link = Link("pre", sys.stdin.readline().strip())
        run(
            main.ENTRIES[index],
            None,
            out,
            link,
            lambda: False,
            float("inf"),
            True,
            device,
        )
        (out / f"ready-{index}").touch()
        for _ in range(300):
            if (out / f"release-{index // main.MAX_WORKERS}").exists():
                return
            time.sleep(1)
        raise TimeoutError("barrier")
    length = {
        "Text": 4096,
        "Image": 1024,
        "ListOps": 2000,
        "PathFinder": 1024,
        "Sleep-EDF": 3000,
        "Retrieval": 4096,
    }[job["task"]]
    _, _, seeds = profile(
        job, SimpleNamespace(y=range(1000), x=SimpleNamespace(shape=(1000, length, 1)))
    )
    assert list(seeds) == main.SEEDS[index]
    key = main.stem(job)
    for seed in seeds:
        torch.manual_seed(seed)
        model = build_model(
            job["model"],
            channels=1,
            outputs=2,
            length=length,
            has_missing=False,
            irregular=False,
            paired=False,
            vocab=0,
            official=True,
            compile_scan=False,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters())
        x = torch.randn(2, length, 1, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = model(x=x, lengths=torch.full((2,), length, device=device))
        loss = pred.float().square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        path = out / (key + f".{seed}.pt")
        atomic(path, {"seed": seed, "weights": model.state_dict()}, True)
        model.load_state_dict(torch.load(path, weights_only=True)["weights"])
    if device == "cuda":
        torch.cuda.synchronize()
        assert not torch.cuda.memory_stats()["num_ooms"]
    atomic(
        out / (key + ".json"),
        {
            "job": job,
            "status": "done",
            "test_access": False,
            "refits": [{"seed": s} for s in seeds],
            "peak_mib": torch.cuda.max_memory_reserved() // 2**20
            if device == "cuda"
            else 0,
        },
    )
    for _ in range(300):
        if (out / f"release-{index // main.MAX_WORKERS}").exists():
            return
        time.sleep(1)
    raise TimeoutError("barrier")


def cohort(out, main, start, link):
    indices = range(start, min(len(main.JOBS), start + main.MAX_WORKERS))
    workers = []
    try:
        assert not main.admit(0, main.MIN_FREE_MIB - 1)
        for i in indices:
            assert main.admit(len(workers), main.stats()["free_mib"])
            workers.append(
                subprocess.Popen(
                    [sys.executable, "-Bu", __file__, str(i)], stdin=subprocess.PIPE
                )
            )
            workers[-1].stdin.write((link.token + "\n").encode())
            workers[-1].stdin.close()
        assert not main.admit(main.MAX_WORKERS, main.stats()["free_mib"])
        for _ in range(240):
            assert all(p.poll() is None for p in workers)
            if all(
                (
                    (out / f"ready-{i}").exists()
                    if i
                    else (out / (main.output_key(i) + ".json")).exists()
                )
                for i in indices
            ):
                break
            time.sleep(1)
        else:
            raise TimeoutError("concurrent synthetic runs")
        snapshot = main.stats()
    finally:
        (out / f"release-{start // main.MAX_WORKERS}").touch()
        codes = [p.wait(timeout=60) for p in workers]
    assert codes == [0] * len(indices)
    return snapshot


def certify(out, main, link):
    snapshot = [
        cohort(out, main, start, link)
        for start in range(0, len(main.JOBS), main.MAX_WORKERS)
    ]
    for i in range(len(main.JOBS)):
        key = main.output_key(i)
        if i:
            try:
                link.request(
                    "result/" + key + ".json",
                    (out / (key + ".json")).read_bytes(),
                    attempts=1,
                )
            except urllib.error.HTTPError as e:
                assert e.code == 403
            else:
                raise AssertionError("early shard commit")
            for suffix in (".pt", ".json"):
                link.put(out / (key + suffix), key + suffix)
            continue
        report = key + ".json"
        for seed in main.SEEDS[i]:
            try:
                link.request(
                    "result/" + report, (out / report).read_bytes(), attempts=1
                )
            except urllib.error.HTTPError as e:
                assert e.code == 403
            else:
                raise AssertionError("accepted incomplete refits")
            ck = key + f".{seed}.pt"
            link.put(out / ck, ck)
        link.put(out / report, report)
    return snapshot


if __name__ == "__main__":
    os.environ["LIMIT"] = "36000"
    import main

    out = main.OUT / "pre"
    if len(sys.argv) > 1:
        synthetic(int(sys.argv[1]), out, main)
        sys.exit(0)
    out.mkdir(parents=True, exist_ok=True)
    info = gpu()
    link = Link("pre")
    assert not link.event(phase="pre", **info)
    digest = link.request("probe_sha").decode()
    start = time.monotonic()
    data = link.request("probe")
    seconds = time.monotonic() - start
    assert len(data) == 16 * 2**20 and sha(data) == digest
    packed = zlib.compress(data, 1)

    class Probe:
        def request(self, path):
            pos = int(path.split("/")[-1])
            return packed[pos : pos + 8 * 2**20]

    main.PLAN = {
        "inputs": {
            "0": {
                "task": "probe",
                "path": "probe.bin",
                "sha": sha(packed),
                "raw_sha": digest,
                "size": len(packed),
            }
        }
    }
    with tempfile.TemporaryDirectory() as tmp:
        assert main.stage("probe", Path(tmp), Probe()) == len(packed)
    assert __import__("shutil").disk_usage("/tmp").free > 16 * 2**30
    times, layer, err = smoke(torch.device("cuda"))
    snapshot = certify(out, main, link)
    # The single synthetic job uses one journal for STOP, transfer and replay.
    resume_probe(link, out, main.JOBS[0])
    assert link.request("stop_probe") == b"stop"
    assert not link.event(
        phase="preflight_pass",
        workers=main.MAX_WORKERS,
        allocator_gib=main.LIMIT_GIB,
        gate_mib=main.MIN_FREE_MIB,
        snapshot=snapshot,
        seeds=main.SEEDS,
        early_rejections=sum(map(len, main.SEEDS)),
        stop_probe=True,
        resume_roundtrip=True,
        resumed_lstm=True,
        replayed_shards=4,
        smoke_ms=times,
        fft_error=err,
        MB_s=len(data) / 1e6 / seconds,
        **info,
    )
