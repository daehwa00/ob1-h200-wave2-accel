import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import zlib
from pathlib import Path

import torch
from link import Link, sha
from overnight.smoke_test import CASES, run
from overnight.wave2 import LRU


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
    from shard import run

    if device == "cuda":
        gpu()
        torch.cuda.set_per_process_memory_fraction(
            main.LIMIT_GIB * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
    link = Link("pre", sys.stdin.readline().strip())
    run(main.ENTRIES[index], None, out, link, lambda: False, float("inf"), True, device)
    (out / f"ready-{index}").touch()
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
            if all((out / f"ready-{i}").exists() for i in indices):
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
        replayed_shards=len(main.ENTRIES),
        smoke_ms=times,
        fft_error=err,
        MB_s=len(data) / 1e6 / seconds,
        **info,
    )
