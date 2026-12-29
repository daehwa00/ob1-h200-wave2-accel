"""Run pinned, development-only Wave 3a lra6/Path-X/GRU candidates (c02-c05, seed=7, limit=25, final=false) with 4 isolated CUDA workers."""

import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

from link import Link, notify

OUT = Path("/app/output/results/overnight_v1")
PLAN = json.loads(Path("manifest.json").read_text())
JOBS = [entry["job"] for entry in PLAN["entries"]]
SEEDS = [entry["seeds"] for entry in PLAN["entries"]]
ENTRIES = PLAN["entries"]
assert [(j["suite"], j["task"], j["model"]) for j in JOBS] == [
    ("lra6", "Path-X", "GRU")
] * 4
assert SEEDS == [[7], [7], [7], [7]]
assert [e["spec"]["name"] for e in ENTRIES] == [
    "c02-s7-e25",
    "c03-s7-e25",
    "c04-s7-e25",
    "c05-s7-e25",
]
assert all(
    e["spec"]["final"] is False
    and e["spec"]["limit"] == 25
    and e["spec"]["seed"] == 7
    and e["spec"]["previous"] is None
    and e["epoch"] == 0
    and e["restore"] is None
    for e in ENTRIES
)
assert len(PLAN["inputs"]) == 5
assert {v["task"] for v in PLAN["inputs"].values()} == {"Path-X"}
assert all("test" not in v["path"].lower() for v in PLAN["inputs"].values())
MAX_WORKERS = 4
LIMIT_GIB = 24
MIN_FREE_MIB = 40960


def admit(active, free_mib):
    return active < MAX_WORKERS and free_mib >= MIN_FREE_MIB


START = int(os.environ["START"])
assert int(os.environ["LIMIT"]) == 36000
STOP = OUT / "STOP"


def output_key(i):
    return "shards/lra6--Path-X--GRU/" + ENTRIES[i]["spec"]["name"]


def child(index, root):
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook

    from overnight.hpo import atomic
    from pre import gpu
    from shard import run

    gpu()
    torch.cuda.set_per_process_memory_fraction(
        LIMIT_GIB * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    heartbeat = OUT / f"progress-{index}.json"
    steps = 0
    last = 0

    def progress(*args):
        nonlocal steps, last
        steps += 1
        now = time.time()
        if now - last >= 5:
            stats = torch.cuda.memory_stats()
            atomic(
                heartbeat,
                {
                    "step": steps,
                    "at": round(now, 2),
                    "oom": stats["num_ooms"],
                    "reserved_mib": torch.cuda.memory_reserved() // 2**20,
                },
            )
            last = now

    register_optimizer_step_post_hook(progress)
    link = Link("main", sys.stdin.readline().strip())
    run(ENTRIES[index], root, OUT, link, STOP.exists, START + 34200)


def stage(task, root, link):
    total = 0
    for k, f in PLAN["inputs"].items():
        if f["task"] != task:
            continue
        file = root / f["path"]
        assert file.resolve().is_relative_to(root) and "test" not in f["path"].lower()
        file.parent.mkdir(exist_ok=True, parents=True)
        wire = hashlib.sha256()
        decoder = zlib.decompressobj()
        with file.open("xb") as stream:
            for pos in range(0, f["size"], 8 * 2**20):
                if STOP.exists():
                    return 0
                data = link.request(f"data/{k}/{pos}")
                assert len(data) == min(8 * 2**20, f["size"] - pos)
                wire.update(data)
                while data:
                    stream.write(decoder.decompress(data, 8 * 2**20))
                    data = decoder.unconsumed_tail
            stream.write(decoder.flush())
        assert decoder.eof and not decoder.unused_data
        assert wire.hexdigest() == f["sha"]
        with file.open("rb") as stream:
            raw = hashlib.sha256()
            for chunk in iter(lambda: stream.read(8 * 2**20), b""):
                raw.update(chunk)
            assert raw.hexdigest() == f["raw_sha"]
        total += f["size"]
    assert total > 0
    return total


def stats():
    line = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=8,
    ).strip()
    util, used, free = map(int, line.split(","))
    return {"util": util, "used_mib": used, "free_mib": free}


def supervise(root, link, pool):
    assert len(set(map(output_key, range(len(JOBS))))) == len(JOBS)
    tasks = list(dict.fromkeys(j["task"] for j in JOBS))
    pending = list(range(len(JOBS)))
    active = {}
    sent = set()
    done = []
    errored = []
    bad = []
    paused = []
    ready = set()
    last = 0
    assert shutil.disk_usage(root).free > 16 * 2**30
    downloads = {t: pool.submit(stage, t, root, link) for t in tasks}
    try:
        while True:
            elapsed = time.time() - START
            if elapsed >= 34200:
                STOP.touch()
            for task, future in downloads.items():
                if task not in ready and future.done():
                    n = future.result()
                    if n:
                        ready.add(task)
                        if link.event(phase="verified", task=task, bytes=n):
                            STOP.touch()
            for i, proc in list(active.items()):
                ret = proc.poll()
                key = output_key(i)
                if ret == 0:
                    meta = json.loads((OUT / (key + ".json")).read_bytes())
                    if "error" in meta:
                        # Deterministic OB1 candidate error (e.g. nonfinite gradient/loss):
                        # upload exact OB1 error JSON cleanly without crashing pod or peers.
                        name = key + ".json"
                        digest = link.put(OUT / name, name)
                        sent.add(name)
                        if notify(
                            link,
                            phase="returned_error",
                            file=name,
                            sha=digest,
                            error=meta["error"],
                        ):
                            STOP.touch()
                    else:
                        for suffix in (".pt", ".json"):
                            name = key + suffix
                            digest = link.put(OUT / name, name)
                            sent.add(name)
                            if notify(link, phase="returned", file=name, sha=digest):
                                STOP.touch()
                if ret is not None:
                    if ret == 0 and key + ".json" in sent:
                        meta = json.loads((OUT / (key + ".json")).read_bytes())
                        if "error" in meta:
                            errored.append(i)
                        else:
                            done.append(i)
                    elif ret == 75:
                        if time.time() - START >= 34200:
                            STOP.touch()
                        paused.append(i)
                    else:
                        bad.append(i)
                        if notify(
                            link,
                            phase="exit",
                            index=i,
                            code=ret,
                            tail=(OUT / f"job-{i}.log").read_text(errors="replace")[
                                -1400:
                            ],
                        ):
                            STOP.touch()
                    del active[i]
            # Avoid restarting a paused worker with less than one epoch budget left.
            defer = paused and not done and not errored and elapsed > 34200 - 6000
            if not active and (
                defer or not pending or STOP.exists() or elapsed >= 34000
            ):
                break
            elapsed = time.time() - START
            for i in list(pending):
                if defer or STOP.exists() or elapsed >= 34000:
                    break
                if JOBS[i]["task"] not in ready:
                    break
                if not admit(len(active), stats()["free_mib"]):
                    break
                with (OUT / f"job-{i}.log").open("xb") as log:
                    active[i] = subprocess.Popen(
                        [sys.executable, "-Bu", __file__, str(i), str(root)],
                        stdin=subprocess.PIPE,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                active[i].stdin.write((link.token + "\n").encode())
                active[i].stdin.close()
                pending.remove(i)
            if time.monotonic() - last >= (8 if elapsed < 500 else 30):
                progress = {}
                for i in active:
                    file = OUT / f"progress-{i}.json"
                    progress[i] = json.loads(file.read_bytes()) if file.exists() else {}
                logs = [p.read_text(errors="replace") for p in OUT.glob("job-*.log")]
                if notify(
                    link,
                    phase="heartbeat",
                    elapsed=round(elapsed),
                    progress=progress,
                    done=done,
                    errored=errored,
                    failed=bad,
                    pending=len(pending),
                    tracebacks=sum(b.count("Traceback") for b in logs),
                    oom_errors=sum(b.lower().count("out of memory") for b in logs),
                    **stats(),
                ):
                    STOP.touch()
                last = time.monotonic()
            time.sleep(1)
        summary = {
            "phase": "stopped" if STOP.exists() or paused else "complete",
            "done": done,
            "errored": errored,
            "failed": bad,
            "pending": pending + paused,
            "paused": paused,
            "returned": len(sent),
            "test_access": False,
        }
        (OUT / "summary.json").write_text(json.dumps(summary))
        link.event(**summary)
        return int(bool(bad or (pending and not (STOP.exists() or defer))))
    finally:
        if active or STOP.exists():
            STOP.touch()
        for p in active.values():
            try:
                p.wait(timeout=max(60, min(1200, START + 35850 - time.time())))
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(timeout=20)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        child(int(sys.argv[1]), Path(sys.argv[2]))
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        link = Link("main")
        assert not link.event(
            phase="start", start=START, test_access=False, jobs=len(JOBS), **stats()
        )
        with (
            tempfile.TemporaryDirectory(prefix="ob1-wave3-") as d,
            concurrent.futures.ThreadPoolExecutor(4) as pool,
        ):
            sys.exit(supervise(Path(d), link, pool))
