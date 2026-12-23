import fcntl
import json
import os
import sys
import time
from pathlib import Path
import plan as p
from plan import h, torch
from progress import Progress, Pause, log
from trial import run_trial


def load_data(j):
    # Cache only the development object returned by the canonical loader.
    # The per-node cache is private to this allocation and lives in tmpfs.
    if j["suite"] != "clinical_bio8" and j["task"] != "Retrieval":
        return h.load(p.DATA, j["suite"], j["task"])
    cache = Path(os.environ["OB1_NODE"]) / (j["task"] + ".pt")
    with cache.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache.exists():
            data = h.load(p.DATA, j["suite"], j["task"])
            h.atomic(cache, data, True)
            return data
    return torch.load(cache, map_location="cpu", weights_only=False)


def train(spec, directory, out, device, deadline, data=None, every=600):
    j, name, final = spec["job"], spec["name"], spec["final"]
    start = time.time()
    if data is None:
        data = load_data(j)
    heavy, epochs, seeds = p.profile(j, data)
    meta = dict(
        n=len(data.y),
        data=data.config(),
        torch_version=str(torch.__version__),
        profile="heavy" if heavy else "standard",
    )
    row = dict(spec=spec, start=start, meta=meta)
    seed, limit = spec["seed"], spec["limit"]
    split = h.Prepared(data, None if final else seed, device)
    assert (len(split.val) == 0) == final
    assert spec["cfg"] in p.candidates(j["model"], heavy)
    prior = None
    if spec["previous"]:
        prev = directory / spec["previous"]
        prev_meta = p.read_record(prev.with_suffix(".json"))
        assert p.sha(prev.with_suffix(".pt")) == prev_meta["sha256"]
        prior = torch.load(
            prev.with_suffix(".pt"), weights_only=True, map_location="cpu"
        )
        assert prior["epoch"] == prev_meta["record"]["epoch"] < limit
    mid = directory / (name + ".mid.pt")
    progress = Progress(mid, spec, device, deadline, every)
    save = out.with_suffix(f".{seed}.pt") if final else None
    log(
        "train",
        p.key(j),
        name,
        meta,
        "train/val",
        len(split.train),
        len(split.val),
        "scan",
        p.scan(j),
        "seed",
        seed,
        "limit",
        limit,
    )
    try:
        rec, state = run_trial(
            j,
            split,
            spec["cfg"],
            seed,
            limit,
            limit if final else epochs,
            heavy,
            resume=prior,
            save=save,
            compile_scan=p.scan(j),
            progress=progress,
        )
    except (FloatingPointError, torch.cuda.OutOfMemoryError) as e:
        if final:
            raise
        log("candidate error", str(e))
        row["error"] = str(e)
    else:
        row["record"] = rec
        if final:
            assert seed in seeds
            row["sha256"] = p.verify_pt(save, j, rec)
        else:
            path = directory / (name + ".pt")
            h.atomic(path, state, True)
            row["sha256"] = p.sha(path)
    row["end"] = time.time()
    h.atomic(directory / (name + ".json"), row)
    mid.unlink(missing_ok=True)
    log("complete", name, "steps", progress.count, "elapsed", round(row["end"] - start))
    return row


if __name__ == "__main__":
    assert os.environ["test_access"] == "false"
    assert (
        os.environ["NVIDIA_TF32_OVERRIDE"]
        == os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"]
        == "0"
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1 and "GH200" in torch.cuda.get_device_name()
    spec = json.loads(sys.argv[1])
    j = spec["job"]
    assert j in p.jobs()
    try:
        train(
            spec,
            p.SHARDS / p.key(j),
            p.output(j),
            torch.device("cuda"),
            float(sys.argv[2]),
        )
    except Pause:
        log("deadline checkpointed")
        raise SystemExit(75)
    finally:
        log("allocator_ooms", torch.cuda.memory_stats().get("num_ooms", 0))
