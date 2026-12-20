"""Per-GPU supervisors sharing a lease directory. Launch via generated scripts."""

import argparse
import contextlib
import fcntl
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

PACK = {"gh200": 4, "4090": 3, "mig": 2, "3080ti": 2}
CLUSTER = {"gh200": "hangang", "mig": "hangang", "4090": "qlab", "3080ti": "gunsoo"}
STALE = 45 * 60
stopping = False


def stop(*_):
    global stopping
    stopping = True


def result_path(base, job):
    return base / job["suite"] / job["task"] / (job["model"] + ".json")


@contextlib.contextmanager
def serialize(queue):
    # Serialize stale reclamation with release and heartbeat. O_EXCL still fences claims.
    with (queue / ".claims").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        yield


class Lease:
    def __init__(self, queue, job):
        self.job = job
        self.queue = queue
        self.path = queue / (
            "--".join(job[k] for k in ("suite", "task", "model")) + ".lock"
        )
        self.fd = None

    def acquire(self, output):
        with serialize(self.queue):
            if output.exists():
                return False
            if self.path.exists():
                if time.time() - self.path.stat().st_mtime < STALE:
                    return False
                self.path.unlink()
            try:
                self.fd = os.open(
                    self.path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600
                )
            except FileExistsError:
                return False
            os.write(self.fd, f"{socket.gethostname()} {os.getpid()}\n".encode())
            os.fsync(self.fd)
            return True

    def active(self):
        return self.path.exists() and os.path.samestat(
            os.fstat(self.fd), self.path.stat()
        )

    def heartbeat(self):
        with serialize(self.queue):
            if self.active():
                os.utime(self.fd)
                return True
            return False

    def release(self):
        with serialize(self.queue):
            if self.active():
                self.path.unlink()
            os.close(self.fd)


def child(args):
    if __package__:
        from .hpo import atomic, execute
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from overnight.hpo import atomic, execute
    job = json.loads(args.job)
    output = result_path(args.results, job)
    try:
        execute(job, args.root, output, compile_scan=not args.eager)
    except Exception:  # noqa: BLE001 - isolate bad datasets or incompatible kernels
        atomic(
            output, {"job": job, "status": "failed", "reason": traceback.format_exc()}
        )
        traceback.print_exc()
        return 1
    return 0


def environment(gpu, device):
    isa = f"{platform.machine()}-{gpu}"
    cache = Path(os.environ.get("TMPDIR", "/tmp")) / f"ob1-{os.getuid()}" / isa
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=device,
        NVIDIA_TF32_OVERRIDE="0",
        TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        TORCHINDUCTOR_COMPILE_THREADS="2",
    )


def available(root, job):
    suite, task = job["suite"], job["task"]
    if suite == "clinical_bio8":
        paths = {
            "PhysioNet2019": "irregular/sepsis",
            "PAMAP2": "irregular/PAMAP2",
            "MIT-BIH": "bio_phm/mitdb",
            "Sleep-EDF": "bio_phm/sleep",
            "CWRU": "bio_phm/CWRU",
        }
        if task in paths:
            return (root / paths[task]).is_dir()
        return any((root / p / task).is_dir() for p in ("extra", "extra_tsc", ""))
    if suite == "lra6":
        return (root / "lra/benchmarks").is_dir()
    alt = {
        "ucr128": "ucr",
        "uea30": "uea",
        "tser63": "tser",
        "multiverse_core35": "multiverse",
        "bakeoff_new30": "bakeoff2024_new30",
    }
    return any((root / p / task).is_dir() for p in (suite, alt.get(suite, suite)))


def terminate(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def supervise(args):
    args.queue.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    devices = os.environ.get(
        "CUDA_VISIBLE_DEVICES", ",".join(map(str, range(args.count)))
    ).split(",")[: args.count]
    if len(set(devices)) != args.count:
        raise ValueError("insufficient visible GPUs")
    jobs = [
        j
        for j in json.loads(args.manifest.read_text())
        if j["cluster"] == CLUSTER[args.gpu] and (not j["heavy"] or args.gpu != "mig")
    ]
    jobs = [j for j in jobs if available(args.root, j)]
    if args.lane == "small":
        jobs = [j for j in jobs if not j["heavy"]]
    elif args.lane == "heavy":
        jobs.sort(key=lambda j: not j["heavy"])
    slots = {dev: [] for dev in devices}
    failed = set()
    last = 0
    done = set()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while not stopping and time.time() < args.deadline:
            beat = time.monotonic() - last > 60
            if beat:
                last = time.monotonic()
            for dev, active in slots.items():
                for proc, lease in active.copy():
                    if proc.poll() is None and (not beat or lease.heartbeat()):
                        continue
                    terminate(proc)
                    lease.release()
                    active.remove((proc, lease))
                    if proc.returncode:
                        failed.add(lease.path)
                if active and active[0][1].job["heavy"]:
                    continue
                if len(active) >= PACK[args.gpu]:
                    continue
                for job in jobs:
                    if stopping or time.time() >= args.deadline:
                        break
                    lease = Lease(args.queue, job)
                    if lease.path in failed or lease.path in done:
                        continue
                    output = result_path(args.results, job)
                    if output.exists():
                        done.add(lease.path)
                        continue
                    with contextlib.suppress(FileNotFoundError):
                        if time.time() - lease.path.stat().st_mtime < STALE:
                            continue
                    # Drain smaller occupants before claiming the next exclusive task.
                    if active and job["heavy"]:
                        break
                    if not lease.acquire(output):
                        continue
                    try:
                        cmd = [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--job",
                            json.dumps(job),
                            "--root",
                            str(args.root),
                            "--results",
                            str(args.results),
                        ]
                        if args.eager:
                            cmd.append("--eager")
                        proc = subprocess.Popen(cmd, env=environment(args.gpu, dev))
                    except BaseException:
                        lease.release()
                        raise
                    active.append((proc, lease))
                    print(f"{dev} claimed {lease.path.stem}", flush=True)
                    if job["heavy"] or len(active) >= PACK[args.gpu]:
                        break
            if not any(slots.values()):
                break
            time.sleep(2)
    finally:
        for active in slots.values():
            for proc, lease in active:
                terminate(proc)
                lease.release()
    return int(bool(failed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).parent / "generated/wave_a_manifest.json",
    )
    p.add_argument("--queue", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path("results/overnight_v1"))
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--gpu", choices=PACK)
    p.add_argument("--lane", choices=("small", "heavy", "all"), default="all")
    p.add_argument("--deadline", type=float, default=float("inf"))
    p.add_argument("--eager", action="store_true")
    p.add_argument("--job", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.job:
        return child(args)
    if not args.gpu or not args.queue:
        p.error("--gpu and --queue are required")
    if args.gpu == "mig" and args.deadline == float("inf"):
        p.error("MIG requires --deadline")
    return supervise(args)


if __name__ == "__main__":
    raise SystemExit(main())
