"""Single-writer OB1 heavy-trial journal. Only the pod deserializes tensors."""

import io
import json
import os
import tempfile
import time
from pathlib import Path

import torch

from link import NETWORK_ERRORS, notify, sha
from overnight import hpo


def key(job):
    return "--".join(job[k] for k in ("suite", "task", "model"))


def fetch(link, name):
    meta = json.loads(link.request("resume/" + name + "/meta.json"))
    if meta is None:
        return None
    data = link.request("resume/" + name + "/state.pt")
    assert len(data) == meta["size"] and sha(data) == meta["sha256"]
    return data


def push(link, name, data):
    assert link.request("resume/" + name + "/state.pt", data).decode() == sha(data)


def transfer_test(link, out, job):
    data = (out / (key(job).replace("--", "/") + ".23.pt")).read_bytes()
    assert fetch(link, key(job)) is None
    push(link, key(job), data)
    assert fetch(link, key(job)) == data


def restore_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


class Journal:
    def __init__(self, link, path, plan, job, stop):
        self.link, self.stop, self.name = link, stop, key(job)
        self.path = Path(path).with_suffix(".resume.pt")
        self.started = time.monotonic()
        self.due_at = self.started + 45
        self.cursor = 0
        inputs = sorted(
            (v["path"], v["raw_sha"])
            for v in plan["inputs"].values()
            if v["task"] == job["task"]
        )
        identity = (1, job, inputs, str(torch.__version__))
        b = fetch(link, self.name)
        if b is None:
            self.state = {
                "identity": identity,
                "completed": [],
                "current": None,
                "seconds": 0.0,
            }
        else:
            self.state = torch.load(
                io.BytesIO(b), map_location="cpu", weights_only=True
            )
            assert self.state["identity"] == identity
            restore_file(self.path, b)
        self.previous_seconds = self.state["seconds"]

    def due(self):
        return time.monotonic() >= self.due_at or self.stop()

    def snapshot(self, **partial):
        self.state["current"] = {"signature": self.signature, "partial": partial}
        self.commit("step", partial["epoch"], partial["offset"])

    def commit(self, phase, epoch, offset):
        self.state["seconds"] = self.previous_seconds + time.monotonic() - self.started
        hpo.atomic(self.path, self.state, True)
        b = self.path.read_bytes()
        try:
            push(self.link, self.name, b)
        except NETWORK_ERRORS as exc:
            if self.stop() or len(self.state["completed"]) == 9:
                raise
            # Local state is already durable. Retry with fresh progress at the
            # next interval or earlier candidate boundary.
            print(
                f"WARNING {self.name} snapshot deferred ({type(exc).__name__})",
                flush=True,
            )
            self.due_at = time.monotonic() + 60
            return
        requested = notify(
            self.link,
            phase="checkpoint",
            job=self.name,
            kind=phase,
            completed=len(self.state["completed"]),
            epoch=epoch,
            offset=offset,
            sha256=sha(b),
            size=len(b),
        )
        self.due_at = time.monotonic() + 870
        if requested or self.stop():
            raise SystemExit(75)

    def __call__(
        self,
        job,
        split,
        cfg,
        seed,
        limit,
        max_epochs,
        heavy,
        *,
        resume=None,
        save=None,
        compile_scan=True,
    ):
        assert heavy and resume is None and len(split.data.y) > 150
        assert (save is None and seed == 7 and limit == max_epochs) or (
            save is not None and seed in (23, 31, 43)
        )
        self.signature = (cfg, seed, limit, max_epochs, compile_scan)
        completed = self.state["completed"]
        i = self.cursor
        self.cursor += 1
        if i < len(completed):
            old = completed[i]
            assert old["signature"] == self.signature
            if "error" in old:
                raise FloatingPointError(old["error"])
            if save:
                restore_file(save, old["artifact"])
            return old["record"], None
        current = self.state["current"]
        if current:
            assert current["signature"] == self.signature
        self.partial = current["partial"] if current else None
        self.initial = self.partial["batch"] if self.partial else 64
        self.fallback = self.partial["fallback"] if self.partial else None
        try:
            result, _ = hpo.run_trial(
                job,
                split,
                cfg,
                seed,
                limit,
                max_epochs,
                heavy,
                save=save,
                checkpoint=self,
                compile_scan=compile_scan and not self.fallback,
            )
        except (FloatingPointError, torch.cuda.OutOfMemoryError) as exc:
            if not save:
                completed.append({"signature": self.signature, "error": str(exc)})
                self.state["current"] = None
                self.commit("candidate_error", 0, 0)
            raise
        if self.fallback:
            result["compile_fallback"] = self.fallback
        completed.append(
            {
                "signature": self.signature,
                "record": result,
                "artifact": save.read_bytes() if save else None,
            }
        )
        self.state["current"] = None
        self.commit("refit" if save else "candidate", result["epoch"], 0)
        return result, None
