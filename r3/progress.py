import random
import time
import torch
import numpy as np
from scripts.overnight.hpo import atomic, cpu_state


def log(*args):
    print(time.strftime("%F %T"), *args, flush=True)


class Pause(BaseException):
    """Successful deadline checkpoint, outside all HPO retry handlers."""


class Progress:
    def __init__(self, path, spec, device, deadline, every=600):
        self.path, self.spec = path, spec
        self.cuda = device.type == "cuda"
        # cuDNN GRU has private dropout state. Only restart it at a seeded epoch.
        self.partial = not (self.cuda and spec["job"]["model"] == "GRU")
        self.deadline, self.every = deadline, every
        self.last = time.time()
        self.beat = self.count = 0
        self.fallback = self.mid = None
        if path.exists():
            self.mid = torch.load(path, weights_only=True, map_location="cpu")
            assert self.mid["spec"] == spec
            self.fallback = self.mid["fallback"]
            log("resume", path.name, self.mid["epoch"], self.mid["offset"])

    def first_batch(self, scan):
        return self.mid["batch"] if self.mid and self.mid["scan"] == scan else 64

    def begin(self, batch, scan):
        mid, self.mid = self.mid, None
        if mid:
            assert mid["batch"] == batch and mid["scan"] == scan
            self.restore_rng(mid)
        return mid

    def restore_rng(self, state):
        random.setstate(state["python"])
        kind, vals, *rest = state["numpy"]
        np.random.set_state((kind, np.array(vals, dtype=np.uint32), *rest))
        torch.set_rng_state(state["cpu"])
        if self.cuda:
            torch.cuda.set_rng_state(state["cuda"])

    def save(self, model, opt, best, epoch, batch, scan, offset=0, **more):
        kind, vals, *rest = np.random.get_state()
        state = dict(
            spec=self.spec,
            batch=batch,
            scan=scan,
            fallback=self.fallback,
            epoch=epoch,
            offset=offset,
            model=cpu_state(model.state_dict()),
            opt=cpu_state(opt.state_dict()),
            best=best,
            python=random.getstate(),
            numpy=(kind, vals.tolist(), *rest),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if self.cuda else None,
            **more,
        )
        atomic(self.path, state, True)
        self.last = time.time()
        log("checkpoint", epoch, offset, "batch", batch)

    def start_epoch(self):
        self.started = time.time()

    def step(self, model, opt, best, epoch, offset, n, loss, bad, limit, batch, scan):
        now = time.time()
        self.count += 1
        if self.count in (1, 5, 20, 100) or now - self.beat >= 30:
            log(
                "steps",
                self.count,
                "epoch",
                epoch,
                "/",
                limit,
                "rows",
                offset,
                "/",
                n,
                "batch",
                batch,
                "peak_MiB",
                torch.cuda.max_memory_reserved() // 2**20 if self.cuda else 0,
                "allocator_ooms",
                torch.cuda.memory_stats().get("num_ooms", 0) if self.cuda else 0,
            )
            self.beat = now
        if (
            self.partial
            and offset < n
            and (now >= self.deadline or now - self.last >= self.every)
        ):
            self.save(
                model,
                opt,
                best,
                epoch - 1,
                batch,
                scan,
                offset,
                total_loss=loss.detach().cpu(),
                bad_grad=bad.detach().cpu(),
            )
            if self.last >= self.deadline:
                raise Pause

    def end_epoch(self, model, opt, best, epoch, batch, scan):
        self.save(model, opt, best, epoch, batch, scan)
        # Validation can be slow too. Avoid starting a GRU epoch that cannot fit.
        reserve = 0 if self.partial else (self.last - self.started) * 1.2
        if self.last + reserve >= self.deadline:
            raise Pause
