"""Split-isolated HPO and full development refits. TEST is never materialized."""

import gc
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import CLINICAL, SYMBOLIC, InvalidSplit, Prepared, load
from .models import WAVE2_MODELS, build_model

SPLITS = (7, 11, 19)
SEEDS = (23, 31, 43, 47, 59)
RUNG = ((15, 6), (40, 3), (100, 3))
EXTRA = {
    "ALPHABET1": {"M": (8, 16, 32)},
    "S4D": {"d_state": (16, 32, 64)},
    "S5": {"d_state": (16, 32, 64)},
    "Mamba2": {"d_state": (16, 32), "expand": (1, 2)},
    "Mamba3": {"d_state": (16, 32), "mimo_rank": (1, 2)},
    "GDN": {"expand": (1, 2)},
    "GDN2": {"expand": (1, 2)},
    "ModernTCN": {"kernel_size": (15, 31, 51)},
    "PatchTST": {"patch_len": (8, 16, 32)},
    "TimesNet": {"top_k": (2, 3, 5)},
    "LRU": {"d_state": (16, 32, 64), "radius": (0.99, 0.999)},
    "Mamba": {"d_state": (16, 32), "conv": (3, 4)},
    "CNN1D": {"kernel_size": (3, 7, 15), "dilation": (1, 2)},
    "TCN": {"kernel_size": (3, 5), "base": (2, 3)},
    "iTransformer": {"heads": (2, 4, 8), "ffn_mult": (2, 4)},
    "LSTM": {"readout": ("mean", "terminal"), "forget_bias": (0, 1)},
}


def atomic(path, content, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            if binary:
                torch.save(content, f)
            else:
                f.write(json.dumps(content, allow_nan=False, indent=2).encode())
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def configs(name, heavy, *, small=False, stream=False):
    axes = EXTRA.get(name, {})
    if name == "ALPHABET1" and not small:
        axes = {"M": (8, 16)}
    points = torch.quasirandom.SobolEngine(6 + len(axes), scramble=True, seed=7).draw(
        4096 if stream else (3 if heavy else 16)
    )
    # Preserve the original 3 points at each heavy width. Only advance if a
    # capacity reduction produces a duplicate or a proposal is infeasible.
    for start in range(0, len(points), 3 if heavy else len(points)):
        for width in (32, 64) if heavy else (None,):
            for row in (points[start : start + 3] if heavy else points).tolist():

                def pick(i, choices, row=row):
                    return choices[int(row[i] * len(choices))]

                yield dict(
                    d_model=width
                    or pick(
                        0, [32, 64, 96, 128] if name in WAVE2_MODELS else [32, 64, 128]
                    ),
                    depth=pick(1, [2, 3, 4]),
                    lr=3e-4 * (1e-2 / 3e-4) ** row[2],
                    weight_decay=pick(3, [0.0, 1e-4, 1e-3]),
                    dropout=pick(4, [0.0, 0.1, 0.25]),
                    grad_clip=pick(5, [0.5, 1.0, 2.0]),
                    **{k: pick(6 + i, v) for i, (k, v) in enumerate(axes.items())},
                )


def wave2_candidates(name, data, heavy, log):
    """Apply both caps before any scores, with a fixed distinct candidate quota."""
    from .wave2 import Wave2Model

    base = data.config()
    if name == "iTransformer" and (base["channels"] < 2 or base["vocab"]):
        raise InvalidSplit("iTransformer requires physical C >= 2 numeric variables")
    candidates = []
    for index, cfg in enumerate(configs(name, heavy, stream=True)):
        proposed = cfg["d_model"]
        for width in (128, 96, 64, 32):
            if width > proposed:
                continue
            cfg["d_model"] = width
            arch = {
                k: v
                for k, v in cfg.items()
                if k not in ("lr", "weight_decay", "grad_clip")
            }
            with torch.device("meta"):
                counts = Wave2Model(name, **base, **arch).parameter_counts()
            if counts["backbone"] <= 524288 and counts["total"] <= 2097152:
                if cfg not in candidates:
                    candidates.append(cfg)
                else:
                    log.append({"raw_index": index, "rejected": "duplicate"})
                break
        else:
            log.append({"raw_index": index, "rejected": "capacity"})
            continue
        if proposed != width:
            log.append(
                {
                    "raw_index": index,
                    "proposed_width": proposed,
                    "effective_width": width,
                }
            )
        if len(candidates) == (6 if heavy else 16):
            return candidates
    raise InvalidSplit("insufficient feasible distinct candidates")


def profile(job, data):
    name = job["task"]
    n = len(data.y)
    heavy = (
        name in CLINICAL[:5]
        or job["suite"] in ("lra6", "monster")
        or n * data.x.shape[1] > 20_000_000
    )
    if n <= 150 and job["model"] in WAVE2_MODELS:
        heavy = False
    epochs = (
        25
        if name in ("Path-X", "Sleep-EDF") or job["suite"] == "monster"
        else 40
        if heavy
        else 100
    )
    if n <= 150 and not heavy:
        steps_est = math.ceil((0.8 * n) / min(64, max(8, int(0.8 * n) // 8)))
        epochs = min(250, max(100, math.ceil(1000 / max(1, steps_est))))
    seeds = SEEDS[
        : 5 if job["core"] and (not heavy or job["model"] == "MultiRocket") else 3
    ]
    if job["model"] != "MultiRocket" and (
        name == "Path-X" or (job["suite"] == "monster" and n > 100_000)
    ):
        seeds = SEEDS[:1]
    return heavy, epochs, seeds


def loss_fn(kind, out, y):
    if kind == "classification":
        return F.cross_entropy(out, y.long())
    if kind == "regression":
        return F.mse_loss(out, y)
    return F.binary_cross_entropy_with_logits(out, y)


def metrics(kind, out, y):
    if not torch.isfinite(out).all():
        raise FloatingPointError("nonfinite predictions")
    loss = loss_fn(kind, out, y).item()
    if not math.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    if kind == "regression":
        err = out - y
        scores = {
            "rmse": math.sqrt(loss),
            "mae": err.abs().mean().item(),
            "r2": 1 - loss / max(y.var(unbiased=False).item(), 1e-12),
        }
        metric = -scores["rmse"]
    elif kind == "classification":
        n = out.shape[-1]
        cm = (
            torch.bincount(y * n + out.argmax(-1), minlength=n * n)
            .reshape(n, n)
            .double()
        )
        actual, pred = cm.sum(1), cm.sum(0)
        recall = cm.diagonal() / actual.clamp_min(1)
        f1 = 2 * cm.diagonal() / (actual + pred).clamp_min(1)
        scores = {
            "acc": (cm.diagonal().sum() / cm.sum()).item(),
            "bal_acc": recall[actual > 0].mean().item(),
            "macro_f1": f1[actual + pred > 0].mean().item(),
        }
        metric = scores["bal_acc"]
    else:
        # Group equal scores before integrating the empirical ROC and PR curves.
        auroc, auprc = [], []
        for score, label in zip(out.T, y.T, strict=True):
            values, order = score.sort(descending=True)
            positives = label[order].double().cumsum(0)
            ends = F.pad(values[:-1] != values[1:], (0, 1), value=True)
            tp = positives[ends]
            fp = torch.arange(1, len(label) + 1, device=out.device)[ends] - tp
            if tp[-1] == 0 or fp[-1] == 0:
                continue
            recall = tp / tp[-1]
            auprc.append(
                (recall.diff(prepend=recall.new_zeros(1)) * tp / (tp + fp)).sum().item()
            )
            auroc.append(
                torch.trapezoid(
                    F.pad(recall, (1, 0)), F.pad(fp / fp[-1], (1, 0))
                ).item()
            )
        if not auroc:
            raise InvalidSplit("validation lacks a positive or negative class")
        scores = {"auroc": statistics.mean(auroc), "auprc": statistics.mean(auprc)}
        metric = scores["auroc"]
    return dict(metric=metric, loss=loss, **scores)


def rank(r):
    return r["metric"], -r["loss"]


def score(results):
    vals = [r["metric"] for r in results]
    return statistics.mean(vals) - 0.1 * statistics.pstdev(vals), -statistics.mean(
        r["loss"] for r in results
    )


def rate(step, total):
    warm = max(1, math.ceil(0.05 * total))
    if step <= warm:
        return step / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))


def retry(call, initial=64):
    for batch in (64, 32, 16, 8, 4):
        if batch > initial:
            continue
        try:
            return call(batch)
        except torch.cuda.OutOfMemoryError:
            if batch == 4:
                raise
        gc.collect()
        torch.cuda.empty_cache()


def cpu_state(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: cpu_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_state(v) for v in obj]
    return obj


def _packing(lengths, ids, width, cap, device, effective=None):
    """Stage all packed-LSTM permutations at once, retaining CPU batch sizes."""
    lengths = torch.as_tensor(lengths[ids], dtype=torch.long).clamp_max_(cap)
    effective = effective or width
    # A small-N effective batch may not be divisible by the retry microbatch.
    starts = [
        i + j
        for i in range(0, len(ids), effective)
        for j in range(0, min(effective, len(ids) - i), width)
    ]
    widths = [
        end - start for start, end in zip(starts, starts[1:] + [len(ids)], strict=True)
    ]
    parts = [part.sort(descending=True) for part in lengths.split(widths)]
    indices = torch.cat([p.indices for p in parts])
    inverse = torch.cat([p.indices.argsort() for p in parts])
    order, undo = torch.stack((indices, inverse)).to(device)
    return {
        start: (part.values, perm, inv)
        for start, part, perm, inv in zip(
            starts, parts, order.split(widths), undo.split(widths), strict=True
        )
    }


def _compile_wave2(name, cfg, steps, device):
    # Restrict CUDA graph capture to the GH200 paths that passed training parity.
    # Cold capture includes both the regular and short final batch. Validation
    # stays eager, and each successive-halving rung pays its own capture cost.
    thresholds = {"CNN1D": 1000, "TCN": 800, "iTransformer": 1000}
    return (
        device.type == "cuda"
        and name in thresholds
        and steps >= thresholds[name]
        and cfg["length"] <= 256
        and cfg.get("dropout", 0) in (0.0, 0.1, 0.25)
        and not cfg.get("paired")
        and not cfg.get("vocab")
        and torch.__version__.startswith("2.10.")
        and "GH200" in torch.cuda.get_device_name(device)
    )


def run_trial(
    job,
    split,
    cfg,
    seed,
    limit,
    max_epochs,
    heavy,
    *,
    resume=None,
    checkpoint=None,
    save=None,
    compile_scan=True,
):
    """Resume survivors with the original full schedule. OOM retries replay from rung start."""
    device, data = split.device, split.data
    cuda = device.type == "cuda"
    final = not len(split.val)
    # A validation split can contain <=150 rows even for a larger dataset.
    small = len(data.y) <= 150
    eff_batch = min(64, max(8, len(split.train) // 8)) if small else 64
    steps = math.ceil(len(split.train) / eff_batch)
    patience_start = 8 if heavy else max(25, round(0.25 * max_epochs))
    config = {
        **data.config(),
        **{
            k: v for k, v in cfg.items() if k not in ("lr", "weight_decay", "grad_clip")
        },
    }
    wave2 = job["model"] in WAVE2_MODELS
    if job["model"] == "iTransformer":
        config["length"] = int(data.lengths[split.train].max())

    def batches(order, width, cap, effective=None):
        ids = split.indices(order)
        plans = {}
        if job["model"] == "LSTM" and cuda:
            for key, lengths in (
                ("packing", data.lengths),
                ("pair_packing", data.pair_lengths),
            ):
                if lengths is not None:
                    plans[key] = _packing(lengths, order, width, cap, device, effective)
        return ids, plans

    def get_batch(ids, plans, index):
        args, y = split.batch(ids)
        if wave2 and data.channel_lengths is not None:
            ends = (
                split.channel_ends.index_select(0, ids)
                if split.channel_ends is not None
                else torch.as_tensor(data.channel_lengths[ids], device=device)
            )
            args["extent"] = (
                torch.arange(args["x"].size(1), device=device)[None, :, None]
                < ends[:, None]
            )
        for key, plan in plans.items():
            args[key] = plan[index]
        return args, y

    compiled = (
        wave2
        and compile_scan
        and not small
        and _compile_wave2(
            job["model"],
            config,
            (limit - (resume["epoch"] if resume else 0)) * steps,
            device,
        )
    )

    def attempt(batch):
        torch.manual_seed(seed)
        model = build_model(
            job["model"], **config, official=cuda, compile_scan=cuda and compile_scan
        ).to(device)
        if wave2:
            counts = model.parameter_counts()
            if counts["backbone"] > 524288 or counts["total"] > 2097152:
                raise InvalidSplit("Wave 2 parameter cap exceeded")
        regular, physical = [], []
        for key, p in model.named_parameters():
            if wave2:
                (physical if p.ndim < 2 or "A_log" in key else regular).append(p)
                continue
            (
                physical
                if any(
                    s in key
                    for s in (
                        "decay",
                        "frequency",
                        "log_dt",
                        "A_log",
                        "dt_bias",
                        "raw_",
                    )
                )
                or getattr(p, "_no_weight_decay", False)
                else regular
            ).append(p)
        opt = torch.optim.AdamW(
            [
                {"params": regular, "weight_decay": cfg["weight_decay"]},
                {"params": physical, "weight_decay": 0.0},
            ],
            lr=cfg["lr"],
            fused=cuda,
        )
        best = None
        start = 0
        partial = checkpoint.partial if checkpoint else None
        if partial and partial["batch"] != batch:
            # A smaller batch is an OB1 OOM retry from the trial's beginning.
            assert batch < partial["batch"]
            partial = None
        if partial:
            model.load_state_dict(partial["model"], strict=True)
            opt.load_state_dict(cpu_state(partial["opt"]))
            best = partial["best"]
            start = partial["epoch"] - 1
        if resume:
            model.load_state_dict(resume["model"])
            # CPU optimizer states can alias their input. Keep the rung reusable
            # after a partially completed compiled attempt.
            opt.load_state_dict(
                cpu_state(resume["opt"]) if compiled or not cuda else resume["opt"]
            )
            best = resume["best"]
            start = resume["epoch"]
        mean, std = 0.0, 1.0
        if data.kind == "regression":
            labels = data.y[split.train].astype(np.float64)
            mean, std = float(labels.mean()), float(labels.std()) or 1.0
        micro_batch = min(eff_batch, batch)
        # Keep ownership of parameters, optimizer and state_dict on the eager module.
        train_model = (
            torch.compile(model, backend="cudagraphs", dynamic=False)
            if compiled
            else model
        )
        cap = getattr(model, "cap", None)
        val_ids, val_plans = batches(split.val, batch, cap) if not final else (None, {})
        if not final:
            val_y = (
                split.cache[1].index_select(0, val_ids)
                if split.cache is not None
                else torch.as_tensor(data.y[split.val], device=device)
            )
        stopped = False
        for epoch in range(start + 1, limit + 1):
            torch.manual_seed(1000 * seed + epoch)
            model.train()
            order = np.random.default_rng(1000 * seed + epoch).permutation(split.train)
            order, plans = batches(order, micro_batch, cap, eff_batch)
            total_loss = torch.zeros((), device=device)
            bad_grad = torch.zeros((), dtype=torch.bool, device=device)
            offset = 0
            if partial and epoch == partial["epoch"]:
                offset = partial["offset"]
                total_loss.copy_(partial["loss"])
                bad_grad.copy_(partial["bad"])
                torch.set_rng_state(partial["rng"])
                if cuda:
                    torch.cuda.set_rng_state(partial["gpu_rng"], device)
            for i in range(offset, len(order), eff_batch):
                ids = order[i : i + eff_batch]
                opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:
                    group["lr"] = cfg["lr"] * rate(
                        (epoch - 1) * steps + i // eff_batch + 1, max_epochs * steps
                    )
                for j in range(0, len(ids), micro_batch):
                    args, y = get_batch(ids[j : j + micro_batch], plans, i + j)
                    if compiled:
                        torch.compiler.cudagraph_mark_step_begin()
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=cuda
                    ):
                        out = train_model(**args)
                    loss = loss_fn(
                        data.kind,
                        out.float(),
                        (y - mean) / std if data.kind == "regression" else y,
                    )
                    (loss * (len(y) / len(ids))).backward()
                    total_loss += loss.detach() * len(y)
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg["grad_clip"]
                )
                bad_grad |= ~torch.isfinite(norm)
                opt.step()
                if hasattr(model, "post_optimizer_step"):
                    model.post_optimizer_step()
                if checkpoint and checkpoint.due():
                    checkpoint.snapshot(
                        model=cpu_state(model.state_dict()),
                        opt=cpu_state(opt.state_dict()),
                        best=best,
                        epoch=epoch,
                        batch=batch,
                        offset=i + eff_batch,
                        loss=cpu_state(total_loss),
                        bad=cpu_state(bad_grad),
                        rng=torch.get_rng_state(),
                        gpu_rng=torch.cuda.get_rng_state(device) if cuda else None,
                        fallback=getattr(checkpoint, "fallback", None),
                    )
            if bool(bad_grad | ~torch.isfinite(total_loss)):
                raise FloatingPointError("nonfinite gradient/loss")
            if final:
                continue
            model.eval()
            with torch.no_grad():
                preds = []
                for i in range(0, len(split.val), batch):
                    args, _ = get_batch(val_ids[i : i + batch], val_plans, i)
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=cuda
                    ):
                        preds.append(model(**args).float() * std + mean)
                val = metrics(
                    data.kind,
                    torch.cat(preds),
                    val_y,
                )
            if best is None or rank(val) > rank(best):
                best = dict(val, best_epoch=epoch)
            if epoch >= patience_start and epoch - best["best_epoch"] >= (
                8 if heavy else 12
            ):
                stopped = True
                break
        backend = (
            "native"
            if job["model"] == "Mamba2" and model.encoder.layers[0].official is not None
            else "torch"
        )
        record = {
            "seed": seed,
            "epoch": epoch,
            "batch": batch,
            "config": config,
            "backend": backend,
            "patch_stride": getattr(getattr(model, "encoder", None), "stride", 1),
            "train_loss": total_loss.item() / len(split.train),
            "stopped": stopped,
        }
        if wave2:
            record["compiled"] = compiled
            record["parameters"] = counts
            if job["model"] == "Mamba" and model.layers[0].official is not None:
                record["backend"] = "native"
            if model.cap:
                record["original_length"] = int(data.lengths[split.train].max())
                record["effective_length"] = min(model.cap, record["original_length"])
        if small:
            record.update(eff_batch=eff_batch, optimizer_steps=epoch * steps)
        if final:
            if save:
                atomic(
                    save,
                    {
                        "record": record,
                        "weights": cpu_state(model.state_dict()),
                        "mean": torch.as_tensor(split.mean),
                        "scale": torch.as_tensor(split.scale),
                        "target_mean": mean,
                        "target_std": std,
                        "labels": data.labels,
                    },
                    True,
                )
            return record, None
        state = None
        if not stopped and epoch < max_epochs:
            state = {
                "model": cpu_state(model.state_dict()),
                "opt": cpu_state(opt.state_dict()),
                "best": best,
                "epoch": epoch,
            }
        return {**record, **best}, state

    try:
        # Replay a failed capture eagerly at the original physical batch size
        # before the normal OOM retries can reduce it.
        if compiled:
            try:
                return attempt(64)
            finally:
                torch.compiler.reset()
        return retry(attempt, checkpoint.initial if checkpoint else 64)
    except Exception as exc:
        # Compilers can reject a legal stride or dynamic last batch on one ISA.
        # Rebuild eagerly from the same seed/rung without dropping a candidate.
        compiler_error = compiled or (
            compile_scan
            and cuda
            and type(exc).__module__.startswith(("torch._inductor", "torch._dynamo"))
        )
        if not compiler_error or isinstance(exc, FloatingPointError):
            raise
        reason = f"{type(exc).__name__}: {str(exc)[:256]}"
    compile_scan = compiled = False
    gc.collect()
    torch.cuda.empty_cache()
    if checkpoint:
        checkpoint.fallback = reason
    result, state = retry(attempt)
    result["compile_fallback"] = reason
    return result, state


def select(job, data, device, heavy, epochs, log, compile_scan, trial=run_trial):
    small = len(data.y) <= 150
    wave2 = job["model"] in WAVE2_MODELS
    candidates = (
        wave2_candidates(job["model"], data, heavy, log)
        if wave2
        else list(configs(job["model"], heavy, small=small))
    )
    if job["task"] == "Fungi":
        if wave2:
            # Singleton classes have no validation split. Use the first legal
            # point for the entire small-N budget (OB1 §2.2).
            return candidates[0], epochs
        return {
            "d_model": 64,
            "depth": 2,
            "lr": 0.003,
            "weight_decay": 0.0001,
            "grad_clip": 1.0,
            "dropout": 0.1,
        }, 100
    survivors = list(range(len(candidates)))
    states = {}
    records = {}

    def evaluate(i, seed, limit, split, previous=None):
        try:
            result, state = trial(
                job,
                split,
                candidates[i],
                seed,
                limit,
                epochs,
                heavy,
                resume=previous,
                compile_scan=compile_scan,
            )
        except (FloatingPointError, torch.cuda.OutOfMemoryError) as exc:
            log.append({"trial": i, "seed": seed, "error": str(exc)})
            return None, None
        log.append(dict(trial=i, params=candidates[i], rung=limit, **result))
        return result, state

    split = Prepared(data, 7, device)
    rungs = ((epochs, 1),) if heavy else RUNG
    if epochs > 100:
        rungs = (
            (max(15, round(0.20 * epochs)), 6),
            (max(40, round(0.50 * epochs)), 3),
            (epochs, 3),
        )
    for limit, keep in rungs:
        for i in survivors:
            if i in records and records[i][0]["stopped"]:
                continue
            r, state = evaluate(i, 7, limit, split, states.pop(i, None))
            if r:
                records[i] = [r]
            else:
                records.pop(i, None)
            if state:
                states[i] = state
        survivors = sorted(
            (i for i in survivors if i in records),
            key=lambda i: rank(records[i][0]),
            reverse=True,
        )[:keep]
        states = {i: states[i] for i in survivors if i in states}
        if not survivors:
            raise FloatingPointError("all trials failed")
    del split, states
    if not heavy:
        for seed in SPLITS[1:]:
            split = Prepared(data, seed, device)
            for i in survivors:
                r, _ = evaluate(i, seed, epochs, split)
                if r:
                    records[i].append(r)
            del split
        survivors = [i for i in survivors if len(records[i]) == 3]
        if not survivors:
            raise FloatingPointError("all confirmation trials failed")
    winner = max(survivors, key=lambda i: score(records[i]))
    length = round(statistics.median(r["best_epoch"] for r in records[winner]))
    return candidates[winner], length if heavy else max(40 if small else 20, length)


@torch.no_grad()
def rocket(job, data, device, seeds, log, output):
    if job["task"] in SYMBOLIC:
        raise InvalidSplit("symbolic tokens")
    alphas = np.logspace(-3, 3, 10).tolist()

    def fit(split, seed, choices, batch, save=None):
        torch.manual_seed(seed)
        m = build_model("MultiRocket", **data.config()).to(device)
        order = np.random.default_rng(seed).permutation(split.train)
        args, _ = split.batch(order[: min(8, batch)])
        m.features(**args, fit=True)

        def features(ids):
            for i in range(0, len(ids), batch):
                args, y = split.batch(ids[i : i + batch])
                target = (
                    F.one_hot(y.long(), num_classes=data.outputs)
                    if data.kind == "classification"
                    else y
                )
                yield m.features(**args).double(), target.double()

        width = m.encoder.width
        dual = len(order) < width
        if dual:
            train, target = zip(*features(order), strict=True)
            x, y = torch.cat(train), torch.cat(target)
            mean = x.mean(0)
            scale = x.std(0, unbiased=False)
            scale = torch.where(scale > 0, scale, 1.0)
            z = (x - mean) / scale
            center = y.mean(0)
            gram = z @ z.T
            rhs = y - center
        else:
            # Stream sufficient statistics for large tasks instead of retaining N x D.
            gram = torch.zeros(width, width, dtype=torch.double, device=device)
            rhs = gram.new_zeros(width, data.outputs)
            sx, sy = gram.new_zeros(width), gram.new_zeros(data.outputs)
            for x, y in features(order):
                gram.addmm_(x.T, x)
                rhs.addmm_(x.T, y)
                sx += x.sum(0)
                sy += y.sum(0)
            mean, center = sx / len(order), sy / len(order)
            gram -= sx[:, None] * mean
            scale = (gram.diagonal() / len(order)).clamp_min(0).sqrt()
            scale = torch.where(scale > 1e-10, scale, 1.0)
            gram /= scale[:, None]
            gram /= scale
            rhs = (rhs - sx[:, None] * center) / scale[:, None]
        weights = []
        for alpha in choices:
            g = gram.clone()
            g.diagonal().add_(alpha)
            solution = torch.cholesky_solve(rhs, torch.linalg.cholesky(g))
            weights.append(z.T @ solution if dual else solution)
        W = torch.stack(weights)
        if save:
            atomic(
                save,
                {
                    "seed": seed,
                    "alpha": choices[0],
                    "weights": W[0].cpu(),
                    "center": center.cpu(),
                    "mean": mean.cpu(),
                    "scale": scale.cpu(),
                    "encoder": cpu_state(m.encoder.state_dict()),
                    "input_mean": torch.as_tensor(split.mean),
                    "input_scale": torch.as_tensor(split.scale),
                    "labels": data.labels,
                },
                True,
            )
        if not len(split.val):
            return []
        pred = torch.cat(
            [((x - mean) / scale @ W + center).float() for x, _ in features(split.val)],
            1,
        )
        return [
            metrics(data.kind, p, torch.as_tensor(data.y[split.val], device=device))
            for p in pred
        ]

    if job["task"] == "Fungi":
        alpha = 1.0
    else:
        runs = []
        for seed in SPLITS:
            split = Prepared(data, seed, device)
            results = retry(
                lambda b, split=split, seed=seed: fit(split, seed, alphas, b)
            )
            runs.append(results)
            log.append({"seed": seed, "alphas": alphas, "metrics": results})
            del split
        alpha = alphas[max(range(10), key=lambda i: score([r[i] for r in runs]))]
    split = Prepared(data, None, device)
    for seed in seeds:
        path = output.with_suffix(f".{seed}.pt")
        retry(lambda b, seed=seed, path=path: fit(split, seed, [alpha], b, path))
    return {"alpha": alpha}, [{"seed": s} for s in seeds]


def execute(job, root, output, device="cuda", compile_scan=True, trial=run_trial):
    start = time.monotonic()
    output = Path(output)
    device = torch.device(device)
    report = {
        "job": job,
        "selection": [],
        "test_access": False,
        "torch_version": str(torch.__version__),
    }
    try:
        data = load(root, job["suite"], job["task"])
        heavy, epochs, seeds = profile(job, data)
        report.update(
            profile="heavy" if heavy else "standard", data=data.config(), n=len(data.y)
        )
        if job["model"] == "MultiRocket":
            cfg, refits = rocket(job, data, device, seeds, report["selection"], output)
        else:
            cfg, length = select(
                job,
                data,
                device,
                heavy,
                epochs,
                report["selection"],
                compile_scan,
                trial,
            )
            split = Prepared(data, None, device)
            refits = []
            for seed in seeds:
                result, _ = trial(
                    job,
                    split,
                    cfg,
                    seed,
                    length,
                    length,
                    heavy,
                    save=output.with_suffix(f".{seed}.pt"),
                    compile_scan=compile_scan,
                )
                refits.append(result)
        report.update(status="done", winner=cfg, refits=refits)
    except InvalidSplit as exc:
        report.update(status="skipped", reason=str(exc))
    except (FloatingPointError, torch.cuda.OutOfMemoryError) as exc:
        report.update(status="failed", reason=str(exc))
    report["seconds"] = (
        time.monotonic() - start + getattr(trial, "previous_seconds", 0.0)
    )
    atomic(output, report)
    return report
