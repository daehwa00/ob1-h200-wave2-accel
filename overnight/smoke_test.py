"""Synthetic forward/backward and ridge checks. Never reads a dataset."""

import argparse
import time
import traceback

import torch

if __package__:
    from .models import MODELS, build_model, delta_scan, ridge, ssd
else:
    from models import MODELS, build_model, delta_scan, ridge, ssd


def parity(device):
    torch.manual_seed(17)

    def rand(d):
        return torch.randn(2, 2, 128, d, device=device)

    q, k, v = rand(8), torch.nn.functional.normalize(rand(8), dim=-1), rand(8)
    for dim in [1, 8]:
        g = -0.2 * rand(dim).sigmoid()
        e, w = rand(dim).sigmoid(), rand(dim).sigmoid()
        actual = delta_scan(q, k, v, e, w, g)
        state = torch.zeros(2, 2, 8, 8, device=device)
        ref = []
        for i in range(128):
            state = state * g[:, :, i, :, None].exp()
            key = k[:, :, i]
            state = state + key[..., None] * (
                w[:, :, i] * v[:, :, i]
                - ((key * e[:, :, i]).unsqueeze(-2) @ state).squeeze(-2)
            ).unsqueeze(-2)
            ref.append((q[:, :, i, None, :] @ state).squeeze(-2))
        torch.testing.assert_close(actual, torch.stack(ref, 2), atol=3e-5, rtol=3e-5)
    for rank in (1, 2):
        q, k, v = [
            rand(8 * r).unflatten(-1, (r, 8)) for r in (rank, rank * 2, rank * 2)
        ]
        g = -rand(1).sigmoid()
        y = ssd(q, k, v, g.squeeze(-1))
        state = torch.zeros(2, 2, 8, 8, device=device)
        ref = []
        for i in range(128):
            state = state * g[:, :, i, :, None].exp() + k[:, :, i].mT @ v[:, :, i]
            ref.append(q[:, :, i] @ state)
        torch.testing.assert_close(y, torch.stack(ref, 2), atol=1e-4, rtol=1e-4)
    print("WY/SSD reference PASS", flush=True)


CASES = ("clean", "missing", "C64", "paired", "long_reg")


def run(name, case, device, repeat, compile_scan, official):
    torch.manual_seed(7)
    long, paired, missing = case == "long_reg", case == "paired", case == "missing"
    c = 64 if case == "C64" else 3
    b, t, o = (2, 4096, 1) if long else (4, 97, 3)
    # Numeric paired surrogate for families without a token embedding.
    token = paired and name not in ("MultiRocket", "iTransformer")
    model = build_model(
        name,
        channels=c,
        outputs=o,
        length=t,
        has_missing=missing,
        irregular=missing,
        paired=paired,
        vocab=257 if token else 0,
        official=official,
        compile_scan=compile_scan,
    ).to(device)
    x = (
        torch.randint(256, (b, t), device=device)
        if token
        else torch.randn(b, t, c, device=device)
    )
    kwargs = {"x": x, "lengths": torch.full((b,), t, device=device)}
    if missing:
        kwargs["obs_mask"] = torch.rand_like(x) > 0.25
        kwargs["lengths"] -= torch.arange(b, device=device) * 11
        kwargs["dt"] = torch.rand(b, t, device=device)
        kwargs["dt"][:, 0] = 0.0
        x.masked_fill_(~kwargs["obs_mask"], float("nan"))
    if paired:
        kwargs["pair_x"] = x.flip(1)
        kwargs["pair_lengths"] = torch.arange(b, device=device) + 45
        kwargs["lengths"] -= torch.arange(b, device=device) * 4

    def step():
        model.zero_grad(set_to_none=True)
        if name == "MultiRocket":
            with torch.no_grad():
                features = model.features(**kwargs, fit=True)
                pred = next(
                    ridge(features, torch.randn(b, o, device=device), features, [0.1])
                )
                assert torch.isfinite(pred).all()
            out = model.head(features)
        else:
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                out = model(**kwargs)
        out.float().square().mean().backward()
        return out

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    step()
    sync()
    start = time.perf_counter()
    for _ in range(repeat):
        out = step()
    sync()
    ms = 1000 * (time.perf_counter() - start) / repeat
    assert out.shape == (b, o) and torch.isfinite(out).all()
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), n
    if name == "Mamba2":
        print(
            "Mamba2 backend",
            "native" if model.encoder.layers[0].official is not None else "portable",
            flush=True,
        )
    return ms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--portable", action="store_true")
    p.add_argument("--models", nargs="+", default=MODELS)
    args = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    print(torch.__version__, device, CASES, flush=True)
    parity(device)
    failures = 0
    for name in args.models:
        results = []
        for case in CASES:
            try:
                results.append(
                    f"{run(name, case, device, args.repeat, args.compile, device.type == 'cuda' and not args.portable):.2f}"
                )
            except Exception:  # noqa: BLE001 - report every case
                traceback.print_exc()
                results.append("FAIL")
                failures += 1
        print(name, *results, flush=True)
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
