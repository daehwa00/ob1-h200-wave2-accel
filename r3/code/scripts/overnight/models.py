"""Portable sequence encoders. All time-major inputs are batch first."""

import itertools
import math
import platform

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

MODELS = (
    "ALPHABET1",
    "S4D",
    "S5",
    "Mamba2",
    "Mamba3",
    "GDN",
    "GDN2",
    "InceptionTime",
    "ModernTCN",
    "Transformer",
    "PatchTST",
    "TimesNet",
    "GRU",
    "MultiRocket",
    "NeuralCDE",
)
WAVE2_MODELS = ("LRU", "Mamba", "CNN1D", "TCN", "iTransformer", "LSTM")
ALL_MODELS = MODELS + WAVE2_MODELS
CHUNK = 64
SCAN = ("Mamba2", "Mamba3", "GDN", "GDN2")


def masked(x, valid):
    return torch.where(valid[..., None], x, 0.0)


def average(x, valid):
    return masked(x, valid).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


def prefix(a, b):
    """Inclusive parallel composition of scalar affine maps, on axis 1."""
    step = 1
    while step < b.shape[1]:
        b = torch.cat((b[:, :step], b[:, step:] + a[:, step:] * b[:, :-step]), 1)
        a = torch.cat((a[:, :step], a[:, step:] * a[:, :-step]), 1)
        step *= 2
    return b


def interpolate(x, t, q, valid):
    batch = torch.arange(len(x), device=x.device)[:, None, None]
    i = torch.searchsorted(t.contiguous(), q.flatten(1).contiguous()).view_as(q)
    lo, hi = (i - 1).clamp_min(0), i.clamp_max(x.size(1) - 1)
    w = ((q - t[batch, lo]) / (t[batch, hi] - t[batch, lo]).clamp_min(1e-38)).clamp(
        0, 1
    )
    support = (
        (q >= t[:, :1, None])
        & (q <= t[:, -1:, None])
        & ((w >= 1 - 1e-6) | valid[batch, lo])
        & ((w <= 1e-6) | valid[batch, hi])
    )
    values = x[batch, lo] + w[..., None] * (x[batch, hi] - x[batch, lo])
    return masked(values, support), support


class Modal(nn.Module):
    """ALPHABET writer or terminal reader. Same frame constraints and radial lag map as lnet."""

    def __init__(self, d, m, writer):
        super().__init__()
        self.local = nn.Conv1d(d, d, 5, dilation=4, padding=8, groups=d)
        self.norm = nn.RMSNorm(d)
        frame = nn.Linear(2 * m, d, bias=False)
        nn.init.orthogonal_(frame.weight)
        self.frame = nn.utils.parametrizations.orthogonal(
            frame, orthogonal_map="matrix_exp"
        )
        self.raw_decay = nn.Parameter(torch.linspace(-3, 1, m))
        self.raw_frequency = nn.Parameter(torch.linspace(0, 0.75, m).atanh())
        if writer:
            self.direct_scale = nn.Parameter(torch.zeros(d))
            self.layer_scale = nn.Parameter(torch.full((d,), 0.01))

    def forward(self, x, valid, observed, dt):
        if dt is None:
            local = self.local(x.transpose(1, 2)).transpose(1, 2)
        else:
            t = dt.cumsum(1)
            samples, _ = interpolate(
                x, t, t[..., None] + torch.arange(-8, 9, 4, device=x.device), valid
            )
            local = (
                torch.einsum("btkd,dk->btd", samples, self.local.weight[:, 0])
                + self.local.bias
            )
        x = masked(F.silu(local), valid)
        h = self.norm(x)
        frame = self.frame.weight
        drive = torch.complex(*(h @ frame).chunk(2, -1))
        p = torch.complex(
            -0.001 - 1.999 * self.raw_decay.sigmoid(),
            math.pi * self.raw_frequency.tanh(),
        )
        delta = valid.float() if dt is None else dt
        u = p * (
            delta[..., None] if dt is not None else torch.ones_like(delta[..., None])
        )
        z = prefix(u.exp(), masked(drive * torch.expm1(u) / p, observed))
        weights = torch.where(delta.sum(1, True) > 0, delta, valid.float())
        energy = (weights[..., None] * z.abs().square()).sum(1) / weights.sum(
            1, True
        ).clamp_min(1)
        parts = [energy.log1p()]
        for lag in (1, 2, 4):
            if dt is None:
                past = F.pad(z, (0, 0, lag, 0))[:, : z.size(1)]
                ok = F.pad(valid, (lag, 0))[:, : z.size(1)]
            else:
                past, ok = interpolate(z, t, t[..., None] - lag, valid)
                past, ok = past.squeeze(2), ok.squeeze(2)
            w = (delta * ok)[..., None]
            corr = (z * past.conj() * w).sum(1) / w.sum(1).clamp_min(1)
            radius = corr.abs().clamp_min(1e-19)
            radial = corr * (radius.log1p() / radius)
            parts.extend((radial.real, radial.imag))
        if hasattr(self, "layer_scale"):
            synth = torch.cat((z.real, z.imag), -1) @ frame.T
            x = x + self.layer_scale * (synth + self.direct_scale * h)
        return x, torch.cat(parts, -1)


class Alphabet(nn.Module):
    def __init__(self, c, d, m):
        super().__init__()
        self.projection = nn.Linear(c, d, bias=False)
        nn.init.orthogonal_(self.projection.weight)
        self.writer = Modal(d, m, True)
        self.reader = Modal(d, m, False)

    @torch.no_grad()
    def post_optimizer_step(self):
        w = self.projection.weight
        if w.size(0) < w.size(1):
            w = w.T
        q, r = torch.linalg.qr(w)
        w.copy_(q * torch.where(r.diagonal() < 0, -1.0, 1.0))

    def forward(self, x, mask, v, dt):
        with torch.autocast(x.device.type, enabled=False):
            h, a = self.writer(self.projection(x.float()), v, mask.any(-1), dt)
            _, b = self.reader(masked(h, v), v, v, dt)
            return torch.cat((a, b), -1)


class FFTLayer(nn.Module):
    def __init__(self, d, n, mimo):
        super().__init__()
        n = n // 2
        shape = (n,) if mimo else (d, n)
        self.log_dt = nn.Parameter(
            torch.empty(
                n if mimo else d,
            ).uniform_(-6.9, -2.3)
        )
        self.log_decay = nn.Parameter(
            torch.arange(1, n + 1.0).log() if mimo else torch.full(shape, math.log(0.5))
        )
        self.frequency = nn.Parameter(math.pi * torch.arange(n).expand(shape).float())
        self.C = nn.Parameter(torch.randn(d, n, 2) / math.sqrt(n))
        self.B = nn.Parameter(torch.randn(n, d, 2) / math.sqrt(d)) if mimo else None
        self.skip = nn.Parameter(torch.ones(d))
        self.mix = nn.Linear(d, d * 2)

    def forward(self, x, v):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            t = x.size(1)
            size = 1 << (2 * t - 1).bit_length()
            pole = torch.complex(-self.log_decay.exp(), self.frequency)
            u = pole * (
                self.log_dt.exp() if self.B is not None else self.log_dt.exp()[:, None]
            )
            kernel = (u.expm1() / pole)[..., None] * (
                u[..., None] * torch.arange(t, device=x.device)
            ).exp()
            c = torch.view_as_complex(self.C)
            if self.B is not None:
                # Factor the MIMO kernel in frequency space, avoiding a D x D x T allocation.
                drive = x.to(torch.cfloat) @ torch.view_as_complex(self.B).T
                z = torch.fft.ifft(
                    torch.fft.fft(drive, size, dim=1) * torch.fft.fft(kernel, size).T,
                    dim=1,
                )
                y = 2 * (z[:, :t] @ c.T).real
            else:
                k = 2 * (c[..., None] * kernel).sum(1).real
                y = torch.fft.irfft(
                    torch.fft.rfft(x, size, dim=1) * torch.fft.rfft(k, size).T,
                    size,
                    dim=1,
                )[:, :t]
            return F.glu(self.mix(F.gelu(y + self.skip * x)))


def chunk(x):
    # B,H,T,... -> B,H,L,64,...
    return x.unflatten(2, (-1, CHUNK))


def ssd(q, k, v, log_a):
    """q,k,v [B,H,T,R,D], distinct read/write ranks supported."""
    q, k, v = map(chunk, (q, k, v))
    p = chunk(log_a).cumsum(-1)
    decay = (p[..., None] - p[..., None, :]).clamp_max(0).exp().tril()
    r, s = q.size(-2), k.size(-2)
    q, k, v = (a.flatten(-3, -2) for a in (q, k, v))
    scores = (q @ k.mT) * decay.repeat_interleave(r, -2).repeat_interleave(s, -1)
    to_end = (p[..., -1:] - p).exp().repeat_interleave(s, -1)
    updates = k.mT @ (v * to_end[..., None])
    carry = prefix(
        p[..., -1].exp().transpose(1, 2)[..., None, None], updates.transpose(1, 2)
    ).transpose(1, 2)
    before = F.pad(carry, (0, 0, 0, 0, 1, 0))[:, :, :-1]
    result = scores @ v + (q @ before) * p.exp().repeat_interleave(r, -1)[..., None]
    return result.flatten(2, 3).unflatten(2, (-1, r))


def chunk_states(transition, update, cap):
    """Exclusive affine prefix. Only the nonlinear capped variant is sequential."""
    if cap is not None:
        return capped_states(transition, update, cap)
    step = 1
    while step < update.size(2):
        update = torch.cat(
            (
                update[:, :, :step],
                update[:, :, step:] + transition[:, :, step:] @ update[:, :, :-step],
            ),
            2,
        )
        transition = torch.cat(
            (
                transition[:, :, :step],
                transition[:, :, step:] @ transition[:, :, :-step],
            ),
            2,
        )
        step *= 2
    return F.pad(update, (0, 0, 0, 0, 1, 0))[:, :, :-1]


@torch.compiler.disable
def capped_states(transition, update, cap):
    # Keep the compiler from unrolling hundreds of inter-chunk norm guards.
    state = torch.zeros_like(update[:, :, 0])
    states = []
    for A, B in zip(transition.unbind(2), update.unbind(2), strict=True):
        states.append(state)
        state = A @ state + B
        state = state * (
            cap
            / torch.linalg.vector_norm(state, dim=(-2, -1), keepdim=True).clamp_min(cap)
        )
    return torch.stack(states, 2)


def delta_scan(q, k, v, erase, write, log_a, cap=None):
    """WY solve for S <- diag(alpha) S + k (w*v - (b*k)'diag(alpha) S).
    Split exponentials are safe because channel log decays lie in [-.35,0].
    """
    q, k, v, e, w, g = map(chunk, (q, k, v, erase, write, log_a))
    p = g.cumsum(-2)
    left = p.exp()
    right = (-p).exp()
    a = e * k * left
    b = k * right
    L = (a @ b.mT).tril(-1)
    solved = torch.linalg.solve_triangular(
        L, torch.cat((w * v, a), -1), upper=False, unitriangular=True
    )
    u, h = solved.chunk(2, -1)
    end = left[..., -1:, :]
    tail = (end * b).mT
    transition = torch.diag_embed(end.expand_as(k[..., -1:, :]).squeeze(-2)) - tail @ h
    update = tail @ u
    states = chunk_states(transition, update, cap)
    y = q * left
    return (y @ states + (y @ b.mT).tril() @ (u - h @ states)).flatten(2, 3)


@torch.compiler.disable
def rotary_prefix(angular_steps):
    # Keep the strided scan in ATen. Inductor 2.9 split-scan tiling fails for
    # non-contiguous angular channels on SM89.
    return angular_steps.cumsum(2).unsqueeze(-2)


def rotate(x, theta):
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    cs, sn = theta.cos(), theta.sin()
    return torch.stack((a * cs - b * sn, a * sn + b * cs), -1).flatten(-2)


class Scan(nn.Module):
    def __init__(self, name, d, n, expand, rank):
        super().__init__()
        self.name = name
        self.r = rank if name == "Mamba3" else 1
        self.h = d * expand // 16
        self.n = n if name.startswith("Mamba") else 16
        self.g = 16 if name == "GDN2" else 1
        self.sizes = [self.n * self.r] * 2 + [16, 16, self.g, self.g]
        if name == "GDN2":
            self.sizes.append(self.g)
        if name == "Mamba3":
            self.sizes += [n // 2]
        self.proj = nn.Linear(d, self.h * sum(self.sizes))
        channels = (self.sizes[0] * 2 + 16) * self.h
        self.conv = nn.Conv1d(channels, channels, 4, groups=channels, padding=3)
        self.log_decay = nn.Parameter(torch.zeros(self.h, 1, 1))
        self.dt_bias = nn.Parameter(torch.empty(self.h, 1, 1).uniform_(-5, -2))
        if name.startswith("Mamba"):
            self.skip = nn.Parameter(torch.ones(self.h, 1, 1))
        if name == "Mamba3":
            self.up = nn.Parameter(torch.randn(self.h, 1, self.r, 16))
            self.down = nn.Parameter(
                torch.randn(self.h, 1, self.r, 16) / math.sqrt(self.r)
            )
        self.norm = nn.RMSNorm(16)
        self.out = nn.Linear(16 * self.h, d)

    def forward(self, x, valid):
        t = x.size(1)
        x = F.pad(x, (0, 0, 0, -t % CHUNK))
        b, T, _ = x.shape
        fields = (
            self.proj(x).view(b, T, self.h, -1).transpose(1, 2).split(self.sizes, -1)
        )
        merged = torch.cat(fields[:3], -1).transpose(1, 2).flatten(2)
        z = self.conv(merged.transpose(1, 2))[..., :T].transpose(1, 2)
        q, k, v = (
            F.silu(z)
            .reshape(b, T, self.h, -1)
            .transpose(1, 2)
            .split(self.sizes[:3], -1)
        )
        gate, step, erase = fields[3:6]
        with torch.autocast(x.device.type, enabled=False):
            q, k, v = q.float(), k.float(), v.float()
            dt = F.softplus(step.float() + self.dt_bias)
            g = -self.log_decay.exp() * dt
            if self.name.startswith("GDN"):
                k = F.normalize(k, dim=-1)
                q = F.normalize(q, dim=-1)
                e = erase.float().sigmoid()
                guard = self.name == "GDN2"
                if guard:
                    # ||I-k(b*k)'|| <= 1 + ||(b-midpoint)*k||.
                    # Compensate nonnormal amplification in the channel decay.
                    e = 0.5 + 0.2 * (e - 0.5)
                    g = g.clamp(-0.24, 0) - torch.log1p(
                        ((e - 0.5) * k).norm(dim=-1, keepdim=True)
                    )
                y = delta_scan(
                    q,
                    k,
                    v,
                    e,
                    fields[6].float().sigmoid() if guard else e,
                    g.clamp(-0.35, 0),
                    64 if guard else None,
                )
            else:
                q, k = (a.unflatten(-1, (self.r, self.n)) for a in (q, k))
                theta = rotary_prefix(fields[-1].float().tanh() * dt)
                q, k = (rotate(F.rms_norm(a, (self.n,)), theta) for a in (q, k))
                u = v.unsqueeze(-2) * self.up
                trap = erase.float().sigmoid()
                prior = (1 - trap) * dt * g.exp()

                def shift(a):
                    return F.pad(a, (0, 0, 0, 0, 1, 0))[:, :, :-1]

                key = torch.cat((k, shift(k)), -2)
                val = torch.cat(
                    (u * (dt * trap)[..., None], shift(u) * prior[..., None]), -2
                )
                y = (ssd(q, key, val, g.squeeze(-1)) * self.down).sum(-2)
                y = y + self.skip * v
            y = self.norm(y) * F.silu(gate.float())
        return self.out(y.transpose(1, 2).flatten(2)[:, :t])


class Mamba2(nn.Module):
    """One-group Mamba2, identical parameter shapes on both backends."""

    def __init__(self, d, n, expand, official):
        super().__init__()
        width = d * expand
        self.head_dim = min(16, width // 8)
        self.heads = width // self.head_dim
        self.n = n
        self.official = None
        if official and platform.machine() == "x86_64":
            try:
                from mamba_ssm import Mamba2 as Native

                self.official = Native(
                    d,
                    d_state=n,
                    expand=expand,
                    headdim=self.head_dim,
                    chunk_size=CHUNK,
                    use_mem_eff_path=False,
                )
                return
            except (ImportError, OSError, RuntimeError, AssertionError):
                pass
        c = width + 2 * n
        self.in_proj = nn.Linear(d, width + c + self.heads, bias=False)
        self.conv1d = nn.Conv1d(c, c, 4, groups=c, padding=3)
        self.dt_bias = nn.Parameter(torch.empty(self.heads).uniform_(-6.9, -2.3))
        self.A_log = nn.Parameter(torch.empty(self.heads).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.out_proj = nn.Linear(width, d, bias=False)

    def forward(self, x, valid):
        if self.official is not None:
            return self.official(x.contiguous())
        b, t, _d = x.shape
        h = self.heads
        x = F.pad(x, (0, 0, 0, -t % CHUNK))
        z, xbc, dt = self.in_proj(x).split(
            [self.head_dim * h, self.head_dim * h + 2 * self.n, h], -1
        )
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., : x.size(1)]).transpose(1, 2)
        with torch.autocast(x.device.type, enabled=False):
            v, k, q = xbc.float().split([self.head_dim * h, self.n, self.n], -1)
            v = v.reshape(b, -1, h, self.head_dim).transpose(1, 2)
            dt = F.softplus(dt.float() + self.dt_bias)
            g = (-self.A_log.exp() * dt).transpose(1, 2)
            y = ssd(
                q[:, None, :, None, :],
                k[:, None, :, None, :],
                (v * dt.transpose(1, 2)[..., None]).unsqueeze(-2),
                g,
            ).squeeze(-2)
            y = (y + self.D[:, None, None] * v).transpose(1, 2).flatten(2)
            y = self.norm(y * F.silu(z.float()))
        return self.out_proj(y[:, :t])


class Attention(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(4 * d, d),
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x, v):
        q, k, u = self.qkv(x).view(*x.shape[:2], 3, -1, 16).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            q,
            k,
            u,
            attn_mask=v[:, None, None, :],
            dropout_p=self.drop.p if self.training else 0.0,
        )
        y = self.out(y.transpose(1, 2).flatten(2))
        return y + self.drop(self.ff(x + y))


class Inception(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.reduce = nn.Conv1d(d, d // 4, 1, bias=False)
        self.branches = nn.ModuleList(
            nn.Conv1d(d // 4, d // 4, k, padding=k // 2, bias=False)
            for k in (9, 19, 39)
        )
        self.pool = nn.Conv1d(d, d // 4, 1)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, v):
        x = x.transpose(1, 2)
        h = self.reduce(x)
        pooled = F.max_pool1d(x.masked_fill(~v[:, None], -torch.inf), 3, 1, 1)
        pooled = torch.where(v[:, None], pooled, 0.0)
        return F.relu(
            self.norm(
                torch.cat(
                    [m(h) for m in self.branches] + [self.pool(pooled)], 1
                ).transpose(1, 2)
            )
        )


class Modern(nn.Module):
    def __init__(self, c, d, k):
        super().__init__()
        self.temporal = nn.Conv1d(d, d, k, groups=d, padding=k // 2)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )
        r = min(c, 8)
        self.cross = nn.Sequential(nn.Linear(c, r), nn.GELU(), nn.Linear(r, c))

    def forward(self, x, v):
        b, t, c, d = x.shape
        y = self.temporal(x.permute(0, 2, 3, 1).reshape(b * c, d, t))
        y = self.ff(y.reshape(b, c, d, t).permute(0, 3, 1, 2))
        return y + self.cross(y.transpose(-1, -2)).transpose(-1, -2)


class Times(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.k = k
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(d, d, i, padding=i // 2),
                nn.GELU(),
                nn.Conv2d(d, d, i, padding=i // 2),
            )
            for i in (1, 3, 5)
        )

    def forward(self, x, v):
        b, t, d = x.shape
        if t < 2:
            return x
        spec = torch.fft.rfft(x.float(), dim=1).abs().mean(-1)
        indices = spec.mean(0)[1:].topk(min(self.k, t // 2)).indices + 1
        weights = spec[:, indices].softmax(-1)
        result = 0
        for i, p in enumerate((t // indices).tolist()):
            grid = F.pad(x, (0, 0, 0, -t % p)).transpose(1, 2).reshape(b, d, -1, p)
            y = sum(m(grid) for m in self.blocks) / len(self.blocks)
            result = (
                result + y.flatten(2).transpose(1, 2)[:, :t] * weights[:, i, None, None]
            )
        return result


class CDE(nn.Module):
    """Low-rank bounded vector field F(z)=diag(tanh(Wz))V, midpoint integration."""

    def __init__(self, c, d, depth):
        super().__init__()
        self.start = nn.Linear(c, d)
        self.drive = nn.Linear(c, d, bias=False)
        self.field = nn.Sequential(
            *[layer for _ in range(depth) for layer in (nn.Linear(d, d), nn.Tanh())]
        )

    def integrate(self, h, steps):
        for step in steps.unbind(1):
            h = h + step * self.field(h + 0.5 * step * self.field(h))
        return h

    def forward(self, x, v):
        h = self.start(x[:, 0])
        delta = masked(self.drive(x.diff(dim=1)), v[:, 1:]) / math.sqrt(x.size(1))
        for steps in delta.split(128, 1):
            if x.size(1) >= 4096 and self.training:
                h = checkpoint(self.integrate, h, steps, use_reentrant=True)
            else:
                h = self.integrate(h, steps)
        return h


class Encoder(nn.Module):
    def __init__(
        self,
        name,
        c,
        d,
        depth,
        t,
        dropout,
        d_state,
        expand,
        mimo_rank,
        patch_len,
        top_k,
        kernel_size,
        M,
        official,
        compile_scan,
    ):
        super().__init__()
        self.name = name
        self.width = d
        self.stride = 1
        self.dropout = nn.Dropout(dropout)
        if name == "ALPHABET1":
            self.width = 14 * M
            self.core = Alphabet(c, d, M)
            return
        if name == "GRU":
            self.core = nn.GRU(
                c,
                d // 2,
                depth,
                bidirectional=True,
                batch_first=True,
                dropout=dropout if depth > 1 else 0,
            )
            return
        if name == "NeuralCDE":
            self.core = CDE(c, d, depth)
            return
        if name == "PatchTST":
            self.channel = nn.Linear(c, 32) if c > 128 else nn.Identity()
            self.stride = max(patch_len, math.ceil(t / 2048))
            self.stem = nn.Linear(self.stride, d)
        elif name == "ModernTCN":
            self.stem = nn.Linear(1, d)
        elif name in ("TimesNet", "Transformer") and t > 2048:
            self.stride = math.ceil(t / 2048)
            self.stem = nn.Conv1d(c, d, self.stride, stride=self.stride)
        else:
            self.stem = nn.Linear(c, d)
        if name in ("PatchTST", "Transformer"):
            self.position = nn.Parameter(torch.randn(1, 2048, d) * 0.02)

        def layer():
            if name in ("S4D", "S5"):
                return FFTLayer(d, d_state, name == "S5")
            if name == "Mamba2":
                m = Mamba2(d, d_state, expand, official)
            elif name in SCAN:
                m = Scan(name, d, d_state, expand, mimo_rank)
            elif name == "TimesNet":
                return Times(d, top_k)
            elif name == "InceptionTime":
                return Inception(d)
            elif name == "ModernTCN":
                return Modern(c, d, kernel_size)
            elif name in ("Transformer", "PatchTST"):
                return Attention(d, dropout)
            else:
                raise ValueError(name)
            if compile_scan and getattr(m, "official", None) is None:
                m.compile(dynamic=False)
            return m

        self.layers = nn.ModuleList(layer() for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in self.layers)
        self.final = nn.LayerNorm(d)

    def forward(self, x, mask, v, dt):
        name = self.name
        if name == "ALPHABET1":
            return self.core(x, mask, v, dt)
        if name == "GRU":
            lengths = v.sum(1).clamp_min(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x.float(), lengths, batch_first=True, enforce_sorted=False
            )
            with torch.autocast(x.device.type, enabled=False):
                h = self.core(packed)[1]
            return torch.cat((h[-2], h[-1]), -1)
        if name == "NeuralCDE":
            return self.core(x, v)
        b, t, _c = x.shape
        if self.stride > 1 or name == "PatchTST":
            s = self.stride
            x = F.pad(x, (0, 0, 0, -t % s))
            v = F.pad(v, (0, -t % s)).view(b, -1, s).any(-1)
            if name == "PatchTST":
                x = self.channel(x).transpose(1, 2)
                v = v.repeat_interleave(x.size(1), 0)
                x = self.stem(x.reshape(v.size(0), -1, s))
            else:
                x = self.stem(x.transpose(1, 2)).transpose(1, 2)
        else:
            x = self.stem(x.unsqueeze(-1) if name == "ModernTCN" else x)
        if hasattr(self, "position"):
            pos = self.position
            if x.size(1) > pos.size(1):
                pos = F.interpolate(
                    pos.transpose(1, 2), x.size(1), mode="linear"
                ).transpose(1, 2)
            x = x + pos[:, : x.size(1)]
        valid = v[..., None] if name == "ModernTCN" else v
        x = masked(x, valid)
        residual = x
        for i, (norm, layer) in enumerate(zip(self.norms, self.layers)):
            h = masked(norm(x), valid)
            if self.training and t >= 4096 and name in SCAN:
                y = checkpoint(layer, h, v, use_reentrant=False)
            else:
                y = layer(h, v)
            if name == "InceptionTime":
                x = self.dropout(y)
                if i % 3 == 2:
                    residual = x = F.relu(x + residual)
            else:
                x = x + self.dropout(y)
            x = masked(x, valid)
        if name == "ModernTCN":
            x = x.mean(2)
        return average(self.final(x), v).reshape(b, -1, self.width).mean(1)


class Rocket(nn.Module):
    """Quantiles fitted on TRAIN. Each dilation reuses the same 84 fixed kernels."""

    def __init__(self, c, t):
        super().__init__()
        k = -torch.ones(84, 9)
        k.scatter_(1, torch.tensor(list(itertools.combinations(range(9), 3))), 2.0)
        self.register_buffer("kernels", k[:, None])
        self.dilations = sorted(
            {int(2 ** (math.log2(max(1, (t - 1) // 8)) * i / 15)) for i in range(16)}
        )
        self.register_buffer("mix", torch.randn(84, c) / math.sqrt(c))
        if c == 1:
            self.mix.fill_(1)
        self.register_buffer("bias", torch.zeros(2, len(self.dilations), 84))
        self.width = 2 * len(self.dilations) * 84 * 4

    def forward(self, x, v, fit=False):
        result = []
        for j in range(2):
            if j:
                if x.size(1) > 1:
                    x = x.diff(dim=1)
                    v = v[:, 1:] & v[:, :-1]
                else:
                    x = torch.zeros_like(x)
            z = (masked(x, v) @ self.mix.T).transpose(1, 2)
            idx = torch.arange(x.size(1), device=x.device)
            for i, dil in enumerate(self.dilations):
                y = F.conv1d(z, self.kernels, padding=4 * dil, dilation=dil, groups=84)
                if fit:
                    values = y.transpose(1, 2)[v].T.sort().values
                    if values.size(1):
                        quant = (
                            (torch.arange(84, device=x.device) + 1 + 84 * i)
                            * 0.61803398875
                        ) % 1
                        self.bias[j, i].copy_(
                            values.gather(
                                1, (quant[:, None] * (values.size(1) - 1)).long()
                            )
                            .squeeze(1)
                            .detach()
                        )
                pos = (y > self.bias[j, i, :, None]) & v[:, None]
                count = pos.sum(-1)
                run = idx - torch.where(pos, -1, idx).cummax(-1).values
                result.extend(
                    (
                        count / v.sum(-1, True).clamp_min(1),
                        torch.where(pos, y, 0.0).sum(-1) / count.clamp_min(1),
                        torch.where(
                            count > 0,
                            torch.where(pos, idx, 0).sum(-1) / count.clamp_min(1),
                            -1.0,
                        ),
                        run.amax(-1).float(),
                    )
                )
        return torch.cat(result, -1)


class Model(nn.Module):
    def __init__(
        self,
        name,
        channels,
        outputs,
        length,
        has_missing=False,
        irregular=False,
        paired=False,
        vocab=0,
        d_model=32,
        depth=2,
        dropout=0.0,
        d_state=16,
        expand=2,
        mimo_rank=2,
        patch_len=16,
        top_k=3,
        kernel_size=31,
        M=8,
        official=False,
        compile_scan=False,
    ):
        super().__init__()
        self.name, self.missing, self.irregular, self.paired = (
            name,
            has_missing,
            irregular,
            paired,
        )
        self.embedding = nn.Embedding(vocab, d_model) if vocab else None
        c = d_model if vocab else channels
        if name == "NeuralCDE":
            c = 2 * c + 1
        elif name != "ALPHABET1":
            c += has_missing * c + irregular
        self.encoder = (
            Rocket(c, length)
            if name == "MultiRocket"
            else Encoder(
                name,
                c,
                d_model,
                depth,
                length,
                dropout,
                d_state,
                expand,
                mimo_rank,
                patch_len,
                top_k,
                kernel_size,
                M,
                official,
                compile_scan,
            )
        )
        width = self.encoder.width
        self.head = (
            nn.Sequential(
                nn.Linear(4 * width, d_model), nn.GELU(), nn.Linear(d_model, outputs)
            )
            if paired
            else nn.Linear(width, outputs)
        )

    def tower(self, x, mask, dt, lengths, fit=False):
        if x.ndim == 2:
            x = x[..., None]
        mask = torch.isfinite(x) if mask is None else mask.bool() & torch.isfinite(x)
        v = (
            mask.any(-1)
            if lengths is None
            else torch.arange(x.size(1), device=x.device)[None] < lengths[:, None]
        )
        mask = mask & v[..., None]
        x = torch.where(mask, x, 0)
        if self.embedding is not None:
            x = masked(self.embedding(x.squeeze(-1).long()), v)
            mask = mask.expand_as(x)
        else:
            x = x.float()
        if dt is not None:
            dt = torch.where(v, dt.reshape(v.shape).float(), 0.0)
        if self.name == "NeuralCDE":
            clock = dt.cumsum(1) if dt is not None else v.float().cumsum(1) - 1
            x = torch.cat((clock[..., None], x, mask.float()), -1)
        elif self.name != "ALPHABET1":
            if self.missing:
                x = torch.cat((x, mask.float()), -1)
            if self.irregular:
                x = torch.cat(
                    (
                        x,
                        (dt if dt is not None else torch.zeros_like(v)).float()[
                            ..., None
                        ],
                    ),
                    -1,
                )
        if self.name == "MultiRocket":
            return self.encoder(x, v, fit)
        return self.encoder(x, mask, v, dt)

    def features(
        self,
        x,
        obs_mask=None,
        dt=None,
        lengths=None,
        pair_x=None,
        pair_mask=None,
        pair_lengths=None,
        fit=False,
    ):
        a = self.tower(x, obs_mask, dt, lengths, fit)
        if pair_x is None:
            return a
        b = self.tower(pair_x, pair_mask, None, pair_lengths)
        return torch.cat((a, b, a * b, (a - b).abs()), -1)

    def forward(
        self,
        x,
        obs_mask=None,
        dt=None,
        lengths=None,
        pair_x=None,
        pair_mask=None,
        pair_lengths=None,
    ):
        return self.head(
            self.features(x, obs_mask, dt, lengths, pair_x, pair_mask, pair_lengths)
        )

    def post_optimizer_step(self):
        if self.name == "ALPHABET1":
            self.encoder.core.post_optimizer_step()


ADAPTERS = dict.fromkeys(MODELS, Model)


def build_model(name, **config):
    if name in WAVE2_MODELS:
        if __package__:
            from .wave2 import Wave2Model
        else:
            from wave2 import Wave2Model
        return Wave2Model(name, **config)
    return ADAPTERS[name](name, **config)


def ridge(train, y, query, alphas):
    """Fit centered ridge using FP64 Cholesky in the smaller Gram space."""
    train = train.double()
    y = y.double()
    mean = train.mean(0)
    scale = train.std(0, unbiased=False)
    scale = torch.where(scale > 0, scale, 1.0)
    x = (train - mean) / scale
    z = (query.double() - mean) / scale
    target = y - y.mean(0)
    dual = len(x) < x.size(1)
    gram = x @ x.T if dual else x.T @ x
    rhs = target if dual else x.T @ target
    if dual:
        z = z @ x.T
    for alpha in alphas:
        regularized = gram.clone()
        regularized.diagonal().add_(alpha)
        yield (
            z @ torch.cholesky_solve(rhs, torch.linalg.cholesky(regularized))
            + y.mean(0)
        ).float()
