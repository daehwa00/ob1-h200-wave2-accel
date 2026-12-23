"""OB1 Wave 2 encoders. All backends share the same checkpoint layout."""

import math
import os
import warnings

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.checkpoint import checkpoint


def masked(x, valid):
    return torch.where(valid[..., None], x, 0.0)


def mean(x, valid):
    return masked(x, valid).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


def _scan(step, state, *streams):
    """Compose affine updates in 64-token blocks. Recompute long scans in backward."""

    def segment(h, *xs):
        a, b, read = step(*xs)
        # Fold the incoming carry into the first update, including padding identities.
        b = torch.cat((b[:, :1] + a[:, :1] * h[:, None], b[:, 1:]), 1)
        offset = 1
        while offset < b.size(1):
            b = torch.cat(
                (b[:, :offset], b[:, offset:] + a[:, offset:] * b[:, :-offset]), 1
            )
            a = torch.cat((a[:, :offset], a[:, offset:] * a[:, :-offset]), 1)
            offset *= 2
        return read(b), b[:, -1].clone()

    def group(h, *xs):
        out = []
        for parts in zip(*(x.split(64, 1) for x in xs), strict=True):
            if torch.is_grad_enabled() and streams[0].size(1) > 64:
                y, h = checkpoint(
                    segment, h, *parts, use_reentrant=False, preserve_rng_state=False
                )
            else:
                y, h = segment(h, *parts)
            out.append(y)
        return torch.cat(out, 1), h

    outputs = []
    for parts in zip(*(x.split(1024, 1) for x in streams), strict=True):
        if torch.is_grad_enabled() and streams[0].size(1) > 1024:
            y, state = checkpoint(
                group, state, *parts, use_reentrant=False, preserve_rng_state=False
            )
        else:
            y, state = group(state, *parts)
        outputs.append(y)
    return torch.cat(outputs, 1), state


class LRU(nn.Module):
    def __init__(self, d, modes, radius):
        super().__init__()
        self.log_nu = nn.Parameter(
            (-torch.empty(modes).uniform_(0.90, radius).log()).log()
        )
        self.log_theta = nn.Parameter(
            torch.empty(modes).uniform_(1e-3, 2 * math.pi).log()
        )
        self.input_matrix = nn.Parameter(torch.randn(modes, d, 2) / math.sqrt(d))
        self.output_matrix = nn.Parameter(torch.randn(d, modes, 2) / math.sqrt(modes))
        self.skip = nn.Parameter(torch.ones(d))
        self.output_projection = nn.Linear(d, 2 * d)

    def forward(self, inputs, valid, initial=None, prefix_valid=None):
        with torch.autocast(inputs.device.type, enabled=False):
            x = masked(inputs, valid).to(self.skip.dtype)
            decay, theta = -self.log_nu.exp(), self.log_theta.exp()
            r = decay.exp()
            gain = (1 - r.square()).clamp_min(1e-6).sqrt()
            drive = torch.view_as_complex(
                F.linear(
                    x, self.input_matrix.transpose(1, 2).reshape(-1, x.size(-1))
                ).unflatten(-1, (-1, 2))
            )
            output = torch.view_as_complex(self.output_matrix)

            length = x.size(1)
            # Decay through a masked suffix is unobservable. A later valid
            # token would instead need the scan's frozen state across the gap.
            if (
                initial is None
                and length >= 16
                and (
                    prefix_valid is True
                    or (
                        prefix_valid is None
                        and not ((~valid[:, :-1]) & valid[:, 1:]).any()
                    )
                )
            ):
                n_fft = 1 << (2 * length - 1).bit_length()
                t = torch.arange(length, device=x.device, dtype=r.dtype)
                # Round only after exponentiation: FP32 t * theta loses phase
                # accuracy at long lags. The batched transforms stay in drive.dtype.
                log_pole = torch.complex(decay, theta).cdouble()
                kernel = torch.exp(t[:, None] * log_pole[None, :]).to(drive.dtype)
                signal = torch.fft.fft((gain * drive).mT, n=n_fft)
                response = torch.fft.fft(kernel.mT, n=n_fft)
                h = torch.fft.ifft(signal * response)[..., :length].mT
                y = 2 * (h @ output.T).real
            else:
                pole = torch.polar(r, theta)

                def step(u, v):
                    return (
                        torch.where(v[..., None], pole, 1),
                        gain * u,
                        lambda h: 2 * (h @ output.T).real,
                    )

                if initial is None:
                    initial = drive.new_zeros((x.size(0), r.numel()))
                y, _ = _scan(step, initial, drive, valid)
            return masked(
                F.glu(self.output_projection(F.gelu(y + self.skip * x))), valid
            )


class Mamba(nn.Module):
    """Mamba-1. The optional extension performs only the affine scan and C readout."""

    def __init__(self, d, n, conv, official=False):
        super().__init__()
        e = 2 * d
        self.rank = math.ceil(d / 16)
        self.n = n
        self.drive = nn.Linear(d, e)
        self.gate = nn.Linear(d, e)
        self.conv = nn.Conv1d(e, e, conv, groups=e, padding=conv - 1)
        self.factors = nn.Linear(e, self.rank + 2 * n, bias=False)
        self.dt = nn.Linear(self.rank, e)
        self.A_log = nn.Parameter(
            torch.arange(1, n + 1, dtype=torch.float32).log().repeat(e, 1)
        )
        self.D = nn.Parameter(torch.ones(e))
        self.out = nn.Linear(e, d)
        self.official = None
        if official and os.environ.get("OB1_PORTABLE_MAMBA") != "1":
            try:
                from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

                self.official = selective_scan_fn
            except (ImportError, OSError, RuntimeError) as exc:
                warnings.warn(f"Mamba using portable scan: {exc}", stacklevel=2)

    def reset_step(self):
        with torch.no_grad():
            dt = (
                torch.empty_like(self.dt.bias)
                .uniform_(math.log(0.001), math.log(0.1))
                .exp()
            )
            self.dt.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, inputs, valid, initial=None):
        with torch.autocast(inputs.device.type, enabled=False):
            u = masked(inputs, valid).to(self.D.dtype)
            x = masked(self.drive(u), valid)
            if x.device.type == "cpu" and x.size(1) > 16384:
                # Long depthwise kernels can exceed the Arm CPU JIT's immediate range.
                k = self.conv.kernel_size[0]
                windows = F.pad(x, (0, 0, k - 1, 0)).unfold(1, k, 1)
                x = (windows * self.conv.weight[:, 0]).sum(-1) + self.conv.bias
            else:
                x = self.conv(x.mT)[..., : u.size(1)].mT
            x = masked(F.silu(x), valid)
            low, b, c = self.factors(x).split([self.rank, self.n, self.n], -1)
            dt = masked(F.softplus(self.dt(low)), valid)
            a = -self.A_log.exp()
            y = None
            if (
                self.official is not None
                and x.is_cuda
                and x.dtype == torch.float32
                and initial is None
            ):
                try:
                    y = self.official(
                        x.mT.contiguous(),
                        dt.mT.contiguous(),
                        a,
                        b.mT.contiguous(),
                        c.mT.contiguous(),
                    ).mT
                except torch.cuda.OutOfMemoryError:
                    raise
                except RuntimeError as exc:
                    # A poisoned CUDA context cannot safely run another kernel.
                    torch.cuda.synchronize(x.device)
                    warnings.warn(
                        f"Mamba switching to portable scan: {exc}", stacklevel=2
                    )
                    self.official = None
            if y is None:

                def step(v, delta, write, read):
                    decay = (a * delta[..., None]).exp()
                    update = (delta * v)[..., None] * write[:, :, None]
                    return decay, update, lambda h: (h * read[:, :, None]).sum(-1)

                if initial is None:
                    initial = x.new_zeros((len(x), *a.shape))
                y, _ = _scan(step, initial, x, dt, b, c)
            return masked(self.out((y + self.D * x) * F.silu(self.gate(u))), valid)


class ConvBlock(nn.Module):
    def __init__(self, d, kernel, dilation, dropout, causal):
        super().__init__()
        self.causal = causal
        pad = (kernel - 1) * dilation
        self.pad = (pad, 0) if causal else (pad // 2, pad - pad // 2)
        self.layers = nn.ModuleList(
            nn.Conv1d(d, d, kernel, dilation=dilation)
            for _ in range(2 if causal else 1)
        )
        self.norm = nn.Identity() if causal else nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout) if causal else nn.Identity()

    def forward(self, x, valid):
        for conv in self.layers:
            x = conv(F.pad(masked(x, valid).mT, self.pad)).mT
            x = masked(self.drop(F.gelu(self.norm(x))), valid)
        return x


def _bins(x, obs, extent, dt, lengths, cap):
    """Aggregate on floor(i * true_length / K) boundaries, right pad empty bins."""
    n = min(cap, x.size(1))
    count = lengths.clamp_max(n)
    edge = torch.arange(n + 1, device=x.device)
    bounds = edge.clamp_max(count[:, None]) * lengths[:, None] // count[:, None]
    size = bounds.diff(dim=1)[..., None]
    sums = torch.cat((x, obs, extent, dt[..., None]), -1).cumsum(1)
    sums = (
        F.pad(sums, (0, 0, 1, 0))
        .gather(1, bounds[..., None].expand(-1, -1, sums.size(-1)))
        .diff(dim=1)
    )
    c = x.size(-1)
    z, observed, covered, elapsed = sums.split((c, c, c, 1), -1)
    return (
        z / observed.clamp_min(1),
        observed / size.clamp_min(1),
        covered / size.clamp_min(1),
        elapsed.squeeze(-1),
        count,
    )


class Wave2Model(nn.Module):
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
        radius=0.99,
        conv=3,
        kernel_size=3,
        dilation=1,
        base=2,
        heads=2,
        ffn_mult=2,
        readout="mean",
        forget_bias=0,
        official=False,
        compile_scan=False,
    ):
        super().__init__()
        self.name, self.readout = name, readout
        d = d_model
        self.drop = nn.Dropout(dropout)
        self.final = nn.LayerNorm(d)
        self.embedding = nn.Embedding(vocab, d) if vocab else None
        self.cap = None
        self.layers = nn.ModuleList()
        if name == "iTransformer":
            if channels < 2 or vocab:
                raise ValueError(
                    "iTransformer requires physical C >= 2 numeric variables"
                )
            self.cap = min(512, length)
            self.stem = nn.Linear(4 * self.cap, d)
            self.ids = nn.Parameter(torch.randn(channels, d) * 0.02)
            for _ in range(depth):
                self.layers.append(
                    nn.TransformerEncoderLayer(
                        d,
                        heads,
                        d * ffn_mult,
                        dropout,
                        "gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                )
        else:
            self.stem = nn.Identity() if vocab else nn.Linear(3 * channels + 1, d)
            if name == "LSTM":
                self.cap = 4096
                if readout not in ("mean", "terminal") or d % 2:
                    raise ValueError(
                        "LSTM needs even width and mean or terminal readout"
                    )
            else:
                self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(depth))
            for j in range(depth):
                if name == "LSTM":
                    layer = nn.LSTM(d, d // 2, bidirectional=True, batch_first=True)
                    with torch.no_grad():
                        for key, p in layer.named_parameters():
                            if "bias" in key:
                                p.zero_()
                                if "bias_ih" in key:
                                    p[d // 2 : d].fill_(forget_bias)
                elif name == "LRU":
                    layer = LRU(d, d_state, radius)
                elif name == "Mamba":
                    layer = Mamba(d, d_state, conv, official)
                elif name in ("CNN1D", "TCN"):
                    layer = ConvBlock(
                        d,
                        kernel_size,
                        base**j if name == "TCN" else dilation,
                        dropout,
                        name == "TCN",
                    )
                else:
                    raise ValueError(name)
                self.layers.append(layer)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            *(
                [nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, outputs)]
                if paired
                else [nn.Linear(d, outputs)]
            ),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
            if isinstance(m, (nn.Linear, nn.Conv1d)) and m.bias is not None:
                nn.init.zeros_(m.bias)
        if name == "Mamba":
            for layer in self.layers:
                layer.reset_step()

    def parameter_counts(self):
        stem = sum(
            p.numel()
            for module in (self.stem, self.embedding)
            if module is not None
            for p in module.parameters()
        )
        if hasattr(self, "ids"):
            stem += self.ids.numel()
        total = sum(p.numel() for p in self.parameters())
        head = sum(p.numel() for p in self.head.parameters())
        return {
            "stem": stem,
            "mixer": total - stem - head,
            "head": head,
            "backbone": total - head,
            "total": total,
        }

    def _recurrent(self, x, lengths, valid, packing):
        if packing is None:
            lengths = lengths.cpu()
        else:
            lengths, order, inverse = packing
        for i, layer in enumerate(self.layers):
            packed = pack_padded_sequence(
                x if packing is None else x.index_select(0, order),
                lengths,
                batch_first=True,
                enforce_sorted=packing is not None,
            )
            out, (h, _) = layer(packed)
            if i + 1 == len(self.layers) and self.readout == "terminal":
                if packing is not None:
                    h = h.index_select(1, inverse)
                return self.final(torch.cat((h[0], h[1]), -1))
            x = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))[0]
            if packing is not None:
                # Restore original order before dropout, exactly as enforce_sorted=False.
                x = x.index_select(0, inverse)
            if i + 1 < len(self.layers):
                x = self.drop(x)
        return mean(self.final(x), valid)

    def tower(self, x, obs_mask, dt, lengths, extent=None, valid=None, packing=None):
        if x.ndim == 2:
            x = x[..., None]
        time = torch.arange(x.size(1), device=x.device)
        # OB1 supplies lengths, so this mask is prefix-valid by construction.
        prefix_valid = True if valid is None and lengths is not None else None
        if valid is None:
            if lengths is None:
                valid = (
                    extent.any(-1)
                    if extent is not None
                    else torch.ones_like(x[..., 0], dtype=torch.bool)
                )
            else:
                valid = time < lengths[:, None]
        lengths = valid.long().sum(1)
        extent = (
            valid[..., None].expand_as(x)
            if extent is None
            else extent.bool() & valid[..., None]
        )
        obs = extent & torch.isfinite(x)
        if obs_mask is not None:
            obs = obs & (obs_mask[..., None] if obs_mask.ndim == 2 else obs_mask).bool()
        x = torch.where(obs, x, 0)
        if self.embedding is not None:
            x = masked(self.embedding(x.squeeze(-1).long()), valid)
            obs = extent = valid[..., None].expand_as(x)
        else:
            x = x.to(self.final.weight.dtype)
        dt = (
            valid.to(x.dtype)
            if dt is None
            else torch.where(valid, dt.reshape_as(valid), 0).to(x.dtype)
        )
        if self.cap and x.size(1) > self.cap:
            x, obs, extent, dt, lengths = _bins(x, obs, extent, dt, lengths, self.cap)
            valid = time[: self.cap] < lengths[:, None]
        elapsed = dt.log1p()[..., None]
        if self.name == "iTransformer":
            present = extent.bool().any(1)
            features = torch.stack((x, obs, extent, elapsed * (extent > 0)), -1)
            tokens = F.pad(
                features.transpose(1, 2), (0, 0, 0, self.cap - x.size(1))
            ).flatten(2)
            x = masked(self.stem(tokens) + self.ids, present)
            for layer in self.layers:
                x = masked(layer(x, src_key_padding_mask=~present), present)
            return mean(self.final(x), present)
        if self.embedding is None:
            x = self.stem(torch.cat((x, obs, extent, elapsed), -1))
        x = masked(x, valid)
        if self.name == "LSTM":
            with torch.autocast(x.device.type, enabled=False):
                return self._recurrent(
                    x.to(self.final.weight.dtype), lengths, valid, packing
                )
        for norm, layer in zip(self.norms, self.layers, strict=True):
            z = masked(norm(x), valid)
            y = (
                layer(z, valid, prefix_valid=prefix_valid)
                if self.name == "LRU"
                else layer(z, valid)
            )
            x = masked(x + (y if self.name == "TCN" else self.drop(y)), valid)
        return mean(self.final(x), valid)

    def features(
        self,
        x,
        obs_mask=None,
        dt=None,
        lengths=None,
        pair_x=None,
        pair_mask=None,
        pair_lengths=None,
        *,
        extent=None,
        valid=None,
        pair_extent=None,
        pair_valid=None,
        packing=None,
        pair_packing=None,
    ):
        a = self.tower(x, obs_mask, dt, lengths, extent, valid, packing)
        if pair_x is None:
            return a
        b = self.tower(
            pair_x, pair_mask, None, pair_lengths, pair_extent, pair_valid, pair_packing
        )
        return torch.cat((a, b, a * b, (a - b).abs()), -1)

    def forward(self, x, *args, **kwargs):
        return self.head(self.features(x, *args, **kwargs))
