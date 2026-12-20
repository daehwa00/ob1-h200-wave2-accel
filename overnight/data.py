"""Development partitions only. No test loader is exposed to selection or refit."""

import ast
import csv
import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

CLINICAL = (
    "PhysioNet2012",
    "PhysioNet2019",
    "PTB-XL",
    "MIT-BIH",
    "Sleep-EDF",
    "PAMAP2",
    "UCI-HAR",
    "CWRU",
)
LRA = dict(
    zip(
        ("ListOps", "Text", "Retrieval", "Image", "PathFinder", "Path-X"),
        (
            "listops",
            "imdb_lra",
            "acl_retrieval_lra",
            "cifar10_sequential_lra",
            "pathfinder_lra",
            "pathx_lra",
        ),
        strict=True,
    )
)
SYMBOLIC = ("ListOps", "Text", "Retrieval")
FOLDERS = {
    "ucr128": ("ucr128", "ucr"),
    "uea30": ("uea30", "uea"),
    "multiverse_core35": ("multiverse_core35", "multiverse"),
    "bakeoff_new30": ("bakeoff_new30", "bakeoff2024_new30"),
    "tser63": ("tser63", "tser"),
    "monster": ("monster",),
}


class InvalidSplit(ValueError):
    pass


def folder(root, suite, name):
    for parent in FOLDERS[suite]:
        p = root / parent / name
        if p.is_dir():
            return p
    raise FileNotFoundError(name)


def stratify(y, seed, fraction=0.2):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for cls in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == cls))
        k = min(len(ids) - 1, max(1, round(len(ids) * fraction)))
        train.append(ids[k:])
        val.append(ids[:k])
    return np.concatenate(train), np.concatenate(val)


class PartitionRows:
    """Keep the two large dense LRA development tensors memory-mapped."""

    ndim = 3

    def __init__(self, train, val):
        self.train, self.val = train, val
        if train.shape[1:] != val.shape[1:]:
            raise InvalidSplit("inconsistent LRA dimensions")
        self.shape = (len(train) + len(val), *train.shape[1:])
        self.size = train.size + val.size

    def __getitem__(self, rows):
        out = np.empty((len(rows), *self.shape[1:]), dtype=self.train.dtype)
        first = rows < len(self.train)
        out[first] = self.train[rows[first]]
        out[~first] = self.val[rows[~first] - len(self.train)]
        return out


@dataclass
class Dataset:
    x: np.ndarray | PartitionRows
    y: np.ndarray
    kind: str = "classification"
    lengths: np.ndarray | None = None
    dt: np.ndarray | None = None
    groups: np.ndarray | None = None
    cut: int | None = None
    vocab: int = 0
    pair: np.ndarray | None = None
    pair_lengths: np.ndarray | None = None
    rows: np.ndarray | None = None
    missing: bool = False
    labels: list | None = None
    fold_path: Path | None = None
    channel_lengths: np.ndarray | None = None

    def __post_init__(self):
        if not len(self.y) or self.x.ndim != 3 or min(self.x.shape) == 0:
            raise InvalidSplit("empty data")
        if self.kind == "classification":
            labels, self.y = np.unique(self.y, return_inverse=True)
            self.y = self.y.reshape(-1)
            self.labels = labels.tolist()
            self.outputs = len(labels)
            if self.outputs < 2:
                raise InvalidSplit("fewer than two classes")
        else:
            self.y = self.y.astype(np.float32).reshape(len(self.y), -1)
            self.outputs = self.y.shape[1]
            if not np.isfinite(self.y).all():
                raise InvalidSplit("nonfinite targets")
        if self.rows is None:
            self.rows = np.arange(len(self.y))
        if self.lengths is None:
            self.lengths = np.full(len(self.y), self.x.shape[1])
        if (
            len(self.rows) != len(self.y)
            or len(self.lengths) != len(self.y)
            or self.lengths.min() <= 0
            or self.lengths.max() > self.x.shape[1]
        ):
            raise InvalidSplit("invalid lengths")
        if self.dt is not None:
            self.dt[:, 0] = 0
            if not np.isfinite(self.dt).all() or self.dt.min() < 0:
                raise InvalidSplit("invalid dt")

    def split(self, seed):
        ids = np.arange(len(self.y))
        if seed is None:
            return ids, ids[:0]
        if self.cut is not None:
            train, val = ids[: self.cut], ids[self.cut :]
        elif self.fold_path is not None:
            # Respect the published groups when secondary folds are available.
            fold = {7: 1, 11: 2, 19: 3}[seed]
            original = np.loadtxt(
                self.fold_path / f"test_indices_fold_{fold}.txt",
                dtype=np.int64,
                ndmin=1,
            )
            is_val = np.zeros(len(self.x), dtype=bool)
            if original.min() < 0 or original.max() >= len(is_val):
                raise InvalidSplit("bad validation fold")
            is_val[original] = True
            # Some published folds are repeated holdouts, not partitions.
            # Intersect with the development rows so fold 0 is always sealed.
            is_val = is_val[self.rows]
            train, val = ids[~is_val], ids[is_val]
        elif self.groups is not None:
            groups = np.random.default_rng(seed).permutation(np.unique(self.groups))
            is_val = np.isin(self.groups, groups[: max(1, round(0.2 * len(groups)))])
            train, val = ids[~is_val], ids[is_val]
        elif self.kind == "regression":
            ids = np.random.default_rng(seed).permutation(ids)
            val, train = np.split(ids, [max(1, round(0.2 * len(ids)))])
        else:
            train, val = stratify(self.y.reshape(-1), seed)
        if not len(train) or not len(val):
            raise InvalidSplit("no usable train/validation partition")
        return train, val

    def config(self):
        return {
            "channels": self.x.shape[2],
            "outputs": self.outputs,
            "length": self.x.shape[1],
            "has_missing": self.missing,
            "irregular": self.dt is not None,
            "paired": self.pair is not None,
            "vocab": self.vocab,
        }


class Prepared:
    """Streaming TRAIN-only statistics, plus optional device-resident batches."""

    def __init__(self, data, seed, device):
        self.data = data
        self.train, self.val = data.split(seed)
        self.device = device
        self.cache = None
        self.mean, self.scale = 0.0, 1.0
        if not data.vocab:
            count = 0
            mean = 0.0
            m2 = 0.0
            block = max(1, 4_000_000 // np.prod(data.x.shape[1:]))
            for i in range(0, len(self.train), block):
                x = (
                    data.x[data.rows[self.train[i : i + block]]]
                    .reshape(-1, data.x.shape[2])
                    .astype(np.float64)
                )
                valid = (
                    np.arange(data.x.shape[1])[None, :]
                    < data.lengths[self.train[i : i + block], None]
                )
                mask = np.isfinite(x) & valid.reshape(-1, 1)
                n = mask.sum(0)
                avg = np.where(mask, x, 0).sum(0) / np.maximum(n, 1)
                diff = avg - mean
                total = np.maximum(count + n, 1)
                m2 += (
                    np.square(np.where(mask, x - avg, 0)).sum(0)
                    + diff**2 * count * n / total
                )
                mean += diff * n / total
                count += n
            if not count.any():
                raise InvalidSplit("TRAIN has no observations")
            self.mean = mean.astype(np.float32)
            std = np.sqrt(m2 / np.maximum(count, 1))
            self.scale = np.where(std > 0, std, 1).astype(np.float32)
        self.channel_ends = None
        if device.type == "cuda":
            self._stage()

    def _stage(self, budget=512 * 1024**2):
        # Prefix validity and channel extent are represented by their endpoints.
        d = self.data
        elements = len(d.y) * int(np.prod(d.x.shape[1:]))
        size = elements * (1 + (d.x.dtype.itemsize if d.vocab else 4))
        size += sum(
            a.nbytes
            for a in (d.y, d.lengths, d.dt, d.channel_lengths, d.pair, d.pair_lengths)
            if a is not None
        )
        if d.pair is not None:
            size += len(d.y) * d.pair.shape[1]
        size += len(d.y) * 8  # one int64 train/validation index per row
        if (
            size > budget
            or torch.cuda.mem_get_info(self.device)[0] <= 4 * size + 4 * 2**30
        ):
            return
        try:
            if d.channel_lengths is not None:
                self.channel_ends = torch.as_tensor(
                    d.channel_lengths, device=self.device
                )
            self.cache = self.batch(np.arange(len(d.y)))
        except torch.cuda.OutOfMemoryError:
            self.cache = self.channel_ends = None

    def indices(self, ids):
        if self.cache is None:
            return ids
        return torch.as_tensor(ids, device=self.device, dtype=torch.long)

    def batch(self, ids):
        if self.cache is not None:
            ids = self.indices(ids)
            values, y = self.cache
            return {
                k: v.index_select(0, ids) for k, v in values.items()
            }, y.index_select(0, ids)
        d = self.data
        x = d.x[d.rows[ids]]
        mask = np.isfinite(x) & (
            np.arange(x.shape[1])[None, :, None] < d.lengths[ids, None, None]
        )
        if not d.vocab:
            x = np.where(mask, (x.astype(np.float32) - self.mean) / self.scale, 0.0)
        args = {"x": x, "obs_mask": mask, "lengths": d.lengths[ids]}
        if d.dt is not None:
            args["dt"] = d.dt[ids]
        if d.pair is not None:
            args.update(
                pair_x=d.pair[ids],
                pair_lengths=d.pair_lengths[ids],
                pair_mask=np.arange(d.pair.shape[1])[None, :, None]
                < d.pair_lengths[ids, None, None],
            )
        return {
            k: torch.as_tensor(v, device=self.device) for k, v in args.items()
        }, torch.as_tensor(d.y[ids], device=self.device)


def read_ts(path, regression=False):
    from array import array

    labels = []
    values = array("f")
    sizes = array("I")
    channels = None
    with path.open(encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            if line.strip().lower() == "@data":
                break
        for row in f:
            if not row.strip() or row.lstrip().startswith("#"):
                continue
            *dims, y = row.strip().split(":")
            if channels is None:
                channels = len(dims)
            if not channels or channels != len(dims) or not y.strip():
                raise InvalidSplit(f"bad row in {path}")
            labels.append(y.strip())
            for dim in dims:
                dim = dim.strip().replace("?", "nan")
                z = (
                    np.fromstring(dim, sep=",", dtype=np.float32)
                    if dim
                    else np.empty(0, np.float32)
                )
                if dim and len(z) != dim.count(",") + 1:
                    raise InvalidSplit(f"invalid field in {path}")
                values.frombytes(z.tobytes())
                sizes.append(len(z))
    if not values:
        raise InvalidSplit("empty TRAIN")
    channel_lengths = np.asarray(sizes).reshape(-1, channels).astype(np.int64)
    lengths = channel_lengths.max(1)
    t = int(lengths.max())
    x = np.frombuffer(values, np.float32)
    if len(values) != len(sizes) * t:
        padded = np.full((len(sizes), t), np.nan, np.float32)
        start = 0
        for i, n in enumerate(sizes):
            padded[i, :n] = x[start : start + n]
            start += n
        x = padded
    x = x.reshape(-1, channels, t).transpose(0, 2, 1)
    return Dataset(
        x,
        np.asarray(labels),
        "regression" if regression else "classification",
        lengths,
        missing=not np.isfinite(x).all(),
        channel_lengths=channel_lengths,
    )


def lra(root, name):
    p = root / "lra/benchmarks" / LRA[name]
    meta = json.loads((p / "metadata.json").read_text())

    def part(split):
        def get(key):
            return np.load(p / f"{split}_{key}.npy", mmap_mode="r")

        y = get("labels").reshape(-1)
        if name in ("PathFinder", "Path-X"):
            return get("tokens").reshape(len(y), -1, 1), y, None
        x, offsets = get("tokens0"), get("offsets0").astype(np.int64)
        if name == "Image":
            return x.reshape(len(y), 1024, 1), y, None
        starts, ends = offsets[:-1], offsets[1:]
        if name == "Retrieval":
            sep = np.flatnonzero(x == 256)
            if len(sep) != len(y) or np.any((sep <= starts) | (sep >= ends - 1)):
                raise InvalidSplit("invalid pair delimiter")
            starts, ends = (
                np.stack((starts, sep + 1), 1).ravel(),
                np.stack((sep, ends), 1).ravel(),
            )
        lens = ends - starts
        if name != "Retrieval":
            lens = np.minimum(lens, meta[split]["max_len"])
        return (x, starts), y, lens

    a, b = part("train"), part("val")
    y = np.concatenate((a[1], b[1]))
    if name not in SYMBOLIC:
        return Dataset(PartitionRows(a[0], b[0]), y, cut=len(a[1]))
    lengths = np.concatenate((a[2], b[2]))
    data = np.zeros((len(lengths), lengths.max(), 1), np.int16)
    i = 0
    for (tokens, starts), _, lens in (a, b):
        for start, n in zip(starts, lens, strict=True):
            data[i, :n, 0] = tokens[start : start + n]
            i += 1
    kw = {}
    if name == "Retrieval":
        kw = {"pair": data[1::2], "pair_lengths": lengths[1::2]}
        data, lengths = data[::2], lengths[::2]
    return Dataset(
        data, y, lengths=lengths, cut=len(a[1]), vocab=meta["vocab_size"], **kw
    )


def monster(p):
    x = np.load(p / f"{p.name}_X.npy", mmap_mode="r")
    y = np.load(p / f"{p.name}_y.npy", mmap_mode="r")
    held = np.loadtxt(p / "test_indices_fold_0.txt", dtype=int, ndmin=1)
    if (
        len(np.unique(held)) != len(held)
        or held.min() < 0
        or held.max() >= len(y)
        or len(x) != len(y)
    ):
        raise InvalidSplit("invalid fold")
    allowed = np.ones(len(y), dtype=bool)
    allowed[held] = False
    rows = np.flatnonzero(allowed)
    if x.ndim == 2:
        x = x[:, None]
    secondary = all((p / f"test_indices_fold_{i}.txt").exists() for i in (1, 2, 3))
    return Dataset(
        x.transpose(0, 2, 1),
        y[rows].reshape(-1),
        rows=rows,
        fold_path=p if secondary else None,
    )


def events(records, y):
    lengths = np.array([len(times) for times, _ in records])
    x = np.full((len(y), lengths.max(), records[0][1].shape[1]), np.nan, np.float32)
    dt = np.zeros(x.shape[:2], np.float32)
    for i, (times, values) in enumerate(records):
        x[i, : len(times)] = values
        dt[i, 1 : len(times)] = np.diff(times)
    return Dataset(x, y, "binary", lengths, dt, missing=True)


def physio12(p):
    with (p / "Outcomes-a.txt").open() as f:
        rows = list(csv.DictReader(f))
    names = [
        "Age",
        "Gender",
        "Height",
        "ICUType",
        "Weight",
        "Albumin",
        "ALP",
        "ALT",
        "AST",
        "Bilirubin",
        "BUN",
        "Cholesterol",
        "Creatinine",
        "DiasABP",
        "FiO2",
        "GCS",
        "Glucose",
        "HCO3",
        "HCT",
        "HR",
        "K",
        "Lactate",
        "Mg",
        "MAP",
        "MechVent",
        "Na",
        "NIDiasABP",
        "NIMAP",
        "NISysABP",
        "PaCO2",
        "PaO2",
        "pH",
        "Platelets",
        "RespRate",
        "SaO2",
        "SysABP",
        "Temp",
        "TroponinI",
        "TroponinT",
        "Urine",
        "WBC",
    ]
    columns = {s: i for i, s in enumerate(names)}
    records = []
    for row in rows:
        by_time = {}
        with (p / "set-a" / (row["RecordID"] + ".txt")).open() as f:
            for r in csv.DictReader(f):
                key = r["Parameter"]
                if key not in columns or float(r["Value"]) == -1:
                    continue
                hour, minute = map(int, r["Time"].split(":"))
                by_time.setdefault(hour + minute / 60, {})[columns[key]] = float(
                    r["Value"]
                )
        times = sorted(by_time)
        values = np.full((len(times), len(names)), np.nan, np.float32)
        for i, time in enumerate(times):
            for j, v in by_time[time].items():
                values[i, j] = v
        records.append((times, values))
    return events(records, np.array([int(r["In-hospital_death"]) for r in rows]))


def sepsis(root):
    files = sorted((root / "irregular/sepsis").rglob("*.psv"))
    if len(files) != 40336 or len({p.stem for p in files}) != 40336:
        raise InvalidSplit("incomplete Sepsis")

    # Define the patient partition from stratification labels before loading features.
    def label(p):
        with p.open() as f:
            next(f)
            return int(any(float(line.rsplit("|", 1)[1]) for line in f))

    labels = np.array([label(p) for p in files])
    rng = np.random.default_rng(7)
    train, val = [], []
    for c in (0, 1):
        ids = rng.permutation(np.flatnonzero(labels == c))
        n = round(0.7 * len(ids))
        train.extend(ids[:n])
        val.extend(ids[n : round(0.85 * len(ids))])
    records = []
    for i in train + val:
        a = np.loadtxt(files[i], delimiter="|", skiprows=1, dtype=np.float32, ndmin=2)
        records.append((a[:, 39], a[:, :40]))
    data = events(records, labels[train + val])
    data.cut = len(train)
    return data


def ptb(root):
    p = next(root.rglob("ptbxl_database.csv")).parent
    with (p / "scp_statements.csv").open() as f:
        codes = {
            r[""]: r["diagnostic_class"]
            for r in csv.DictReader(f)
            if r["diagnostic_class"]
        }
    with (p / "ptbxl_database.csv").open() as f:
        rows = sorted(
            (r for r in csv.DictReader(f) if int(r["strat_fold"]) <= 9),
            key=lambda r: int(r["strat_fold"]),
        )
    x = np.empty((len(rows), 1000, 12), np.float32)
    y = np.zeros((len(rows), 5), np.float32)
    for i, r in enumerate(rows):
        x[i] = (
            np.fromfile(p / (r["filename_lr"] + ".dat"), dtype="<i2").reshape(1000, 12)
            / 1000
        )
        classes = {codes.get(k) for k in ast.literal_eval(r["scp_codes"])}
        y[i] = [k in classes for k in ("NORM", "MI", "STTC", "CD", "HYP")]
    return Dataset(x, y, "multilabel", cut=sum(int(r["strat_fold"]) <= 8 for r in rows))


def har(root):
    p = next(root.rglob("subject_train.txt")).parent
    signals = sorted((p / "Inertial Signals").glob("*_train.txt"))
    x = np.stack([np.loadtxt(s, dtype=np.float32) for s in signals], -1)
    return Dataset(
        x,
        np.loadtxt(p / "y_train.txt", dtype=int),
        groups=np.loadtxt(p / "subject_train.txt", dtype=int),
    )


# Adapted from scripts/run_irregular_bio_gh200.py. Exclude held-out groups before parsing.
def pamap(root):
    activities = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
    records = {}
    for p in sorted((root / "irregular/PAMAP2").glob("*/Protocol/subject*.dat")):
        if int(p.stem[-3:]) in {105, 106}:
            continue
        a = np.loadtxt(p, dtype=np.float32)
        # HR and 13 sensor values per IMU. Exclude invalid orientation quaternions.
        x = a[:, [2, *range(3, 16), *range(20, 33), *range(37, 50)]]
        y = a[:, 1].astype(int)
        edges = np.r_[0, 1 + np.flatnonzero(np.diff(y) != 0), len(y)]
        windows = []
        labels = []
        for i, j in itertools.pairwise(edges):
            if y[i] not in activities:
                continue
            for k in range(i, j - 511, 256):
                windows.append(x[k : k + 512])
                labels.append(activities.index(y[i]))
        records[int(p.stem[-3:])] = (np.stack(windows), np.array(labels))
    return by_group(records, {101}, missing=True)


def cwru(root):
    # 12 kHz drive-end, centered outer faults. Select the named channel (99.mat
    # also includes X098). Resample the 48 kHz normal baseline to 12 kHz.
    records = {}
    from scipy.io import loadmat
    from scipy.signal import resample_poly

    for load in range(3):
        xs = []
        ys = []
        for cls, base in enumerate((97, 105, 118, 130, 169, 185, 197, 209, 222, 234)):
            i = base + load
            z = loadmat(root / f"bio_phm/CWRU/{i}.mat")[f"X{i:03}_DE_time"].ravel()
            if cls == 0:
                z = resample_poly(z, 1, 4)
            n = len(z) // 1024
            xs.append(z[: 1024 * n].reshape(n, 1024, 1))
            ys.append(np.full(n, cls))
        records[load] = (np.concatenate(xs), np.concatenate(ys))
    return by_group(records, {2})


def annotations(path):
    # WFDB MIT binary annotation words. AUX and SKIP have variable payloads.
    a = np.fromfile(path, dtype="<u2").astype(np.int64)
    t = i = 0
    while i < len(a):
        typ, dt = divmod(int(a[i]), 1024)
        i += 1
        if typ == 59:
            t += int(a[i]) * 65536 + int(a[i + 1])
            i += 2
        elif typ == 63:
            i += (dt + 1) // 2
        elif typ < 59:
            t += dt
            yield t, typ


def mit(root):
    # DS1 minus 201 (same patient as DS2 record 202). Hold out patients within DS1.
    train = {
        101,
        106,
        108,
        109,
        112,
        114,
        115,
        116,
        118,
        119,
        122,
        124,
        203,
        205,
        207,
        208,
        209,
        215,
        220,
        223,
        230,
    }
    codes = [[1, 2, 3, 11, 34], [4, 7, 8, 9], [5, 10], [6], [12, 13, 38]]
    mapping = {c: i for i, group in enumerate(codes) for c in group}
    folder = next((root / "bio_phm/mitdb").rglob("101.hea")).parent
    records = {}
    for rec in sorted(train):
        header = (folder / f"{rec}.hea").read_text().splitlines()
        lead = next(i for i in (0, 1) if "MLII" in header[i + 1])
        info = header[lead + 1].split()
        assert info[1] == "212"
        a, b, c = (
            np.fromfile(folder / f"{rec}.dat", dtype=np.uint8)
            .reshape(-1, 3)
            .astype(np.int32)
            .T
        )
        raw = (a + ((b & 15) << 8)) if lead == 0 else (c + ((b >> 4) << 8))
        raw = (raw ^ 2048) - 2048
        assert int(raw.sum()) % 65536 == int(info[6]) % 65536
        signal = (raw.astype(np.float32) - int(info[4])) / float(info[2])
        beats = [
            (signal[t - 90 : t + 166], mapping[k])
            for t, k in annotations(folder / f"{rec}.atr")
            if k in mapping and 90 <= t <= len(raw) - 166
        ]
        x, y = zip(*beats)
        records[rec] = (np.stack(x)[..., None], np.array(y))
    return by_group(records, None)


def sleep_record(path):
    # Read only Fpz-Cz, handling 10, 30 and 60 second EDF data records.
    with path.open("rb") as stream:
        h = stream.read(2048)
    ns = int(h[252:256])
    assert h[256:272].strip() == b"EEG Fpz-Cz"

    def field(offset):
        start = 256 + offset * ns
        return float(h[start : start + 8])

    samples = [
        int(h[256 + 216 * ns + i * 8 : 264 + 216 * ns + i * 8]) for i in range(ns)
    ]
    assert samples[0] == 100 * int(h[244:252])
    z = np.memmap(
        path,
        dtype="<i2",
        mode="r",
        offset=int(h[184:192]),
        shape=(int(h[236:244]), sum(samples)),
    )[:, : samples[0]].flatten()
    hyp = next(path.parent.glob(path.name[:6] + "*Hypnogram.edf")).read_bytes()
    assert hyp[168:184] == h[168:184]
    labels = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}
    slices = []
    for sec, dur, stage in re.findall(
        rb"\+(\d+)\x15(\d+)\x14Sleep stage ([W1234R])\x14", hyp[512:]
    ):
        start = int(sec) * 100
        for i in range(start, min(len(z), start + int(dur) * 100) - 2999, 3000):
            slices.append((i, labels[stage.decode()]))
    nonwake = [i for i, y in slices if y != 0]
    lo, hi = min(nonwake) - 180000, max(nonwake) + 180000
    x, y = zip(*[(z[i : i + 3000], label) for i, label in slices if lo <= i <= hi])
    x = np.stack(x).astype(np.float32)
    x = (x - field(120)) * (
        (field(112) - field(104)) / (field(128) - field(120))
    ) + field(104)
    return x[..., None], np.array(y)


def by_group(records, validation, missing=False):
    keys = sorted(records, key=lambda k: bool(validation and k in validation))
    x, y = zip(*(records[k] for k in keys), strict=True)
    groups = np.concatenate([np.repeat(k, len(records[k][1])) for k in keys])
    cut = (
        None
        if validation is None
        else sum(len(records[k][1]) for k in keys if k not in validation)
    )
    return Dataset(
        np.concatenate(x), np.concatenate(y), groups=groups, cut=cut, missing=missing
    )


def sleep_edf(root):
    paths = sorted((root / "bio_phm/sleep").rglob("*-PSG.edf"))
    if len(paths) != 197:
        raise InvalidSplit("incomplete Sleep-EDF")
    ids = np.random.default_rng(7).permutation(sorted({p.name[:5] for p in paths}))
    train, val, _ = np.split(ids, [round(0.7 * len(ids)), round(0.85 * len(ids))])
    records = {}
    for path in paths:
        key = path.name[:5]
        if key in train or key in val:
            records.setdefault(key, []).append(sleep_record(path))
    return by_group(
        {
            k: tuple(np.concatenate(v) for v in zip(*a, strict=True))
            for k, a in records.items()
        },
        set(val),
    )


def load(root, suite, name):
    root = Path(root)
    # Only arrays from the original development split leave the source host.
    if suite == "clinical_bio8" and name in ("PhysioNet2019", "Sleep-EDF"):
        with np.load(root / (name + ".npz"), allow_pickle=False) as archive:
            arrays = dict(archive)
        arrays["cut"] = int(arrays["cut"])
        if name == "PhysioNet2019":
            return Dataset(**arrays, kind="binary", missing=True)
        return Dataset(**arrays)
    if suite == "lra6":
        return lra(root, name)
    if suite == "clinical_bio8":
        if name in ("PhysioNet2012", "PTB-XL", "UCI-HAR"):
            p = next(
                root / parent / name
                for parent in ("extra_tsc", "extra", "")
                if (root / parent / name).is_dir()
            )
            return {"PhysioNet2012": physio12, "PTB-XL": ptb, "UCI-HAR": har}[name](p)
        return {
            "PhysioNet2019": sepsis,
            "MIT-BIH": mit,
            "PAMAP2": pamap,
            "CWRU": cwru,
            "Sleep-EDF": sleep_edf,
        }[name](root)
    p = folder(root, suite, name)
    if suite == "monster" or (p / f"{name}_X.npy").is_file():
        return monster(p)
    try:
        return read_ts(next(p.glob("*_TRAIN.ts")), suite == "tser63")
    except (StopIteration, ValueError) as exc:
        raise InvalidSplit(f"invalid TRAIN at {p}: {exc}") from exc
