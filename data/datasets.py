from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .timefeatures import time_features


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class CustomCSVDataset(Dataset):
    """Standard chronological 70/10/20 split for multivariate CSV benchmarks (Exchange, ILI, ECL, Solar)."""

    def __init__(
        self,
        root_path: Path,
        data_path: str,
        split: str,
        seq_len: int,
        pred_len: int,
        freq: str,
        target: str = "OT",
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"invalid split: {split!r}")
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)

        csv_path = root_path / data_path
        df_raw = pd.read_csv(csv_path)
        cols = list(df_raw.columns)
        cols.remove(target)
        cols.remove("date")
        df_raw = df_raw[["date"] + cols + [target]]

        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_val = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_val, len(df_raw)]
        split_idx = {"train": 0, "val": 1, "test": 2}[split]
        border1, border2 = border1s[split_idx], border2s[split_idx]

        df_data = df_raw[df_raw.columns[1:]]
        self.scaler = StandardScaler()
        self.scaler.fit(df_data.iloc[border1s[0] : border2s[0]].values)
        scaled = self.scaler.transform(df_data.values)

        df_stamp = df_raw[["date"]].iloc[border1:border2].copy()
        df_stamp["date"] = pd.to_datetime(df_stamp["date"])
        data_stamp = time_features(pd.to_datetime(df_stamp["date"].values), freq=freq).T

        self.data = scaled[border1:border2]
        self.data_stamp = data_stamp

    def __len__(self) -> int:
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index: int):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_end = s_end + self.pred_len
        return (
            self.data[s_begin:s_end],
            self.data[s_end:r_end],
            self.data_stamp[s_begin:s_end],
            self.data_stamp[s_end:r_end],
        )


def _read_gluonts_jsonl(root: Path, name: str):
    paths = [
        next(p for p in (root / split).glob("*.json") if not p.name.startswith("._"))
        for split in ("train", "test")
    ]
    hashes = {str(p): _file_sha256(p) for p in paths}
    cache = root / "audited_v1.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            audit = json.loads(str(z["audit"]))
            if audit.get("sha256") == hashes:
                return z["train"], z["test"], z["origins"], audit

    identity = (
        (lambda r: (r["lat"], r["lng"]))
        if name == "taxi"
        else (lambda r: tuple(r["feat_static_cat"]))
    )
    with paths[0].open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    ids = [identity(r) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate train series IDs")
    train = np.asarray([r["target"] for r in rows], dtype=np.float32).T
    starts = {r["start"] for r in rows}
    lookup = {key: i for i, key in enumerate(ids)}

    latest: dict[int, np.ndarray] = {}
    lengths: dict[int, list[int]] = {}
    test_starts: set[str] = set()
    with paths[1].open() as handle:
        for line in handle:
            r = json.loads(line)
            idx = lookup[identity(r)]
            arr = np.asarray(r["target"], dtype=np.float32)
            prev = latest.get(idx)
            if prev is not None and (len(arr) <= len(prev) or not np.array_equal(arr[: len(prev)], prev)):
                raise ValueError("test rolling prefixes disagree or are unordered")
            latest[idx] = arr
            lengths.setdefault(idx, []).append(len(arr))
            test_starts.add(r["start"])

    if len(latest) != len(ids) or any(v != lengths[0] for v in lengths.values()):
        raise ValueError("test series/origins not aligned")
    test = np.stack([latest[i] for i in range(len(ids))], axis=1)
    horizon = 24 if name == "taxi" else 30
    origins = np.asarray(lengths[0]) - horizon
    if len(starts) != 1 or len(test_starts) != 1:
        raise ValueError("unaligned series starts")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("nonfinite observations in dataset")

    same_timeline = starts == test_starts
    if same_timeline and not np.array_equal(train, test[: len(train)]):
        raise ValueError("train/test overlapping values disagree")
    audit = dict(
        sha256=hashes,
        train_start=sorted(starts),
        test_start=sorted(test_starts),
        raw_train_shape=list(train.shape),
        test_shape=list(test.shape),
        same_timeline=same_timeline,
        test_origins=origins.tolist(),
        overlapping_raw_train_test_steps=max(0, len(train) - int(origins[0])) if same_timeline else 0,
    )
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, train=train, test=test, origins=origins, audit=json.dumps(audit))
    tmp.replace(cache)
    return train, test, origins, audit


class BenchmarkWindowsDataset(Dataset):
    """Forecasting windows for PEMS04/PEMS08 (60/20/20 split) and Taxi/Wikipedia (rolling origins)."""

    def __init__(
        self,
        values: np.ndarray,
        origins: np.ndarray,
        history: int,
        horizon: int,
        mean: np.ndarray,
        scale: np.ndarray,
    ) -> None:
        self.origins = np.asarray(origins, dtype=np.int64)
        self.history = int(history)
        self.horizon = int(horizon)
        self.mean = mean
        self.scale = scale
        self.raw_values = values
        if (
            not len(self.origins)
            or self.origins.min() < self.history
            or self.origins.max() + self.horizon > len(values)
        ):
            raise ValueError("invalid forecast window origins")
        self.values = ((values - mean) / scale).astype(np.float32)

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, index: int):
        origin = self.origins[index]
        return (
            self.values[origin - self.history : origin],
            self.values[origin : origin + self.horizon],
            np.zeros((self.history, 1), dtype=np.float32),
            np.zeros((self.horizon, 1), dtype=np.float32),
        )

    def inverse_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor * tensor.new_tensor(self.scale) + tensor.new_tensor(self.mean)

    def raw_targets(self, start: int, count: int) -> np.ndarray:
        return np.stack(
            [self.raw_values[o : o + self.horizon] for o in self.origins[start : start + count]]
        )


def _build_benchmark_datasets(data: dict, root: Path) -> dict[str, BenchmarkWindowsDataset]:
    name = data["name"].lower()
    history = int(data["seq_len"])
    horizon = int(data["pred_len"])

    if name in ("pems04", "pems08"):
        values = np.load(root / data["data_path"])["data"][:, :, 0].astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains nonfinite values")
        total = len(values)
        cuts = [0, int(total * 0.6), int(total * 0.8), total]
        parts = [values[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
        origins = [np.arange(history, len(part) - horizon + 1) for part in parts]
        fit = parts[0]
    elif name in ("taxi", "wikipedia"):
        train, test, test_origins, audit = _read_gluonts_jsonl(root / data["data_path"], name)
        available_end = min(len(train), int(test_origins[0])) if audit["same_timeline"] else len(train)
        fit_end = available_end - 5 * horizon
        fit = train[:fit_end]
        parts = [train[:fit_end], train[:available_end], test]
        origins = [
            np.arange(history, fit_end - horizon + 1),
            np.arange(fit_end, available_end, horizon),
            test_origins,
        ]
    else:
        raise ValueError(f"unknown benchmark dataset: {name!r}")

    mean = fit.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = fit.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < float(data["min_scale"])] = 1.0
    return {
        split: BenchmarkWindowsDataset(part, orig, history, horizon, mean, scale)
        for split, part, orig in zip(("train", "val", "test"), parts, origins)
    }


def build_loaders(config: dict, project_root: Path):
    data = config["data"]
    root = Path(data["root_path"])
    if not root.is_absolute():
        root = (project_root / root).resolve()

    name = data["name"].lower()
    if name in ("pems04", "pems08", "taxi", "wikipedia"):
        datasets = _build_benchmark_datasets(data, root)
    else:
        datasets = {
            split: CustomCSVDataset(
                root_path=root,
                data_path=data["data_path"],
                split=split,
                seq_len=data["seq_len"],
                pred_len=data["pred_len"],
                freq=data["freq"],
            )
            for split in ("train", "val", "test")
        }

    loaders = {}
    for split in ("train", "val", "test"):
        is_train = split == "train"
        loaders[split] = DataLoader(
            datasets[split],
            batch_size=int(data["batch_size"] if is_train else data["eval_batch_size"]),
            shuffle=is_train,
            num_workers=int(data["num_workers"]),
            drop_last=is_train,
            pin_memory=True,
        )
    return datasets, loaders


def adapt_batch(raw_batch, device: torch.device) -> dict[str, torch.Tensor]:
    history, future, time_history, time_future = raw_batch
    return {
        "x_history": history.to(device=device, dtype=torch.float32),
        "x_future": future.to(device=device, dtype=torch.float32),
        "time_history": time_history.to(device=device, dtype=torch.float32),
        "time_future": time_future.to(device=device, dtype=torch.float32),
    }
