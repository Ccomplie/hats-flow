from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd


class TimeFeature:
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        raise NotImplementedError()


class MinuteOfHour(TimeFeature):
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.minute.to_numpy(dtype=np.float32) / 59.0 - 0.5


class HourOfDay(TimeFeature):
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.hour.to_numpy(dtype=np.float32) / 23.0 - 0.5


class DayOfWeek(TimeFeature):
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.dayofweek.to_numpy(dtype=np.float32) / 6.0 - 0.5


class DayOfMonth(TimeFeature):
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.day.to_numpy(dtype=np.float32) - 1.0) / 30.0 - 0.5


class DayOfYear(TimeFeature):
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.dayofyear.to_numpy(dtype=np.float32) - 1.0) / 365.0 - 0.5


class MonthOfYear(TimeFeature):
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.month.to_numpy(dtype=np.float32) - 1.0) / 11.0 - 0.5


def _select_time_features(freq: str) -> List[TimeFeature]:
    freq = freq.lower()
    if freq.startswith("t") or freq.startswith("min"):
        return [MinuteOfHour(), HourOfDay(), DayOfWeek(), DayOfMonth(), DayOfYear()]
    if freq.startswith("h"):
        return [HourOfDay(), DayOfWeek(), DayOfMonth(), DayOfYear()]
    if freq.startswith("d"):
        return [DayOfWeek(), DayOfMonth(), DayOfYear()]
    if freq.startswith("w"):
        return [DayOfMonth(), MonthOfYear()]
    if freq.startswith("m"):
        return [MonthOfYear()]
    return [HourOfDay(), DayOfWeek(), DayOfMonth(), DayOfYear()]


def time_features(dates: Iterable[pd.Timestamp], freq: str = "h") -> np.ndarray:
    index = pd.DatetimeIndex(dates)
    features = [feature(index) for feature in _select_time_features(freq)]
    return np.vstack(features)
