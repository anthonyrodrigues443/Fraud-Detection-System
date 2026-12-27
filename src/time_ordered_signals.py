"""
The 22 Phase 3 signals, rebuilt strictly in time order.

The Phase 3 notebook computed `amt_cat_zscore` while the table was sorted by
card, so a payment could see later payments made on lower-numbered cards. Three
smaller things looked ahead too: the fill value for a card's first payment was a
median over the whole file, `cat_fraud_rate` read the fraud labels of the test
period, and payments in the same minute were in no fixed order.

Rules in this module:
  - A signal may use earlier payments and the current payment's own facts. It
    never uses the current payment's label or anything about a later payment.
  - Fraud labels are read only from payments up to `train_end`.
  - The clock is `unix_time`: it has seconds and matches the file order. The
    text date is cut to the minute, puts 29 Feb 2012 on top of 28 Feb 2019 and
    skips 29 Feb 2020.
  - Sums are kept in whole cents and micro-degrees, so an earlier row comes out
    bit for bit the same whatever happens later.

tests/test_time_order.py checks the first two rules by deleting and changing
later payments.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_FACTS = [
    "amt", "gender", "lat", "long", "city_pop", "unix_time",
    "merch_lat", "merch_long", "hour", "day_of_week", "month",
    "is_weekend", "age", "distance_km", "category_encoded",
    "log_amt", "is_night",
]
SIGNAL_GROUPS = {
    "Velocity": ["vel_count_1h", "vel_count_6h", "vel_count_24h", "vel_count_7d",
                 "vel_amt_1h", "vel_amt_6h", "vel_amt_24h", "vel_amt_7d"],
    "Amount Deviation": ["amt_zscore", "amt_ratio_to_mean", "amt_card_mean",
                         "amt_card_std", "amt_cat_zscore"],
    "Temporal": ["log_time_since_last", "log_avg_time_between", "hour_deviation"],
    "Geographic": ["log_dist_centroid", "impossible_travel"],
    "Category/Merchant": ["cat_fraud_rate", "card_cat_count", "is_new_merchant",
                          "card_txn_number"],
}
SIGNALS = [name for group in SIGNAL_GROUPS.values() for name in group]

WINDOWS = {"1h": 3600, "6h": 21600, "24h": 86400, "7d": 604800}
NO_HISTORY = -1.0
TRAIN_FRACTION = 0.8


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def load_payments(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path).sort_values("Unnamed: 0", kind="stable").reset_index(drop=True)
    if not df["unix_time"].is_monotonic_increasing:
        raise ValueError("file order and unix_time disagree, so there is no single time order")
    df["paid_at"] = pd.to_datetime(df["trans_date_trans_time"], format="%m/%d/%y %H:%M")
    return df


def last_training_second(df: pd.DataFrame) -> int:
    return int(df["unix_time"].iloc[int(len(df) * TRAIN_FRACTION) - 1])


def raw_facts(df: pd.DataFrame, *, fix_birth_century: bool = False) -> pd.DataFrame:
    """The 17 facts of the payment itself, as in Phase 2 and 3.

    Birth years have two digits. Phase 3 let pandas guess the century, and in
    2026 it read '67' as 2067, so `age` is negative for anyone born before 1976.
    That is kept by default to match the published run.
    """
    birth = df["dob"].str.split("/", expand=True).astype(int)
    century_starts_at = 10 if fix_birth_century else 76
    birth_year = birth[2] + np.where(birth[2] >= century_starts_at, 1900, 2000)
    born = pd.to_datetime(pd.DataFrame({"year": birth_year, "month": birth[0], "day": birth[1]}))

    hour, day = df["paid_at"].dt.hour, df["paid_at"].dt.dayofweek
    return pd.DataFrame({
        "amt": df["amt"],
        "gender": (df["gender"] == "M").astype(int),
        "lat": df["lat"], "long": df["long"],
        "city_pop": df["city_pop"],
        "unix_time": df["unix_time"],
        "merch_lat": df["merch_lat"], "merch_long": df["merch_long"],
        "hour": hour, "day_of_week": day,
        "month": df["paid_at"].dt.month,
        "is_weekend": (day >= 5).astype(int),
        "age": (df["paid_at"] - born).dt.days / 365.25,
        "distance_km": haversine(df["lat"], df["long"], df["merch_lat"], df["merch_long"]),
        "category_encoded": pd.factorize(df["category"], sort=True)[0],
        "log_amt": np.log1p(df["amt"]),
        "is_night": ((hour >= 22) | (hour <= 5)).astype(int),
    })[RAW_FACTS]


class Past:
    """For every row, the earlier rows that share its key. Input is in file order."""

    def __init__(self, df: pd.DataFrame, *keys: str):
        codes = df.groupby(list(keys), sort=False).ngroup().to_numpy()
        self.order = np.argsort(codes, kind="stable")
        self.codes = codes[self.order]
        self.here = np.arange(len(codes))
        starts_group = np.r_[True, self.codes[1:] != self.codes[:-1]]
        self.start = np.maximum.accumulate(np.where(starts_group, self.here, 0))
        self.count = self._file_order(self.here - self.start)

    def _file_order(self, values: np.ndarray) -> np.ndarray:
        out = np.empty_like(values)
        out[self.order] = values
        return out

    def _sum_from(self, left: np.ndarray, values: np.ndarray) -> np.ndarray:
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError("sum whole numbers only, floats pick up rounding from other rows")
        running = np.r_[0, np.cumsum(values[self.order])]
        return self._file_order(running[self.here] - running[left])

    def sum(self, values: np.ndarray) -> np.ndarray:
        return self._sum_from(self.start, values)

    def first(self, values: np.ndarray) -> np.ndarray:
        return self._file_order(values[self.order][self.start])

    def previous(self, values: np.ndarray) -> np.ndarray:
        return self._file_order(values[self.order][np.maximum(self.here - 1, self.start)])

    def mean_and_std(self, values: np.ndarray, ddof: int):
        n, total = self.count, self.sum(values)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = total / n
            variance = (self.sum(values * values) - total * mean) / (n - ddof)
        std = np.sqrt(np.where(n > 1, np.maximum(variance, 0), 0))
        return np.where(n > 0, mean, 0.0), std

    def window(self, seconds: int, unix_time: np.ndarray, values: np.ndarray):
        clock = unix_time[self.order] - unix_time.min()
        key = self.codes * (clock.max() + seconds + 1) + clock
        left = np.maximum(np.searchsorted(key, key - seconds, side="left"), self.start)
        return self._file_order(self.here - left), self._sum_from(left, values)


def _zscore(value, mean, std):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(std > 0, (value - mean) / std, 0.0)


def time_ordered_signals(df: pd.DataFrame, train_end: int) -> pd.DataFrame:
    """The 22 signals. `train_end` is the last `unix_time` whose label may be read."""
    clock = df["unix_time"].to_numpy(np.int64)
    if np.any(np.diff(clock) < 0):
        raise ValueError("payments must be in time order")
    cents = np.rint(df["amt"].to_numpy() * 100).astype(np.int64)
    hour = df["paid_at"].dt.hour.to_numpy(np.int64)
    shop_lat, shop_lon = df["merch_lat"].to_numpy(), df["merch_long"].to_numpy()
    out = {}

    card = Past(df, "cc_num")
    n, has_past = card.count, card.count > 0
    n_or_1 = np.maximum(n, 1)

    for name, seconds in WINDOWS.items():
        count, total = card.window(seconds, clock, cents)
        out[f"vel_count_{name}"] = count
        out[f"vel_amt_{name}"] = total / 100

    mean, std = card.mean_and_std(cents, ddof=0)
    out["amt_card_mean"], out["amt_card_std"] = mean / 100, std / 100
    out["amt_zscore"] = _zscore(cents, mean, std)
    out["amt_ratio_to_mean"] = np.where(has_past, cents / (mean + 1e-4), 0.0)

    category = Past(df, "category")
    out["amt_cat_zscore"] = _zscore(cents, *category.mean_and_std(cents, ddof=1))

    gap = clock - card.previous(clock)
    out["log_time_since_last"] = np.where(has_past, np.log1p(gap), NO_HISTORY)
    out["log_avg_time_between"] = np.where(
        has_past, np.log1p((clock - card.first(clock)) / n_or_1), NO_HISTORY)
    off_usual_hour = np.abs(hour - card.sum(hour) / n_or_1)
    out["hour_deviation"] = np.where(
        has_past, np.minimum(off_usual_hour, 24 - off_usual_hour), 0.0)

    usual_lat = card.sum(np.rint(shop_lat * 1e6).astype(np.int64)) / n_or_1 / 1e6
    usual_lon = card.sum(np.rint(shop_lon * 1e6).astype(np.int64)) / n_or_1 / 1e6
    out["log_dist_centroid"] = np.where(
        has_past, np.log1p(haversine(usual_lat, usual_lon, shop_lat, shop_lon)), 0.0)
    km = haversine(card.previous(shop_lat), card.previous(shop_lon), shop_lat, shop_lon)
    out["impossible_travel"] = (has_past & (km / (np.maximum(gap, 1) / 3600) > 900)).astype(int)

    label_known = (clock <= train_end).astype(np.int64)
    known = category.sum(label_known)
    frauds = category.sum(label_known * df["is_fraud"].to_numpy(np.int64))
    out["cat_fraud_rate"] = frauds / np.maximum(known, 1)

    out["card_cat_count"] = Past(df, "cc_num", "category").count
    out["is_new_merchant"] = (Past(df, "cc_num", "merchant").count == 0).astype(int)
    out["card_txn_number"] = n
    return pd.DataFrame(out, index=df.index)[SIGNALS]


def amt_cat_zscore_in_card_order(df: pd.DataFrame) -> np.ndarray:
    """The Phase 3 notebook's version, kept so the look-ahead test can catch it."""
    by_card = df.sort_values(["cc_num", "unix_time"], kind="stable")
    past = by_card.groupby("category")["amt"]
    mean = past.transform(lambda x: x.expanding().mean().shift(1))
    std = past.transform(lambda x: x.expanding().std().shift(1))
    return pd.Series(_zscore(by_card["amt"], mean, std), index=by_card.index).loc[df.index].to_numpy()
