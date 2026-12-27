"""Look-ahead test: a later payment must never change an earlier row's signals."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from time_ordered_signals import (
    NO_HISTORY, SIGNALS, WINDOWS,
    amt_cat_zscore_in_card_order, haversine, last_training_second,
    load_payments, time_ordered_signals,
)

CSV = REPO / "data" / "raw" / "unpacked" / "credit_card_fraud_transactions.csv"


def _payments(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gaps = rng.choice([0, 1, 40, 900, 9_000, 60_000], n, p=[0.05, 0.1, 0.25, 0.3, 0.2, 0.1])
    unix_time = 1_325_376_018 + np.cumsum(gaps)
    return pd.DataFrame({
        "cc_num": rng.choice([4.1e15, 3.5e15, 6.0e15, 3.7e14, 5.2e15], n),
        "merchant": rng.choice([f"shop {i}" for i in range(12)], n),
        "category": rng.choice(["grocery_pos", "misc_net", "travel"], n),
        "amt": np.round(rng.lognormal(3.5, 1.2, n), 2),
        "merch_lat": np.round(rng.uniform(25, 48, n), 6),
        "merch_long": np.round(rng.uniform(-120, -70, n), 6),
        "unix_time": unix_time,
        "paid_at": pd.to_datetime(unix_time + 220_838_400, unit="s").floor("min"),
        "is_fraud": (rng.uniform(size=n) < 0.15).astype(int),
    })


def _scramble_after(df: pd.DataFrame, cut: int, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out, later = df.copy(), np.arange(cut, len(df))
    for column in ("cc_num", "merchant", "category", "merch_lat", "merch_long", "paid_at"):
        out.loc[later, column] = df[column].to_numpy()[rng.permutation(len(df))[: len(later)]]
    out.loc[later, "amt"] = np.round(rng.uniform(1, 30_000, len(later)), 2)
    out.loc[later, "is_fraud"] = 1 - df.loc[later, "is_fraud"]
    out.loc[later, "unix_time"] = df.loc[later, "unix_time"] + 86_400
    return out


def _changed_signals(before: pd.DataFrame, after: pd.DataFrame, rows: int) -> list[str]:
    return [name for name in SIGNALS
            if not np.array_equal(before[name].to_numpy()[:rows], after[name].to_numpy()[:rows])]


@pytest.fixture(scope="module")
def payments() -> pd.DataFrame:
    return _payments()


@pytest.fixture(scope="module")
def train_end(payments) -> int:
    return last_training_second(payments)


@pytest.fixture(scope="module")
def signals(payments, train_end) -> pd.DataFrame:
    return time_ordered_signals(payments, train_end)


@pytest.mark.parametrize("cut", [1, 7, 150, 480, 481, 599])
def test_deleting_later_payments_changes_no_earlier_row(payments, train_end, signals, cut):
    without_later = time_ordered_signals(payments.iloc[:cut], train_end)
    assert _changed_signals(signals, without_later, cut) == []


@pytest.mark.parametrize("cut", [1, 7, 150, 480, 481, 599])
def test_changing_later_payments_changes_no_earlier_row(payments, train_end, signals, cut):
    scrambled = time_ordered_signals(_scramble_after(payments, cut), train_end)
    assert _changed_signals(signals, scrambled, cut) == []


def test_a_payment_never_sees_its_own_label(payments, train_end, signals):
    for row in (0, 3, 100, 479, 480, 599):
        flipped = payments.copy()
        flipped.loc[row, "is_fraud"] = 1 - flipped.loc[row, "is_fraud"]
        assert _changed_signals(signals, time_ordered_signals(flipped, train_end), row + 1) == []


def test_labels_from_the_test_period_are_never_read(payments, train_end, signals):
    flipped = payments.copy()
    in_test = flipped["unix_time"] > train_end
    flipped.loc[in_test, "is_fraud"] = 1 - flipped.loc[in_test, "is_fraud"]
    assert in_test.sum() > 100
    assert _changed_signals(signals, time_ordered_signals(flipped, train_end), len(flipped)) == []


def test_the_check_catches_the_notebook_version(payments):
    cut = 300
    full = amt_cat_zscore_in_card_order(payments)[:cut]
    without_later = amt_cat_zscore_in_card_order(payments.iloc[:cut])
    assert not np.allclose(full, without_later)


def _by_hand(past: list[dict], now: dict, train_end: int) -> dict:
    """One row's signals from a plain list of earlier payments."""
    card = [p for p in past if p["cc_num"] == now["cc_num"]]
    category = [p for p in past if p["category"] == now["category"]]
    amounts = [p["amt"] for p in card]
    out = {}
    for name, seconds in WINDOWS.items():
        recent = [p["amt"] for p in card if now["unix_time"] - p["unix_time"] <= seconds]
        out[f"vel_count_{name}"], out[f"vel_amt_{name}"] = len(recent), sum(recent)

    mean = float(np.mean(amounts)) if card else 0.0
    std = float(np.std(amounts)) if len(card) > 1 else 0.0
    out["amt_card_mean"], out["amt_card_std"] = mean, std
    out["amt_zscore"] = (now["amt"] - mean) / std if std else 0.0
    out["amt_ratio_to_mean"] = now["amt"] / (mean + 1e-6) if card else 0.0
    in_category = [p["amt"] for p in category]
    spread = float(np.std(in_category, ddof=1)) if len(category) > 1 else 0.0
    out["amt_cat_zscore"] = (now["amt"] - np.mean(in_category)) / spread if spread else 0.0

    if card:
        out["log_time_since_last"] = math.log1p(now["unix_time"] - card[-1]["unix_time"])
        out["log_avg_time_between"] = math.log1p(
            (now["unix_time"] - card[0]["unix_time"]) / len(card))
        off = abs(now["paid_at"].hour - np.mean([p["paid_at"].hour for p in card]))
        out["hour_deviation"] = min(off, 24 - off)
        out["log_dist_centroid"] = math.log1p(haversine(
            np.mean([p["merch_lat"] for p in card]), np.mean([p["merch_long"] for p in card]),
            now["merch_lat"], now["merch_long"]))
        km = haversine(card[-1]["merch_lat"], card[-1]["merch_long"],
                       now["merch_lat"], now["merch_long"])
        hours = max(now["unix_time"] - card[-1]["unix_time"], 1) / 3600
        out["impossible_travel"] = int(km / hours > 900)
    else:
        out.update(log_time_since_last=NO_HISTORY, log_avg_time_between=NO_HISTORY,
                   hour_deviation=0.0, log_dist_centroid=0.0, impossible_travel=0)

    labelled = [p["is_fraud"] for p in category if p["unix_time"] <= train_end]
    out["cat_fraud_rate"] = float(np.mean(labelled)) if labelled else 0.0
    out["card_cat_count"] = sum(p["category"] == now["category"] for p in card)
    out["is_new_merchant"] = int(all(p["merchant"] != now["merchant"] for p in card))
    out["card_txn_number"] = len(card)
    return out


def test_every_signal_matches_a_plain_python_version(payments, train_end, signals):
    rows = payments.to_dict("records")
    by_hand = pd.DataFrame([_by_hand(rows[:i], row, train_end) for i, row in enumerate(rows)])
    assert len(SIGNALS) == 22
    for name in SIGNALS:
        np.testing.assert_allclose(signals[name], by_hand[name], rtol=1e-7, atol=1e-7, err_msg=name)


@pytest.mark.skipif(not CSV.exists(), reason="needs the 110 MB public file in data/raw/unpacked")
def test_real_file_has_no_look_ahead():
    df = load_payments(CSV)
    train_end = last_training_second(df)
    full = time_ordered_signals(df, train_end)
    leap_day = int(np.flatnonzero(df["paid_at"].diff() < pd.Timedelta(0))[0]) + 500
    for cut in (leap_day, 838_860, 1_000_000):
        assert _changed_signals(full, time_ordered_signals(df.iloc[:cut], train_end), cut) == []
        scrambled = time_ordered_signals(_scramble_after(df, cut), train_end)
        assert _changed_signals(full, scrambled, cut) == []
