import numpy as np
import pandas as pd

from mp074.data_checks import (check_duplicate_rows, check_leaking_column, check_sentinel_value,
                               check_stuck_sensor, check_target_typos, check_unit_mixup)


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "record_id": [f"R{i}" for i in range(n)],
        "date": pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "distance_km": rng.integers(10, 2500, n),
        "transfers": rng.integers(0, 6, n),
        "grp": rng.choice(["A", "B", "C"], n),
        "delivery_days": rng.uniform(3, 9, n).round(2),
    })


def test_leaking_column_found():
    train = _frame()
    train["after_the_fact"] = train["delivery_days"] + 0.01
    holdout = train.drop(columns=["after_the_fact", "delivery_days"])
    res = check_leaking_column(train, holdout, "delivery_days")
    assert res["present"] and res["column"] == "after_the_fact"


def test_sentinel_found_and_counted():
    df = _frame()
    df.loc[:9, "transfers"] = 9999
    res = check_sentinel_value(df, ["distance_km", "transfers"], [-1, 9999])
    assert res["present"] and res["column"] == "transfers" and res["count"] == 10


def test_stuck_sensor_run_detected_with_dates():
    df = _frame()
    df.loc[40:69, "distance_km"] = 777
    res = check_stuck_sensor(df, "date", ["distance_km"], min_run=15, min_unique=20)
    assert res["present"] and res["start_date"] == df.loc[40, "date"] and res["end_date"] == df.loc[69, "date"]


def test_no_false_alarms_on_clean_random_data():
    df = _frame()
    assert not check_stuck_sensor(df, "date", ["distance_km"])["present"]
    assert not check_duplicate_rows(df)["present"]
    assert not check_target_typos(df, "delivery_days")["present"]
    assert not check_unit_mixup(df, "grp", ["distance_km"])["present"]


def test_unit_mixup_and_target_typos_detected():
    df = _frame()
    df.loc[df["grp"] == "B", "distance_km"] = df.loc[df["grp"] == "B", "distance_km"] * 1000
    res = check_unit_mixup(df, "grp", ["distance_km"])
    assert res["present"] and res["group_value"] == "B" and res["factor"] == 1000

    df.loc[:5, "delivery_days"] = df.loc[:5, "delivery_days"] * 10
    assert check_target_typos(df, "delivery_days")["count"] == 6
