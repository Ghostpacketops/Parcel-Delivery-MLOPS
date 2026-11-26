import numpy as np
import pandas as pd

from mp074.cleaning import clean_features, clean_train
from mp074.config import load_params
from mp074.data_checks import canonical_map

PARAMS = load_params()


def _row(i, service="standard", transfers=3, target=5.0, date="2026-01-02"):
    return {"record_id": f"R{i:05d}", "date": date, "distance_km": 100 + i, "weight_kg": 5.0 + i,
            "hub_backlog": 10 + i, "pin_code_tier": 2, "declared_value_rs": 1000 + i,
            "transfers": transfers, "service": service, "destination": "Metro",
            "days_from_tracking_page": target, "delivery_days": target}


def test_spelling_variants_map_to_three_levels():
    levels = PARAMS["levels"]["service"]
    mapping = canonical_map(["Standard", "standard ", "STANDARD", "sta.", " eco.", "EXPRESS", "exp."], levels)
    assert set(mapping.values()) == {"standard", "economy", "express"}


def test_clean_features_normalises_text_and_sentinel():
    df = pd.DataFrame([_row(1, "STANDARD ", 9999), _row(2, "exp.", 4)])
    out = clean_features(df, PARAMS)
    assert list(out["service"]) == ["standard", "express"]
    assert np.isnan(out.loc[0, "transfers"]) and out.loc[1, "transfers"] == 4


def test_clean_train_drops_duplicates_and_sorts_by_date():
    rows = [_row(i, date=f"2026-01-{(i % 25) + 1:02d}") for i in range(30)]
    rows.append({**rows[3], "record_id": "R99999"})  # same record typed twice
    out = clean_train(pd.DataFrame(rows), PARAMS)
    assert len(out) == 30
    assert out["date"].is_monotonic_increasing
