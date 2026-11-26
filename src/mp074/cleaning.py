"""Cleaning code: turns the messy train.csv (and clean later/holdout files) into model-ready tables."""
import numpy as np
import pandas as pd

from mp074.data_checks import canonical_map, check_sentinel_value, find_typo_threshold


def normalise_categoricals(df, levels):
    """`Standard`, `standard `, `STANDARD`, `sta.` -> `standard` (one real level per category)."""
    out = df.copy()
    for col, lv in levels.items():
        if col in out.columns:
            raw = out[col].astype(str)
            mapping = canonical_map(raw.unique(), lv)
            out[col] = raw.map(mapping)
    return out


def replace_sentinels(df, sentinels):
    """Replace special numbers typed instead of a blank by NaN (the model imputes them later)."""
    out = df.copy()
    for col, values in sentinels.items():
        if col in out.columns:
            out[col] = out[col].where(~out[col].isin(values), np.nan)
    return out


def clean_features(df, params):
    """Cleaning that is safe for ANY file (train, later, holdout): spellings + sentinels."""
    out = normalise_categoricals(df, params["levels"])
    return replace_sentinels(out, {k: list(v) for k, v in params.get("sentinels", {}).items()})


def clean_train(df, params):
    """Full cleaning of train.csv: spellings, sentinels, duplicates, target typos, sorted by date."""
    cols, chk = params["columns"], params["checks"]
    out = df.copy()

    # sentinel numbers found in the data itself (in addition to the ones listed in params.yaml)
    found = check_sentinel_value(out, cols["numeric"], chk["sentinel_candidates"], chk["sentinel_min_count"])
    sentinels = {k: list(v) for k, v in params.get("sentinels", {}).items()}
    if found["present"]:
        sentinels.setdefault(found["column"], [])
        if found["value"] not in sentinels[found["column"]]:
            sentinels[found["column"]].append(found["value"])
    out = normalise_categoricals(out, params["levels"])
    out = replace_sentinels(out, sentinels)

    # duplicate records: keep the first copy
    out = out.drop_duplicates(subset=[c for c in out.columns if c != cols["id"]])

    # target typed 10x too big: divide those by 10 (does nothing when there are none)
    thr = find_typo_threshold(out[cols["target"]], factor=chk["typo_factor"])
    if thr is not None:
        bad = out[cols["target"]] > thr
        out.loc[bad, cols["target"]] = out.loc[bad, cols["target"]] / chk["typo_factor"]

    return out.sort_values([cols["date"], cols["id"]]).reset_index(drop=True)
