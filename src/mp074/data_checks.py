"""The seven data-problem detectors for MP074 (Parcel Delivery Days, Nagpur).

Every check looks at a DataFrame and returns a dict whose keys match findings.yaml
(`present`, plus the details), and an extra key `evidence` with the numbers behind the
answer. `run_all` runs the seven checks; reports/findings.yaml is filled from its result,
so every value in the form comes from code looking at the real file.
"""
import hashlib
import re

import numpy as np
import pandas as pd

STANDARD_FACTORS = [10, 12, 24, 60, 100, 1000]


def sha256_of(path):
    """SHA-256 of a file, byte for byte (this is what MLflow logs as data_sha256)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- 1. leaking column
def check_leaking_column(train, holdout, target, threshold=0.95):
    """A column that is in train but NOT in the holdout file and agrees with the target."""
    best = None
    evidence = {}
    for c in train.columns:
        if c in holdout.columns or c == target:
            continue
        if not pd.api.types.is_numeric_dtype(train[c]):
            continue
        corr = float(train[c].corr(train[target]))
        mad = float((train[c] - train[target]).abs().mean())
        evidence[c] = {"corr_with_target": round(corr, 4), "mean_abs_diff_to_target": round(mad, 4)}
        if abs(corr) >= threshold and (best is None or abs(corr) > abs(best[1])):
            best = (c, corr)
    return {"present": best is not None, "column": best[0] if best else None, "evidence": evidence}


# ---------------------------------------------------------------- 2. unit mix-up
def _nearest_factor(ratio):
    return min(STANDARD_FACTORS, key=lambda f: abs(np.log(f) - np.log(ratio)))


def check_unit_mixup(df, group_col, num_cols, ratio_flag=5.0):
    """One group value that has a whole column ~10/12/60/100/1000x bigger or smaller."""
    best = None
    table = {}
    for c in num_cols:
        med = df.groupby(group_col)[c].median()
        med = med[med > 0]
        if len(med) < 2:
            continue
        overall = float(med.median())
        table[c] = {str(g): round(float(m), 3) for g, m in med.items()}
        for g, m in med.items():
            r = max(m / overall, overall / m)
            if r >= ratio_flag and (best is None or r > best[0]):
                best = (r, c, g, m / overall)
    if best is None:
        return {"present": False, "column": None, "group_value": None, "factor": None,
                "evidence": {"median_per_group": table}}
    r, c, g, ratio = best
    factor = _nearest_factor(r) if ratio > 1 else 1.0 / _nearest_factor(r)
    return {"present": True, "column": c, "group_value": str(g), "factor": factor,
            "evidence": {"median_per_group": table, "raw_ratio": round(float(r), 3)}}


# ---------------------------------------------------------------- 3. sentinel value
def check_sentinel_value(df, num_cols, candidates, min_count=5):
    """A special number such as 9999 typed again and again instead of a blank."""
    best = None
    seen = {}
    for c in num_cols:
        vc = df[c].value_counts()
        for v in candidates:
            n = int(vc.get(v, 0))
            if n >= min_count:
                seen[f"{c}={v}"] = n
                if best is None or n > best[2]:
                    best = (c, v, n)
    if best is None:
        return {"present": False, "column": None, "value": None, "count": None, "evidence": seen}
    return {"present": True, "column": best[0], "value": best[1], "count": best[2], "evidence": seen}


# ---------------------------------------------------------------- 4. duplicate rows
def check_duplicate_rows(df, id_col="record_id"):
    """Number of EXTRA copies (rows you would delete)."""
    cols = [c for c in df.columns if c != id_col]
    n_all = int(df.duplicated().sum())
    n_no_id = int(df.duplicated(subset=cols).sum())
    n = max(n_all, n_no_id)
    return {"present": n > 0, "count": n if n > 0 else None,
            "evidence": {"identical_rows": n_all, "identical_ignoring_record_id": n_no_id}}


# ---------------------------------------------------------------- 5. stuck sensor
def longest_run(df, date_col, col):
    d = df.sort_values([date_col] + (["record_id"] if "record_id" in df.columns else []))
    s = d[col].reset_index(drop=True)
    dates = d[date_col].reset_index(drop=True)
    grp = (s != s.shift()).cumsum()
    runs = pd.DataFrame({"g": grp, "date": dates, "v": s}).groupby("g").agg(
        n=("v", "size"), start=("date", "first"), end=("date", "last"), value=("v", "first"))
    return runs.sort_values("n", ascending=False).iloc[0]


def check_stuck_sensor(df, date_col, num_cols, min_run=15, min_unique=20):
    """The same reading on every row for a long run of days."""
    best = None
    longest = {}
    for c in num_cols:
        if df[c].nunique() < min_unique:  # skip tiny-valued/categorical-like columns
            continue
        top = longest_run(df, date_col, c)
        longest[c] = {"rows": int(top["n"]), "start": str(top["start"]), "end": str(top["end"])}
        if top["n"] >= min_run and (best is None or top["n"] > best[1]["n"]):
            best = (c, top)
    if best is None:
        return {"present": False, "column": None, "start_date": None, "end_date": None,
                "evidence": {"longest_run_per_column": longest}}
    c, top = best
    return {"present": True, "column": c, "start_date": str(top["start"]), "end_date": str(top["end"]),
            "evidence": {"longest_run_per_column": longest, "stuck_value": float(top["value"])}}


# ---------------------------------------------------------------- 6. target typos
def find_typo_threshold(series, factor=10, jump=3.0):
    """Sort the target. If a small group sits far above all the rest (big gap), return the cut-off."""
    v = np.sort(series.dropna().to_numpy(float))
    v = v[v > 0]
    n = len(v)
    if n < 20:
        return None
    start = n // 2
    ratios = v[start + 1:] / v[start:-1]
    i = int(np.argmax(ratios))
    if ratios[i] < jump:
        return None
    idx = start + i
    lower, upper = v[: idx + 1], v[idx + 1:]
    if len(upper) > 0.2 * n:
        return None
    inside = np.mean((upper / factor >= lower.min() * 0.5) & (upper / factor <= lower.max() * 1.2))
    if inside < 0.8:  # dividing by `factor` must bring them back into the normal range
        return None
    return float((v[idx] + v[idx + 1]) / 2)


def check_target_typos(df, target, factor=10):
    thr = find_typo_threshold(df[target], factor=factor)
    s = df[target].sort_values()
    top = [round(float(x), 2) for x in s.tail(8)]
    if thr is None:
        return {"present": False, "count": None, "threshold": None,
                "evidence": {"largest_targets": top, "median": round(float(s.median()), 3)}}
    count = int((df[target] > thr).sum())
    return {"present": True, "count": count, "threshold": thr,
            "evidence": {"largest_targets": top, "median": round(float(s.median()), 3)}}


# ---------------------------------------------------------------- 7. spelling variants
def _norm(v):
    return re.sub(r"[^a-z0-9]", "", str(v).lower())


def canonical_map(values, levels):
    """Map every raw spelling (`STANDARD`, `sta.`, ` eco`) to one real level, or None if unknown."""
    lv = {_norm(level): level for level in levels}
    mapping = {}
    for v in values:
        n = _norm(v)
        if n in lv:
            mapping[v] = lv[n]
            continue
        hits = [level for k, level in lv.items() if n and len(n) >= 2 and k.startswith(n)]
        mapping[v] = hits[0] if len(hits) == 1 else None
    return mapping


def check_spelling_variants(df, levels):
    """`levels` = {column: [clean levels]}  (take them from later.csv, which has clean spellings)."""
    found = None
    evidence = {}
    for col, lv in levels.items():
        if col not in df.columns:
            continue
        raw = df[col].astype(str)
        mapping = canonical_map(raw.unique(), lv)
        mapped = {m for m in mapping.values() if m}
        evidence[col] = {"raw_distinct_spellings": int(raw.nunique()), "real_levels": len(mapped),
                         "counts": raw.value_counts().to_dict()}
        if raw.nunique() > len(lv) and (found is None or raw.nunique() > found[1]):
            found = (col, raw.nunique(), len(mapped))
    if found is None:
        return {"present": False, "column": None, "true_levels": None, "evidence": evidence}
    return {"present": True, "column": found[0], "true_levels": found[2], "evidence": evidence}


# ---------------------------------------------------------------- run everything
def run_all(train, later, holdout, params):
    """Return (data_issues dict for findings.yaml, evidence dict)."""
    cols = params["columns"]
    chk = params["checks"]
    target, num, grp, date = cols["target"], cols["numeric"], cols["group"], cols["date"]
    levels = {c: sorted(later[c].astype(str).unique()) for c in cols["categorical"]}

    results = {
        "leaking_column": check_leaking_column(train, holdout, target, chk["leak_corr_threshold"]),
        "unit_mixup": check_unit_mixup(train, grp, num, chk["unit_ratio_flag"]),
        "sentinel_value": check_sentinel_value(train, num, chk["sentinel_candidates"], chk["sentinel_min_count"]),
        "duplicate_rows": check_duplicate_rows(train, cols["id"]),
        "stuck_sensor": check_stuck_sensor(train, date, num, chk["stuck_min_run"], chk["stuck_min_unique"]),
        "target_typos": check_target_typos(train, target, chk["typo_factor"]),
        "spelling_variants": check_spelling_variants(train, levels),
    }
    data_issues, evidence = {}, {}
    for name, res in results.items():
        evidence[name] = res.pop("evidence")
        res.pop("threshold", None)
        data_issues[name] = res
    evidence["later_clean_levels"] = levels
    return data_issues, evidence
