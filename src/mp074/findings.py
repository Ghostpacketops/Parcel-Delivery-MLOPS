"""Read / update reports/findings.yaml (the form the marking tool reads)."""
import copy
from pathlib import Path

import numpy as np
import yaml

_ABSENT = {"present": False}

TEMPLATE = {
    "group_id": "G128",
    "problem_id": "MP074",
    "data_issues": {
        "leaking_column": {"present": None, "column": None},
        "unit_mixup": {"present": None, "column": None, "group_value": None, "factor": None},
        "sentinel_value": {"present": None, "column": None, "value": None, "count": None},
        "duplicate_rows": {"present": None, "count": None},
        "stuck_sensor": {"present": None, "column": None, "start_date": None, "end_date": None},
        "target_typos": {"present": None, "count": None},
        "spelling_variants": {"present": None, "column": None, "true_levels": None},
    },
    "tracking": {
        "experiment_name": None,
        "best_run_id": None,
        "registered_model_name": None,
        "champion_version": None,
    },
    "monitoring": {
        "psi": {
            "distance_km": None,
            "weight_kg": None,
            "hub_backlog": None,
            "pin_code_tier": None,
            "declared_value_rs": None,
            "transfers": None,
        },
        "most_drifted_feature": None,
        "mae_by_group": {"Metro": None, "Tier-2": None, "Rural": None},
        "worst_served_group": None,
        "mae_v1_on_check": None,
        "mae_v2_on_check": None,
        "decision": None,
    },
}


def to_python(obj):
    """yaml.safe_dump cannot write numpy numbers, so convert everything to plain python."""
    if isinstance(obj, dict):
        return {str(k) if not isinstance(k, str) else k: to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if hasattr(obj, "isoformat"):
        return str(obj)[:10]
    return obj


def load(path):
    p = Path(path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or copy.deepcopy(TEMPLATE)
    return copy.deepcopy(TEMPLATE)


def _merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v


def update_section(path, section, values):
    """Merge `values` into findings[section] and save the file (keys stay in template order)."""
    data = load(path)
    data.setdefault(section, {})
    _merge(data[section], to_python(values))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False, allow_unicode=True)
    return data
