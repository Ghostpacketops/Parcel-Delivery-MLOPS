"""Run the seven data checks on the real files and fill the data_issues part of reports/findings.yaml.

    PYTHONPATH=src python scripts/run_data_checks.py
"""
import json

import pandas as pd

from mp074 import findings
from mp074.config import abs_path, load_params
from mp074.data_checks import run_all, sha256_of


def main():
    params = load_params()
    train = pd.read_csv(abs_path(params["paths"]["train"]))
    later = pd.read_csv(abs_path(params["paths"]["later"]))
    holdout = pd.read_csv(abs_path(params["paths"]["holdout"]))

    issues, evidence = run_all(train, later, holdout, params)
    evidence["train_sha256"] = sha256_of(abs_path(params["paths"]["train"]))

    print("\n=== The seven data problems in train.csv ===")
    for name, res in issues.items():
        print(f"{name:18s} {res}")

    # sanity: what params.yaml says about sentinels must agree with what the code found
    s = issues["sentinel_value"]
    if s["present"]:
        listed = params.get("sentinels", {}).get(s["column"], [])
        assert s["value"] in listed, f"add {s['column']}: [{s['value']}] to `sentinels` in params.yaml"

    findings.update_section(abs_path(params["paths"]["findings"]), "data_issues", issues)
    ev_path = abs_path(params["paths"]["evidence"])
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    ev_path.write_text(json.dumps(findings.to_python(evidence), indent=2), encoding="utf-8")
    print(f"\nWrote {params['paths']['findings']} (data_issues) and {params['paths']['evidence']}")


if __name__ == "__main__":
    main()
