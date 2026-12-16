"""Seed-matched comparisons with the archived formal 2corridor ablation."""
import csv
from pathlib import Path
import numpy as np
from experiment_io import SEEDS, read_json, write_csv
from traffic_search import HF, RAW, COV

REFERENCE = Path(__file__).with_name("reference_2corridor.csv")
ORIGINAL = ("BBOT-HF", "BBOT-mean", "BBOT", "BBOT-mean-variance")


def reference_rows():
    with REFERENCE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(row["method"], int(row["seed"])) for row in rows}
    if keys != {(m, seed) for m in ORIGINAL for seed in SEEDS} or len(rows) != len(keys):
        raise ValueError("Missing or duplicated historical run")
    for row in rows:
        assert (row["case"], row["hf"], row["initial_hf"], row["q"], row["lf_configuration"]) == (
            "2corridor", "320", "20", "32", "standard")
    return rows


def summarize(root, jobs, formal):
    rows = [dict(row, source="archived") for row in reference_rows()] if formal else []
    for setting, seed in jobs:
        result = read_json(setting.folder(root, seed) / "result.json")
        if result:
            rows.append(dict(result, source="new"))
    write_csv(root / "final_by_seed.csv",
              ("seed", "method", "source", "hf", "lf", "best_hf", "elapsed_s"), rows)
    values = {}
    for row in rows:
        values.setdefault(row["method"], {})[int(row["seed"])] = float(row["best_hf"])
    overview = []
    for method, by_seed in values.items():
        y = list(by_seed.values())
        overview.append(dict(method=method, n=len(y), mean=np.mean(y), median=np.median(y)))
    write_csv(root / "method_summary.csv", ("method", "n", "mean", "median"), overview)
    if not formal:
        return
    contrasts = {
        "LF with penalty (corrected minus HF)": {"BBOT": 1, HF: -1},
        "LF without penalty (corrected minus HF)": {"BBOT-mean": 1, "BBOT-HF": -1},
        "penalty with HF feedback only": {HF: 1, "BBOT-HF": -1},
        "penalty with corrected LF": {"BBOT": 1, "BBOT-mean": -1},
        "LF x penalty interaction": {"BBOT": 1, HF: -1, "BBOT-mean": -1, "BBOT-HF": 1},
        "raw LF minus HF with penalty": {RAW: 1, HF: -1},
        "corrected minus raw with penalty": {"BBOT": 1, RAW: -1},
        "full covariance minus plug-in with penalty": {COV: 1, "BBOT": -1},
    }
    summary, detail = [], []
    for name, weights in contrasts.items():
        seeds = sorted(set.intersection(*(set(values.get(m, {})) for m in weights)))
        differences = np.array([sum(w * values[m][s] for m, w in weights.items()) for s in seeds])
        detail.extend(dict(contrast=name, seed=s, difference=v) for s, v in zip(seeds, differences))
        # Formal intervals are released only after all matched seeds for this contrast finish.
        lo = hi = None
        if len(seeds) == len(SEEDS):
            draws = np.random.default_rng(2403).choice(differences, (20000, len(seeds)))
            lo, hi = np.quantile(draws.mean(axis=1), [.025, .975])
        summary.append(dict(contrast=name, n=len(seeds), mean_difference=differences.mean()
                            if seeds else None, ci_low=lo, ci_high=hi))
    write_csv(root / "paired_differences.csv", ("contrast", "seed", "difference"), detail)
    write_csv(root / "paired_summary.csv", ("contrast", "n", "mean_difference", "ci_low", "ci_high"), summary)

