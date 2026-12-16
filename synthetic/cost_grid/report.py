"""Budget-matched, seed-paired summaries for the LF information and cost grid."""
from csv import DictWriter
from decimal import Decimal
from io import StringIO
import json
from pathlib import Path

import numpy as np

from benchmarks import CASES, LEVELS
from synthetic_core import job_name, save_text


ARCHIVE = Path(__file__).with_name("hf_control_traces.json")
CONTROL = "BBOT-HF-penalty"
RATIOS = ("0.025", "0.05", "0.075", "0.10", "0.125", "0.167", "0.20", "0.25", "0.33", "0.50")
COST_SCALE = 1000
KEY_FIELDS = ("case", "level", "target_r2", "validation_r2", "axis", "budget", "lf_ratio", "comparator")
SUMMARY_FIELDS = KEY_FIELDS + ("pairs", "expected_pairs", "mean_delta", "median_delta", "bbot_wins", "lo", "hi")
PAIR_FIELDS = KEY_FIELDS + ("seed", "delta", "bbot_regret", "comparator_regret", "bbot_hf", "bbot_lf",
                            "comparator_hf", "comparator_lf", "bbot_cost", "comparator_cost", "comparator_source")


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def save_csv(path, fields, rows):
    stream = StringIO()
    writer = DictWriter(stream, fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    save_text(path, stream.getvalue())


def cost_ticks(row, ratio_ticks):
    return COST_SCALE*row["hf"] + ratio_ticks*row["lf"]


def budget_value(trace, budget, ratio_ticks):
    return next((row for row in reversed(trace) if cost_ticks(row, ratio_ticks) <= COST_SCALE*budget), None)


def write_report(root, jobs, seeds, levels, hf_budget, cost_budgets, reference, controls):
    traces = {key: ("archived", data["trace"]) for key, data in controls.items()}
    for job in jobs:
        folder = root / "runs" / job_name(job)
        if (folder / "result.json").is_file():
            traces[job] = ("new", read_json(folder / "checkpoint.json")["trace"])

    scenarios = [("fixed_hf", hf_budget, "")]
    scenarios.extend(("fixed_cost", budget, ratio) for budget in cost_budgets for ratio in RATIOS)
    pair_rows, summaries = [], []
    draws = np.random.default_rng(2403).integers(0, len(seeds), size=(20000, len(seeds)))
    for case in CASES:
        for level in levels:
            for axis, budget, ratio in scenarios:
                ratio_ticks = int(Decimal(ratio or "0")*COST_SCALE)
                key = dict(case=case, level=level, target_r2=LEVELS[level],
                           validation_r2=reference[case]["validation"][level]["validation_r2"],
                           axis=axis, budget=budget, lf_ratio=ratio, comparator=CONTROL)
                differences = []
                for seed in seeds:
                    bbot = traces.get((case, level, "BBOT", seed))
                    control = traces.get((case, None, CONTROL, seed))
                    if bbot is None or control is None:
                        continue
                    a = budget_value(bbot[1], budget, ratio_ticks)
                    b = budget_value(control[1], budget, ratio_ticks)
                    if a is None or b is None:
                        raise ValueError(f"Budget {budget} cannot cover initialization for {case}, {level}, {ratio}")
                    delta = a["simple_regret"] - b["simple_regret"]
                    differences.append(delta)
                    pair_rows.append(dict(key, seed=seed, delta=delta, bbot_regret=a["simple_regret"],
                                          comparator_regret=b["simple_regret"], bbot_hf=a["hf"], bbot_lf=a["lf"],
                                          comparator_hf=b["hf"], comparator_lf=b["lf"],
                                          bbot_cost=cost_ticks(a, ratio_ticks)/COST_SCALE,
                                          comparator_cost=cost_ticks(b, ratio_ticks)/COST_SCALE,
                                          comparator_source=control[0]))
                values = np.array(differences)
                lo = hi = None
                if len(values) == len(seeds) and len(seeds) > 1:
                    lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
                summaries.append(dict(key, pairs=len(values), expected_pairs=len(seeds),
                                      mean_delta=values.mean() if len(values) else None,
                                      median_delta=np.median(values) if len(values) else None,
                                      bbot_wins=int(np.sum(values < 0)), lo=lo, hi=hi))
    save_csv(root / "paired_by_seed.csv", PAIR_FIELDS, pair_rows)
    save_csv(root / "paired_summary.csv", SUMMARY_FIELDS, summaries)
    save_csv(root / "heatmap_data.csv", SUMMARY_FIELDS, (row for row in summaries if row["axis"] == "fixed_cost"))
