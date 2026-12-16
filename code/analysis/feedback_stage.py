"""Reproduce the corridor replay summaries from the archived paired outputs."""
from pathlib import Path
from collections import defaultdict
import csv
import math
import statistics

source = Path(__file__).resolve().parents[2] / "results/feedback_replay/online_points.csv"
stages = {s: defaultdict(list) for s in ("Early", "Middle", "Late", "Overall")}
with source.open(newline="", encoding="utf-8") as rows:
    for row in csv.DictReader(rows):
        start = int(row["hf_at_batch_start"])
        stage = "Early" if start < 116 else "Middle" if start < 212 else "Late"
        values = tuple(float(row[key]) for key in ("hf", "raw_lf", "corrected_lf", "objective_gp"))
        stages[stage][row["seed"]].append(values)
        stages["Overall"][row["seed"]].append(values)
print("stage,points,median_hf,median_raw_lf,median_corrected_lf,rmse_raw_lf,rmse_corrected_lf,rmse_objective_gp")
for stage, runs in stages.items():
    assert len(runs) == 20
    rows = [row for run in runs.values() for row in run]
    medians = [statistics.median(col) for col in list(zip(*rows))[:3]]
    rmse = [statistics.mean(math.sqrt(statistics.mean((row[i] - row[0])**2 for row in run))
                            for run in runs.values()) for i in (1, 2, 3)]
    print(",".join([stage, str(len(rows)), *(f"{n:.3f}" for n in medians), *(f"{n:.4f}" for n in rmse)]))
