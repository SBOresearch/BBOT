"""Summarize the checkpoints released to the traffic optimizers."""
from collections import defaultdict
import csv

import numpy as np

from experiment_io import read_json, write_csv

SETTING_FIELDS = ("case", "method", "q", "lf_configuration")


def report_curves(root, section, jobs, counts):
    by_case = defaultdict(lambda: defaultdict(list))
    for setting, seed in jobs:
        folder = setting.folder(root, seed)
        if not (folder / "result.json").exists():
            continue
        with (folder / "trace.csv").open(encoding="utf-8", newline="") as file:
            records = list(csv.DictReader(file))
        keys = ("hf", "charged_cost", "elapsed_s", "best_hf")
        trace = {key: np.array([float(row[key]) for row in records]) for key in keys}
        by_case[setting.case][setting].append((seed, trace))

    rows, reached_rows = [], []
    for case, settings in by_case.items():
        initial, cap = counts[case]
        hf_checkpoints = np.array([*range(initial, cap, 32), cap])
        traces = [trace for runs in settings.values() for _, trace in runs]
        first_time = max(t["elapsed_s"][0] for t in traces)
        final_time = max(t["elapsed_s"][-1] for t in traces)
        time_checkpoints = np.unique(np.geomspace(first_time, final_time, 60))
        # HF-equivalent checkpoints stop at the common HF-only cost cap.
        cost_checkpoints = hf_checkpoints.astype(float)
        axes = (("hf", hf_checkpoints), ("charged_cost", cost_checkpoints),
                ("elapsed_s", time_checkpoints))
        for setting, runs in settings.items():
            label = {"case": case, "method": setting.method, "q": setting.q,
                     "lf_configuration": setting.lf}
            for axis, checkpoints in axes:
                for checkpoint in checkpoints:
                    outcomes = []
                    for _, trace in runs:
                        index = trace[axis].searchsorted(checkpoint, side="right") - 1
                        if index >= 0:
                            outcomes.append(trace["best_hf"][index])
                    if not outcomes:
                        continue
                    low, middle, high = np.quantile(outcomes, (0.25, 0.5, 0.75))
                    rows.append({**label, "axis": axis, "checkpoint": checkpoint,
                                 "completed_runs": len(runs), "available_runs": len(outcomes),
                                 "median_nrmse": middle, "q25_nrmse": low, "q75_nrmse": high})
            if section == "4.3":
                for seed, trace in runs:
                    for hf in hf_checkpoints:
                        index = trace["hf"].searchsorted(hf, side="left")
                        if index < len(trace["hf"]):
                            reached_rows.append({**label, "seed": seed, "requested_hf": hf,
                                                 "released_hf": int(trace["hf"][index]),
                                                 "elapsed_s": trace["elapsed_s"][index]})
    suffix = section.replace(".", "_")
    write_csv(root / f"curves_{suffix}.csv", (*SETTING_FIELDS, "axis", "checkpoint",
              "completed_runs", "available_runs", "median_nrmse", "q25_nrmse", "q75_nrmse"), rows)
    if section == "4.3":
        write_csv(root / "time_to_hf_4_3.csv", (*SETTING_FIELDS, "seed", "requested_hf",
                  "released_hf", "elapsed_s"), reached_rows)


def report_paired(root, filename, jobs, contrasts):
    by_case = defaultdict(lambda: defaultdict(dict))
    for setting, seed in jobs:
        result = read_json(setting.folder(root, seed) / "result.json")
        if result is not None:
            by_case[setting.case][seed][setting.method] = result["best_hf"]
    rows = []
    rng = np.random.default_rng(20261120)
    for case, by_seed in by_case.items():
        for method, control in contrasts:
            differences = np.array([x[method] - x[control] for x in by_seed.values()
                                    if method in x and control in x])
            if not len(differences):
                continue
            low, high = None, None
            if len(differences) > 1:
                sampled = rng.choice(differences, size=(20_000, len(differences)), replace=True)
                low, high = np.quantile(sampled.mean(axis=1), (0.025, 0.975))
            rows.append({"case": case, "method": method, "control": control, "paired_seeds": len(differences),
                         "mean_difference": differences.mean(), "median_difference": np.median(differences),
                         "ci_95_low": low, "ci_95_high": high})
    write_csv(root / filename, ("case", "method", "control", "paired_seeds", "mean_difference",
              "median_difference", "ci_95_low", "ci_95_high"), rows)
