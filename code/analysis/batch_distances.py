"""Reproduce the within-batch OD distance comparisons in Section 5.3.1."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist


RESULTS = Path(__file__).resolve().parents[2] / "results"
SEEDS = tuple(range(2026112001, 2026112021))
METHODS = {"BBOT-cLF": "BBOT-mean", "BBOT": "BBOT"}
METRICS = ("mean_pairwise_distance", "mean_minimum_pairwise_distance")


def run_distances(checkpoint):
    data = json.loads(checkpoint.read_text(encoding="utf-8"))
    inputs = np.asarray(data["X"])
    if not np.all((0 <= inputs) & (inputs <= 1)):
        raise ValueError(f"Expected normalized inputs in {checkpoint}")
    batches = []
    for previous, current in zip(data["trace"], data["trace"][1:]):
        if current["stage"] != "batch":
            continue
        batch = inputs[previous["hf"]:current["hf"]]
        if len(batch) >= 2:
            distances = pdist(batch, metric="euclidean")
            batches.append((float(distances.mean()), float(distances.min())))
    if not batches:
        raise ValueError(f"No eligible acquisition batches in {checkpoint}")
    return len(batches), np.mean(batches, axis=0)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    runs = args.results / "traffic_corridor" / "runs"
    output = args.results / "traffic_ablation"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    values = {}
    for method, name in METHODS.items():
        measures = []
        for seed in SEEDS:
            checkpoint = runs / f"{seed}_2corridor_{name}_q32_standard" / "checkpoint.json"
            count, average = run_distances(checkpoint)
            rows.append((method, seed, count, *average))
            measures.append(average)
        values[method] = np.asarray(measures)
    write_csv(output / "batch_distances_by_seed.csv", ("method", "seed", "batches", *METRICS), rows)
    reference, full = values["BBOT-cLF"], values["BBOT"]
    differences = full - reference
    draws = np.random.default_rng(42023).integers(0, len(SEEDS), size=(20_000, len(SEEDS)))
    low, high = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975], axis=0)
    summary = zip(METRICS, reference.mean(axis=0), full.mean(axis=0), differences.mean(axis=0), low, high)
    write_csv(output / "batch_distances_summary.csv",
              ("metric", "BBOT-cLF", "BBOT", "paired_mean_increase", "ci_low", "ci_high"), summary)


if __name__ == "__main__":
    main()
