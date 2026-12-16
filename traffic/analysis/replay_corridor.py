"""Replay the archived 2corridor BBOT prefixes with the original GP implementation."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
from hashlib import sha256

from runtime import source_files
from pathlib import Path
import json
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "corridor"
DATA = HERE.parent / "data"
ARCHIVE = DATA / "traffic_corridor"
SEEDS = tuple(range(2026112001, 2026112021))
STAGES = ((20, 119), (120, 219), (220, 319))
POSITIONS = ((1, 8), (9, 16), (17, 24), (25, 32))
sys.path.insert(0, str(ORIGINAL))
from turbo_lf_efficient import EfficientTurboGP


def replay(seed, checkpoint):
    x, y, lf = (np.asarray(checkpoint[k]) for k in ("X", "Y", "Y_low"))
    np.testing.assert_array_equal(x, checkpoint["X_low"])
    previous = active = 0
    objective_theta = discrepancy_theta = None
    discrepancy_noise = 1e-5
    rows, ranks = [], []
    for trace in checkpoint["trace"]:
        end = trace["hf"]
        assert end > previous and end == trace["lf"]
        stage = trace["stage"]
        if stage == "restart":
            active = previous
            objective_theta = discrepancy_theta = None
            discrepancy_noise = 1e-5
        elif stage == "batch":
            train = slice(active, previous)
            temp = EfficientTurboGP(x[train], y[train], theta=objective_theta).fit()
            discrepancy = EfficientTurboGP(x[train], y[train]-lf[train],
                                            theta=discrepancy_theta, noise_start=discrepancy_noise).fit()
            objective_theta = temp.theta.copy()
            discrepancy_theta, discrepancy_noise = discrepancy.theta.copy(), discrepancy.learned_noise
            observation_noise = temp.learned_noise * temp.scale**2
            corrected_batch = []
            for index in range(previous, end):
                point = x[index]
                mean = float(temp.predict_mean(point)[0])
                corrected = float(lf[index] + discrepancy.predict_mean(point)[0])
                # Only the contemporaneously available LF response enters the temporary GP.
                temp.append(point, corrected, observation_noise)
                error_gp, error_corrected = abs(mean-y[index]), abs(corrected-y[index])
                rows.append(dict(seed=seed, hf_at_batch_start=previous, batch_size=end-previous,
                                 position=index-previous+1, hf=y[index], raw_lf=lf[index],
                                 objective_gp=mean, corrected_lf=corrected,
                                 abs_error_gp=error_gp, abs_error_corrected=error_corrected,
                                 corrected_wins=int(error_corrected < error_gp),
                                 tied=int(error_corrected == error_gp)))
                corrected_batch.append(corrected)
            hf_batch, lf_batch = y[previous:end], lf[previous:end]
            if len(hf_batch) >= 3 and min(np.ptp(hf_batch), np.ptp(lf_batch), np.ptp(corrected_batch)) > 0:
                ranks.append([spearmanr(hf_batch, lf_batch).statistic,
                              spearmanr(hf_batch, corrected_batch).statistic])
        else:
            assert stage == "initial" and previous == 0 and end == 20
        previous = end
    assert previous == 320 and active == checkpoint["active_start"]
    inputs = np.array([[r[name] for name in ("hf", "raw_lf", "corrected_lf", "objective_gp")] for r in rows])
    rmse = np.sqrt(np.mean((inputs[:, 1:] - inputs[:, :1])**2, axis=0))
    theta_gap = {}
    for name, theta in (("theta", objective_theta), ("delta_theta", discrepancy_theta)):
        assert (theta is None) == (checkpoint[name] is None)
        theta_gap[name] = float(np.max(abs(theta-checkpoint[name]))) if theta is not None else 0.0
    return rows, dict(seed=seed, rmse=rmse.tolist(), ranks=np.mean(ranks, axis=0).tolist(),
                      theta_gap=theta_gap)


def interval(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def win_stats(rows, selected, draws):
    counts = Counter()
    wins = Counter()
    ties = 0
    for r in rows:
        if selected(r):
            counts[r["seed"]] += 1
            wins[r["seed"]] += r["corrected_wins"]
            ties += r["tied"]
    n, w = (np.array([c[s] for s in SEEDS]) for c in (counts, wins))
    return dict(points=int(n.sum()), wins=int(w.sum()), ties=ties, fraction=float(w.sum()/n.sum()),
                interval=interval(w[draws].sum(axis=1)/n[draws].sum(axis=1)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for replay outputs")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    rows, runs = [], []
    protocol = json.loads((ARCHIVE / "protocol.json").read_text(encoding="utf-8"))
    sources = source_files(ORIGINAL, "traffic")
    for name in ("gp.py", "matern_gp.py", "turbo_lf_core.py", "turbo_lf_efficient.py", "traffic_search.py"):
        assert sha256(sources[name].read_bytes()).hexdigest() == protocol["source_sha256"][name]
    for seed in SEEDS:
        checkpoint = ARCHIVE / "runs" / f"{seed}_2corridor_BBOT_q32_standard" / "checkpoint.json"
        points, run = replay(seed, json.loads(checkpoint.read_text(encoding="utf-8")))
        rows.extend(points)
        runs.append(run)
        print(seed, len(points), run["rmse"], run["theta_gap"], flush=True)
    assert len(rows) == 5968
    rmse = np.array([r["rmse"] for r in runs])
    rank = np.array([r["ranks"] for r in runs])
    legacy = json.loads((DATA / "feedback_replay/reference_rmse_check.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(rmse[:, :2], [r["rmse"] for r in legacy["runs"]], atol=1e-6)
    np.testing.assert_allclose(rank, [r["ranks"] for r in legacy["runs"]], atol=1e-6)
    draws = np.random.default_rng(530).integers(0, len(SEEDS), size=(20000, len(SEEDS)))
    diff = rmse[:, 1]-rmse[:, 2]
    summary = dict(runs=runs, mean_rmse=rmse.mean(axis=0).tolist(),
                   mean_ranks=rank.mean(axis=0).tolist(),
                   corrected_minus_gp_rmse=float(diff.mean()),
                   corrected_minus_gp_interval=interval(diff[draws].mean(axis=1)),
                   corrected_gp_run_wins=int((diff < 0).sum()),
                   overall=win_stats(rows, lambda r: True, draws))
    for name, bounds, field in (("stage", STAGES, "hf_at_batch_start"),
                                ("position", POSITIONS, "position")):
        summary[name] = {f"{lo}-{hi}": win_stats(rows, lambda r: lo <= r[field] <= hi, draws)
                         for lo, hi in bounds}
        assert sum(r["points"] for r in summary[name].values()) == len(rows)
    with (output / "online_points.csv").open("w", newline="", encoding="utf-8") as f:
        writer = DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "online_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()

