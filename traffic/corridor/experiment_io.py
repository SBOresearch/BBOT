"""Shared checkpoint, progress and offline-validation routines."""
from contextlib import contextmanager
import csv
from io import StringIO
import json
import os
import signal

# Limit numerical libraries before importing NumPy, SciPy, or Torch.
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

import numpy as np
from scipy.stats import pearsonr, spearmanr

from run_io import save_json, save_text
from traffic import Traffic
import traffic_search as search
from turbo_lf_core import sobol_points
from turbo_lf_efficient import EfficientTurboGP

SEEDS = tuple(range(2026112001, 2026112021))
SMOKE_SEEDS = (2026112099,)
VALIDATION_SEED = 2402


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_csv(path, fields, rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    save_text(path, stream.getvalue())


@contextmanager
def output_lock(path):
    with path.open("a+b") as handle:
        if not path.stat().st_size:
            handle.write(b"1")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another launcher is running in this output directory") from exc
        yield


def validation_points(traffic, n):
    occupied = {traffic.key(x) for seed in (*SEEDS, *SMOKE_SEEDS)
                for x in sobol_points(traffic.initial, traffic.dim, seed)}
    points = []
    for x in sobol_points(1024, traffic.dim, VALIDATION_SEED):
        key = traffic.key(x)
        if key not in occupied:
            points.append(x)
            occupied.add(key)
            if len(points) == n:
                return points
    raise RuntimeError("Offline design has too few distinct OD vectors")


def offline_report(pairs, n):
    x = np.asarray([r["x"] for r in pairs])
    hf = np.asarray([r["hf_nrmse"] for r in pairs])
    lf = np.asarray([r["lf_nrmse"] for r in pairs])
    th, tl = (float(np.median([r[k] for r in pairs])) for k in ("hf_seconds", "lf_seconds"))
    report = {"pairs": n, "pearson": float(pearsonr(hf, lf).statistic),
              "spearman": float(spearmanr(hf, lf).statistic),
              "median_hf_seconds": th, "median_lf_seconds": tl, "lf_cost": tl / th}
    if n == 128:
        discrepancy = EfficientTurboGP(x[:96], hf[:96] - lf[:96]).fit()
        prediction = lf[96:] + discrepancy.predict_mean(x[96:])
        report.update(n_train=96, n_test=32, rmse_lf=float(np.sqrt(np.mean((lf[96:] - hf[96:]) ** 2))),
                      rmse_corrected=float(np.sqrt(np.mean((prediction - hf[96:]) ** 2))))
    return report


def validate(root, cases, n, tools, scratch, stop, title):
    base = root / "lf_validation"
    base.mkdir(exist_ok=True)
    reports = {}
    counts = {case: len(read_json(base / case / "pairs.json", [])) for case in cases}

    def update_progress(detail):
        counts_line = " | ".join(f"{case} {counts[case]}/{n}" for case in cases)
        total = f"{sum(counts.values())}/{len(cases) * n} paired evaluations complete"
        body = f"{total}\n\n{counts_line}\n\n{detail}\n"
        save_text(base / "progress.md", f"# Offline LF validation\n\n{body}")
        save_text(root / "progress.md", f"# {title}\n\n"
                  f"## Offline LF validation\n\n{body}\n"
                  "[Validation details](lf_validation/progress.md)\n")
        return counts_line

    update_progress("Loading validation checkpoints.")
    for case in cases:
        folder = base / case
        folder.mkdir(exist_ok=True)
        result_path = folder / "summary.json"
        pairs_path = folder / "pairs.json"
        pairs = read_json(pairs_path, [])
        report = read_json(result_path)
        if report is not None:
            assert len(pairs) == n and report["pairs"] == n
            reports[case] = report
            continue
        simulator = Traffic(case, tools, scratch)
        points = validation_points(simulator, n)
        detail = f"{case} is measuring HF and LF one pair at a time."
        update_progress(detail)
        for i, row in enumerate(pairs):
            np.testing.assert_array_equal(row["x"], points[i])
        for i in range(len(pairs), n):
            if stop.is_set():
                raise search.Paused()
            x = points[i]
            high, low = simulator.high(x), simulator.low(x)
            pairs.append({"index": i + 1, "x": x.tolist(), "od": simulator.key(x),
                          "hf_nrmse": high.value, "lf_nrmse": low.value,
                          "hf_seconds": high.seconds, "lf_seconds": low.seconds})
            save_json(pairs_path, pairs)
            counts[case] = len(pairs)
            msg = update_progress(detail)
            if (i + 1) % 8 == 0 or i + 1 == n:
                print(f"LF validation | {msg}", flush=True)
        update_progress(f"{case} is computing the LF validation report.")
        report = offline_report(pairs, n)
        save_json(result_path, report)
        reports[case] = report
    summary = base / "summary.json"
    save_json(summary, {**read_json(summary, {}), **reports})
    update_progress("Offline LF validation is complete.")
    return {case: report["lf_cost"] for case, report in reports.items()}


def init_worker(stop):
    search.STOP = stop
    signal.signal(signal.SIGINT, signal.SIG_IGN)
