"""Compare five BBOT variants on the four Section 4.2 benchmark settings."""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import csv
from hashlib import sha256

from runtime import source_files
from importlib.metadata import version
from io import StringIO
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time
import traceback

# These limits must be in place before importing NumPy or SciPy.
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

import numpy as np
from scipy.spatial.distance import pdist

import synthetic_core as core

CORE_FILES = ('gp.py', 'matern_gp.py', 'run_experiment.py', 'solver_utils.py', 'synthetic_core.py', 'turbo_lf_core.py', 'turbo_lf_efficient.py', 'turbo_lf_fullcov_update.py')
FORMAL_SEEDS = tuple(range(2026112001, 2026112021))
SMOKE_SEEDS = (2026112099,)
SUMMARY_COLUMNS = ("case", "lf_bias", "method", "seed", "initial_hf", "hf", "lf",
                   "charged_cost", "simple_regret", "best_hf", "elapsed_s", "step",
                   "batches", "restarts", "unconfirmed_solver_starts",
                   "reference_optimum", "best_normalized_input")
PROGRESS_COLUMNS = ("case", "lf_bias", "method", "seed", "status", "stage", "step",
                    "hf", "budget", "lf", "lf_budget", "charged_cost", "simple_regret", "elapsed_s", "run")



def job_list(seeds):
    return [(case, bias, method, seed)
            for seed in seeds
            for case in core.CASES
            for method in core.METHODS
            for bias in ((None,) if method == "BBOT-HF" else core.BIAS_LEVELS)]


def describe(root, mode, budget, seeds, reference):
    folder = Path(__file__).resolve().parent
    sources = source_files(folder, "synthetic")
    protocol = {
        "experiment": "BBOT PEI ablation, Section 4.2", "methods": list(core.METHODS), "mode": mode,
        "cases": {name: list(settings) for name, settings in core.CASES.items()},
        "initial_hf": core.INITIAL_HF, "hf_budget": budget,
        "batch": core.BATCH, "fidelity_slots_per_run": core.BATCH,
        "hf_cost": 1, "lf_cost": 0.1, "lf_budget": budget,
        "optimizer_seeds": list(seeds), "lf_bias_levels": list(core.BIAS_LEVELS),
        "trust_region": {"failure_rule": "ceil(max(4/q, dimension/q))",
                         "successes_before_doubling": 3, "initial_length": 0.8,
                         "min_length": 0.5 ** 7, "max_length": 1.6,
                         "relative_improvement_tolerance": 1e-3},
        "pei": {"methods": sorted(core.PEI_METHODS),
                "score": "updated EI multiplied by a Gaussian position penalty for each pending point",
                "scale": "fitted main GP ARD length scales, frozen within the batch"},
        "reference": {"n": core.REFERENCE_N, "seed": core.REFERENCE_SEED, "by_case": reference},
        "blas_threads_per_process": 1,
        "versions": {name: version(name) for name in ("numpy", "scipy")},
        "source_sha256": {name: sha256(sources[name].read_bytes()).hexdigest()
                          for name in CORE_FILES},
    }
    path = root / "protocol.json"
    previous = read_json(path)
    if previous is not None and previous != protocol:
        raise RuntimeError("Run configuration changed. Resume with the original package and mode, or use a new output directory.")
    core.save_json(path, protocol)
    core.save_json(root / "lf_reference.json", protocol["reference"])
    rows = []
    for case, (dimension, _, _, _) in core.CASES.items():
        design = core.sobol_points(core.REFERENCE_N, dimension, core.REFERENCE_SEED)
        truth = core.hf(case, design)
        scale = reference[case]["hf_sd"]
        small, large = (core.low(case, design, bias, scale) for bias in core.BIAS_LEVELS)
        rows.extend({"case": case, "sobol_index": i, "hf": h, "lf_lambda_0.25": s, "lf_lambda_1": g}
                    for i, (h, s, g) in enumerate(zip(truth, small, large)))
    save_csv(root / "lf_reference_pairs.csv", ("case", "sobol_index", "hf", "lf_lambda_0.25", "lf_lambda_1"), rows)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def save_csv(path, columns, rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, columns, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    core.save_text(path, stream.getvalue())


@contextmanager
def lock_output(root):
    # A process lock releases automatically if the launcher is killed.
    with (root / ".run.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another launcher is using {root}") from exc
        yield


def init_worker(stop):
    core.STOP_FLAG = stop
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def checked_result(job, folder, budget, result):
    case, bias, method, seed = job
    state = read_json(folder / "checkpoint.json")
    points, values = np.asarray(state["X"]), np.asarray(state["Y"])
    trace = state["trace"]
    initial = core.sobol_points(core.INITIAL_HF, points.shape[1], seed)
    np.testing.assert_array_equal(points[:core.INITIAL_HF], initial)
    np.testing.assert_allclose(values[:core.INITIAL_HF], core.hf(case, initial), rtol=0, atol=1e-12)
    hf, lf = result["hf"], result["lf"]
    assert len(points) == len(values) == hf <= budget
    assert np.all(np.isfinite(values)) and pdist(points).min() > core.DUPLICATE_TOL
    assert (result["case"], result["lf_bias"], result["method"], result["seed"]) == job
    assert float(values.min()) == result["best_hf"]
    assert trace[-1]["hf"] == hf and trace[-1]["lf"] == lf
    assert trace[0]["hf"] == core.INITIAL_HF
    assert np.all(np.diff([row["charged_cost"] for row in trace]) > 0)
    assert np.all(np.diff([row["simple_regret"] for row in trace]) <= 0)
    assert np.all(np.diff([row["hf"] for row in trace]) <= core.BATCH)
    assert method in core.METHODS and hf == budget and len(state["LF"]) == lf
    expected_lf = 0 if method == "BBOT-HF" else budget
    assert lf == expected_lf and trace[0]["lf"] == min(core.INITIAL_HF, expected_lf)
    if expected_lf:
        np.testing.assert_allclose(state["LF"][:core.INITIAL_HF],
                                   core.low(case, initial, bias, core.reference_info()[case]["hf_sd"]),
                                   rtol=0, atol=1e-12)
    assert trace[-1]["charged_cost"] == (10 * hf + lf) / 10
    return {**result, "step": trace[-1]["step"], "charged_cost": trace[-1]["charged_cost"]}


def run_one(job, root, budget, reference):
    folder = root / "runs" / core.job_name(job)
    folder.mkdir(parents=True, exist_ok=True)
    status_path = folder / "status.json"
    result_path = folder / "result.json"
    state = read_json(folder / "checkpoint.json", {})
    row = state["trace"][-1] if state.get("trace") else {"stage": "initializing", "hf": 0, "lf": 0}
    core.save_json(status_path, {**row, "status": "running", "budget": budget})
    try:
        core.pause_if_requested()
        result = core.one_run(job, root, budget, reference)
        result = checked_result(job, folder, budget, result)
        current = read_json(status_path, row)
        core.save_json(result_path, result)
        core.save_json(status_path, {**current, "status": "complete"})
        (folder / "failure.json").unlink(missing_ok=True)
        return "complete", result
    except core.PauseRequested:
        current = read_json(status_path, row)
        core.save_json(status_path, {**current, "status": "paused"})
        return "paused", None
    except Exception:
        current = read_json(status_path, row)
        result_path.unlink(missing_ok=True)
        error = traceback.format_exc()
        core.save_json(folder / "failure.json", {"error": error})
        core.save_json(status_path, {**current, "status": "failed"})
        return "failed", error


def snapshot(root, jobs, budget, outcomes, active):
    rows = []
    for job in jobs:
        case, bias, method, seed = job
        name = core.job_name(job)
        saved = read_json(root / "runs" / name / "status.json", {})
        if job in outcomes:
            status = outcomes[job][0]
        elif job in active:
            status = "running"
        elif saved.get("hf", 0):
            status = "checkpointed"
        else:
            status = "queued"
        rows.append({**saved, "case": case, "lf_bias": bias if bias is not None else "HF-only",
                     "method": method, "seed": seed, "budget": budget,
                     "lf_budget": 0 if method == "BBOT-HF" else budget,
                     "status": status, "run": name})
    save_csv(root / "progress.csv", PROGRESS_COLUMNS, rows)
    counts = {key: sum(row["status"] == key for row in rows)
              for key in ("complete", "running", "failed", "paused", "checkpointed", "queued")}
    header = (f"Complete {counts['complete']}/{len(jobs)} | Running {counts['running']} | "
              f"Failed {counts['failed']} | Paused {counts['paused'] + counts['checkpointed']} | "
              f"Queued {counts['queued']}")
    lines = ["# BBOT PEI ablation | Section 4.2", "", header, "",
             "| Seed | Function | LF | Method | Stage / step | HF | LF calls | Cost | Best regret | Status |",
             "|---|---|---|---|---|---:|---:|---:|---:|---|"]
    for row in rows:
        regret = f"{row['simple_regret']:.7g}" if "simple_regret" in row else "-"
        lf = f"{row.get('lf', 0)}/{budget}" if row['lf_budget'] else row.get('lf', 0)
        lines.append(f"| {row['seed']} | {row['case']} | {row['lf_bias']} | {row['method']} | "
                     f"{row.get('stage', '-')} / {row.get('step', '-')} | {row.get('hf', 0)}/{budget} | "
                     f"{lf} | {row.get('charged_cost', '-')} | {regret} | {row['status']} |")
    per_setting = []
    for case in core.CASES:
        for bias in ("HF-only", *core.BIAS_LEVELS):
            group = [row for row in rows if row["case"] == case and row["lf_bias"] == bias]
            complete = sum(row["status"] == "complete" for row in group)
            running = sum(row["status"] == "running" for row in group)
            failed = sum(row["status"] == "failed" for row in group)
            per_setting.append(f"- {case}, LF setting {bias}: {complete}/{len(group)} complete, "
                               f"{running} running, {failed} failed")
    overview = ["# BBOT PEI ablation | Section 4.2", "", header, "", *per_setting, ""]
    core.save_text(root / "progress.md", "\n".join(overview + lines[4:]) + "\n")
    save_csv(root / "summary.csv", SUMMARY_COLUMNS,
             [outcomes[job][1] for job in jobs if outcomes.get(job, (None,))[0] == "complete"])
    return header


def launch(root, jobs, budget, reference, workers, selected_seeds):
    outcomes = {}
    for job in jobs:
        folder = root / "runs" / core.job_name(job)
        result = read_json(folder / "result.json")
        if result is not None:
            outcomes[job] = ("complete", checked_result(job, folder, budget, result))
    selected_jobs = [job for job in jobs if job[3] in selected_seeds]
    remaining = [job for job in selected_jobs if job not in outcomes]
    queued = deque(remaining)
    context = mp.get_context("spawn")
    stop = context.Event()

    def stop_launching(signum, frame):
        if not stop.is_set():
            print("Stopping after the active round or evaluation event saves its checkpoint.", flush=True)
            stop.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop_launching)
    print(snapshot(root, jobs, budget, outcomes, set()), flush=True)
    last_report = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=init_worker,
                             initargs=(stop,)) as pool:
        pending = {}
        while pending or (not stop.is_set() and queued):
            while not stop.is_set() and len(pending) < workers and queued:
                job = queued.popleft()
                pending[pool.submit(run_one, job, root, budget, reference)] = job
            if not pending:
                break
            done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
                try:
                    status, result = future.result()
                except Exception:
                    status, result = "failed", traceback.format_exc()
                outcomes[job] = status, result
                detail = f"regret={result['simple_regret']:.7g}" if status == "complete" else ""
                print(f"{status.upper()} {core.job_name(job)} {detail}", flush=True)
            header = snapshot(root, jobs, budget, outcomes, set(pending.values()))
            if time.monotonic() - last_report >= 30:
                print(header, flush=True)
                last_report = time.monotonic()
    print(snapshot(root, jobs, budget, outcomes, set()), flush=True)
    failures = {core.job_name(job): value for job, (status, value) in outcomes.items() if status == "failed"}
    if failures:
        core.save_json(root / "failures.json", failures)
        return 1
    (root / "failures.json").unlink(missing_ok=True)
    return 0 if all(outcomes.get(job, ("",))[0] == "complete" for job in selected_jobs) else 130


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=8, help="Concurrent independent optimizer runs.")
    parser.add_argument("--seed-count", type=int, help="Use only this many of the formal seeds (in order).")
    parser.add_argument("--plan", action="store_true", help="Print the run matrix and reference correlations.")
    args = parser.parse_args()
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        parser.error("worker count must be positive and at most 61 on Windows")
    if args.output is None and not args.plan:
        parser.error("--output is required for an experiment")
    if args.seed_count is not None and (args.mode != "formal" or not 1 <= args.seed_count <= len(FORMAL_SEEDS)):
        parser.error("--seed-count requires formal mode and a value between 1 and 20")
    budget, seeds = (672, FORMAL_SEEDS) if args.mode == "formal" else (64, SMOKE_SEEDS)
    selected_seeds = seeds[:args.seed_count]
    jobs = job_list(seeds)
    selected = job_list(selected_seeds)
    reference = core.reference_info()
    print(f"{args.mode}: {len(selected)}/{len(jobs)} runs selected, q={core.BATCH}, initial HF={core.INITIAL_HF}, "
          f"HF cap={budget}, LF cap={budget} for HF/LF variants and 0 for BBOT-HF", flush=True)
    for method in core.METHODS:
        print(f"{method:16s} {sum(job[2] == method for job in selected):3d} runs", flush=True)
    for case, data in reference.items():
        for bias, stats in data["lf_agreement"].items():
            print(f"{case:13s} lambda={bias:4s} Pearson={stats['pearson']:.6f} "
                  f"Spearman={stats['spearman']:.6f}", flush=True)
    if args.plan:
        return 0
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with lock_output(root):
        describe(root, args.mode, budget, seeds, reference)
        return launch(root, jobs, budget, reference, args.workers, selected_seeds)


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
