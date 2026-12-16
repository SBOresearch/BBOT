"""Run, resume or summarize the Section 4.2.2 LF information/cost experiment."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from hashlib import sha256

from runtime import source_files
from importlib.metadata import version
import multiprocessing as mp
import os
from pathlib import Path
import signal
import traceback

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
import numpy as np
from scipy.spatial.distance import pdist

import benchmarks as bench
import synthetic_core as core
from report import ARCHIVE, CONTROL, RATIOS, read_json, save_csv, write_report


ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(2026112001, 2026112021))
SMOKE_SEED = 2026112099
STATUS_FIELDS = ("case", "level", "method", "seed", "status", "stage", "step", "hf", "hf_budget",
                 "lf", "lf_budget", "simple_regret", "elapsed_s", "source", "run")
RESULT_FIELDS = ("case", "lf_bias", "method", "seed", "source", "hf", "lf", "simple_regret", "elapsed_s",
                 "restarts", "batches", "unconfirmed_solver_starts", "resumed_from_hf")


def matrix(seeds, levels, include_controls):
    for seed in seeds:
        for case in bench.CASES:
            if include_controls:
                yield case, None, CONTROL, seed
            for level in levels:
                yield case, level, "BBOT", seed


def archive_controls():
    archive = read_json(ARCHIVE)
    metadata = archive["metadata"]
    if (metadata["batch"], metadata["initial_hf"], metadata["budget"]) != (32, core.INITIAL_HF, 672):
        raise ValueError("Archived controls use different batch, initialization or budget settings.")
    sources = source_files(ROOT, "cost_grid")
    for filename, expected in metadata["optimizer_sha256"].items():
        if sha256(sources[filename].read_bytes()).hexdigest() != expected:
            raise ValueError(f"Optimizer file differs from archived control: {filename}. Use --rerun-control.")
    controls = {}
    for run in archive["runs"]:
        result = run["result"]
        case, seed = result["case"], result["seed"]
        dimension = bench.CASES[case][0]
        initial = core.sobol_points(core.INITIAL_HF, dimension, seed)
        np.testing.assert_array_equal(initial, run["initial_x"])
        np.testing.assert_allclose(bench.hf(case, initial), run["initial_y"], atol=1e-12, rtol=0)
        trace = run["trace"]
        assert result["method"] == CONTROL and result["hf"] == 672 and result["lf"] == 0
        assert [row["hf"] for row in trace] == list(range(32, 673, 32))
        assert all(row["lf"] == 0 for row in trace)
        assert trace[0]["best_hf"] == min(run["initial_y"]) and trace[-1]["best_hf"] == result["best_hf"]
        controls[case, None, CONTROL, seed] = run
    if set(controls) != {(case, None, CONTROL, seed) for case in bench.CASES for seed in SEEDS}:
        raise ValueError("Archived control coverage is incomplete.")
    return controls, metadata


@contextmanager
def output_lock(root):
    with (root / ".run.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def protocol(root, args, jobs, reference, batch, hf_budget, cost_budgets, provenance):
    files = source_files(ROOT, "cost_grid")
    if provenance:
        files[ARCHIVE.name] = ARCHIVE
    info = dict(mode=args.mode, batch=batch, initial_hf=core.INITIAL_HF, hf_budget=hf_budget,
                cost_budgets=list(cost_budgets), lf_ratios=list(RATIOS), jobs=[list(job) for job in jobs],
                calibration_seed=bench.REFERENCE_SEED, validation_seed=bench.VALIDATION_SEED,
                reference_n=bench.REFERENCE_N, reference=reference, control_archive=provenance,
                versions={package: version(package) for package in ("numpy", "scipy")},
                sha256={name: sha256(path.read_bytes()).hexdigest() for name, path in files.items()})
    path = root / "protocol.json"
    previous = read_json(path)
    if previous is not None and previous != info:
        raise ValueError("This output directory uses a different protocol or software environment.")
    if args.summarize_only and previous is None:
        raise ValueError("This output directory has no protocol. Start the experiment first.")
    core.save_json(path, info)
    rows = [dict(case=case, level=level, **stats) for case, item in reference.items()
            for level, stats in item["validation"].items()]
    save_csv(root / "lf_validation.csv", tuple(rows[0]), rows)


def setup_worker(event, batch):
    core.STOP_FLAG = event
    core.BATCH = batch
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def run_one(job, root, budget, reference):
    folder = root / "runs" / core.job_name(job)
    folder.mkdir(parents=True, exist_ok=True)
    status_path = folder / "status.json"
    checkpoint = folder / "checkpoint.json"
    existing = read_json(checkpoint, {})
    row = (existing.get("trace") or [{"stage": "initializing", "hf": 0, "lf": 0}])[-1]
    core.save_json(status_path, dict(row, status="running"))
    try:
        core.pause_if_requested()
        result = core.one_run(job, root, budget, reference)
        state = read_json(checkpoint)
        y, x, low = np.asarray(state["Y"]), np.asarray(state["X"]), np.asarray(state["LF"])
        case, level, method, seed = job
        design = core.sobol_points(core.INITIAL_HF, x.shape[1], seed)
        np.testing.assert_array_equal(x[:len(design)], design)
        np.testing.assert_allclose(y[:len(design)], bench.hf(case, design), rtol=0, atol=1e-12)
        assert (result["case"], result["lf_bias"], result["method"], result["seed"]) == job
        assert len(y) == result["hf"] == budget and len(low) == result["lf"] == (budget if level else 0)
        assert np.isfinite(y).all() and y.min() == result["best_hf"] and np.min(pdist(x)) > core.DUPLICATE_TOL
        if level:
            np.testing.assert_allclose(low, bench.lf(case, x, level, reference[case]), rtol=1e-12, atol=1e-10)
        core.save_json(folder / "result.json", dict(result, source="new"))
        (folder / "failure.json").unlink(missing_ok=True)
        status = "complete"
    except core.PauseRequested:
        status = "paused"
    except Exception:
        core.save_json(folder / "failure.json", {"error": traceback.format_exc()})
        status = "failed"
    latest = read_json(status_path, row)
    core.save_json(status_path, dict(latest, status=status))
    return status


def snapshot(root, jobs, controls, running, outcomes, budget):
    rows, results = [], []
    for job in jobs:
        case, level, method, seed = job
        folder = root / "runs" / core.job_name(job)
        result = read_json(folder / "result.json")
        current = read_json(folder / "status.json", {})
        status = "complete" if result else outcomes.get(job)
        if result:
            results.append(result)
        if status is None:
            status = "running" if job in running else "checkpointed" if current.get("hf", 0) else "queued"
        rows.append(dict(current, case=case, level=level or "HF-only", method=method, seed=seed, status=status,
                         hf_budget=budget, lf_budget=budget if level else 0, source="new", run=folder.name))
    counts = Counter(row["status"] for row in rows)
    message = f"{counts.pop('complete', 0)}/{len(jobs)} new runs complete"
    message += "".join(f" | {key}: {value}" for key, value in sorted(counts.items()))
    if controls:
        message += f" | {len(controls)} matched HF-only controls attached"
    for (case, _, method, seed), run in controls.items():
        rows.append(dict(run["trace"][-1], case=case, level="HF-only", method=method, seed=seed,
                         status="archived", hf_budget=budget, lf_budget=0, source="archived", run=""))
        results.append(dict(run["result"], source="archived"))
    lines = ["# Section 4.2.2 LF information and cost grid", "", message, "",
             "| Seed | Case | LF level | Method | Stage | HF | LF | Best HF | Status |",
             "|---|---|---|---|---|---:|---:|---:|---|"]
    for row in rows:
        value = f"{row['simple_regret']:.6g}" if "simple_regret" in row else "-"
        lines.append(f"| {row['seed']} | {row['case']} | {row['level']} | {row['method']} | "
                     f"{row.get('stage', '-')} | {row.get('hf', 0)}/{row['hf_budget']} | "
                     f"{row.get('lf', 0)}/{row['lf_budget']} | {value} | {row['status']} |")
    core.save_text(root / "progress.md", "\n".join(lines) + "\n")
    save_csv(root / "progress.csv", STATUS_FIELDS, rows)
    save_csv(root / "run_summary.csv", RESULT_FIELDS, results)
    return message


def launch(root, jobs, controls, budget, reference, workers, batch):
    context = mp.get_context("spawn")
    stop = context.Event()

    def pause(signum, frame):
        stop.set()
        print("Finishing the current batch before pausing.", flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, pause)
    queue = deque(job for job in jobs if not (root / "runs" / core.job_name(job) / "result.json").is_file())
    outcomes = {}
    print(snapshot(root, jobs, controls, (), outcomes, budget), flush=True)
    if not queue:
        return 0
    with ProcessPoolExecutor(max_workers=min(workers, len(queue)), mp_context=context,
                             initializer=setup_worker, initargs=(stop, batch)) as pool:
        pending = {}
        while pending or (queue and not stop.is_set()):
            while queue and len(pending) < workers and not stop.is_set():
                job = queue.popleft()
                pending[pool.submit(run_one, job, root, budget, reference)] = job
            complete, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in complete:
                job = pending.pop(future)
                try:
                    outcomes[job] = future.result()
                except Exception:
                    outcomes[job] = "failed"
                    folder = root / "runs" / core.job_name(job)
                    folder.mkdir(exist_ok=True, parents=True)
                    core.save_json(folder / "failure.json", {"error": traceback.format_exc()})
                print(outcomes[job].upper(), core.job_name(job), flush=True)
            snapshot(root, jobs, controls, pending.values(), outcomes, budget)
    if "failed" in outcomes.values():
        return 1
    return 130 if stop.is_set() else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent independent runs, one BLAS thread each.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rerun-control", action="store_true", help="Run the 40 HF-only controls from scratch.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true")
    action.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    formal = args.mode == "formal"
    seeds = SEEDS if formal else (SMOKE_SEED,)
    levels = tuple(bench.LEVELS) if formal else ("R2-0.15", "R2-0.96")
    batch, budget, cost_budgets = (32, 672, (320, 672)) if formal else (4, 56, (48, 56))
    controls, provenance = archive_controls() if formal and not args.rerun_control else ({}, None)
    jobs = list(matrix(seeds, levels, not controls))
    print(f"{args.mode}: {len(jobs)} new runs, {len(controls)} archived controls, q={batch}, "
          f"{core.INITIAL_HF} initial HF, {budget} max HF", flush=True)
    reference = bench.reference_info()
    if args.plan:
        print(f"New HF {budget*len(jobs):,} | New LF {budget*sum(job[2] == 'BBOT' for job in jobs):,}", flush=True)
        for case, item in reference.items():
            print(case, {key: round(item["validation"][key]["validation_r2"], 4) for key in levels}, flush=True)
        return 0
    root = (args.output or Path("results") / args.mode).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with output_lock(root):
        protocol(root, args, jobs, reference, batch, budget, cost_budgets, provenance)
        status = 0 if args.summarize_only else launch(root, jobs, controls, budget, reference, args.workers, batch)
        write_report(root, jobs, seeds, levels, budget, cost_budgets, reference, controls)
        return status


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
