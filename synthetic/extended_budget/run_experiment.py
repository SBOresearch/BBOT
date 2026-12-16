"""Continue the paired Rastrigin-20 trajectories from 672 completed HF calls."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from csv import DictWriter
from hashlib import sha256

from runtime import source_files
from importlib.metadata import version
from io import StringIO
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import traceback
from zipfile import ZipFile

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
import numpy as np

import figure2_core
import grid_core


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "starting_checkpoints.zip"
CASE = "Rastrigin-20"
BBOT, CONTROL = "BBOT", "BBOT-HF-penalty"
SETTINGS = {BBOT: (figure2_core, 1.0, "BBOT-mean-PEI"), CONTROL: (grid_core, None, CONTROL)}
SEEDS = tuple(range(2026112001, 2026112021))
CHECKPOINTS = (500, 672, 768, 1024)
RATIOS = (25, 50, 75, 100)
VERSIONS = {"numpy": "1.26.4", "scipy": "1.13.1"}


def job_for(seed, method):
    core, bias, algorithm = SETTINGS[method]
    job = (CASE, bias, algorithm, seed)
    return core, job, core.job_name(job)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def initialize(root, jobs, limit, reference):
    protocol = dict(hf_budget=limit, batch=32, initial_hf=32, case=CASE, jobs=jobs,
                    spearman=reference[CASE]["lf_agreement"]["1.0"]["spearman"],
                    fixed_hf=list(CHECKPOINTS), fixed_cost=list(CHECKPOINTS),
                    ratios=[ratio / 1000 for ratio in RATIOS], versions=VERSIONS,
                    sha256={name: sha256(path.read_bytes()).hexdigest()
                            for name, path in sorted({ARCHIVE.name: ARCHIVE, **source_files(ROOT, "synthetic")}.items())})
    manifest = root / "protocol.json"
    if manifest.exists():
        if read(manifest) != protocol:
            raise ValueError("Choose a new output directory for a different protocol.")
    else:
        figure2_core.save_json(manifest, protocol)
    with ZipFile(ARCHIVE) as archive:
        provenance = json.loads(archive.read("provenance.json"))
        for seed, method in jobs:
            _, _, name = job_for(seed, method)
            folder = root / "runs" / name
            folder.mkdir(parents=True, exist_ok=True)
            state_path = folder / "checkpoint.json"
            if not state_path.exists():
                raw = archive.read(f"{name}.json")
                if sha256(raw).hexdigest() != provenance[name]["sha256"]:
                    raise ValueError(f"Invalid archived checkpoint for {name}")
                figure2_core.save_json(state_path, json.loads(raw))


def setup(event):
    figure2_core.STOP_FLAG = grid_core.STOP_FLAG = event
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def run_one(root, seed, method, limit, reference):
    core, job, name = job_for(seed, method)
    folder = root / "runs" / name
    end = folder / "result.json"
    if end.exists():
        return "complete"
    try:
        core.pause_if_requested()
        result = core.one_run(job, root, limit, reference)
        state = read(folder / "checkpoint.json")
        assert result["hf"] == limit and result["lf"] == (limit if method == BBOT else 0)
        assert tuple(row["hf"] for row in state["trace"]) == tuple(range(32, limit + 1, 32))
        assert state["trace"][-1]["simple_regret"] == min(state["Y"])
        figure2_core.save_json(end, dict(result, reported_method=method, archived_hf=672))
        (folder / "failure.json").unlink(missing_ok=True)
        return "complete"
    except core.PauseRequested:
        return "paused"
    except Exception:
        figure2_core.save_json(folder / "failure.json", {"error": traceback.format_exc()})
        return "failed"


def save_csv(path, rows):
    if not rows:
        return
    stream = StringIO()
    writer = DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    figure2_core.save_text(path, stream.getvalue())


def progress(root, jobs, status, limit):
    rows = []
    for seed, method in jobs:
        _, _, name = job_for(seed, method)
        folder = root / "runs" / name
        path = folder / "status.json"
        latest = read(path) if path.exists() else read(folder / "checkpoint.json")["trace"][-1]
        label = "complete" if (folder / "result.json").exists() else status.get((seed, method), "queued")
        rows.append(dict(seed=seed, method=method, status=label, hf=latest["hf"], hf_budget=limit,
                         lf=latest["lf"], best_hf=latest["best_hf"]))
    count = sum(row["status"] == "complete" for row in rows)
    save_csv(root / "progress.csv", rows)
    lines = [f"# Rastrigin-20 extended budget experiment", "", f"{count}/{len(rows)} runs complete.", "",
             "| Seed | Method | Status | HF | LF | Best HF |", "|---|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append("| {seed} | {method} | {status} | {hf}/{hf_budget} | {lf} | {best_hf:.4f} |".format(**row))
    figure2_core.save_text(root / "progress.md", "\n".join(lines) + "\n")


def launch(root, jobs, limit, reference, workers):
    ctx = mp.get_context("spawn")
    stop = ctx.Event()

    def pause(signum, frame):
        stop.set()
        print("Pausing at batch checkpoints.", flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, pause)
    pending_jobs = [job for job in jobs if not (root / "runs" / job_for(*job)[2] / "result.json").exists()]
    progress(root, jobs, {}, limit)
    if not pending_jobs:
        return 0
    from collections import deque
    queue = deque(pending_jobs)
    actions, status = {}, {}
    with ProcessPoolExecutor(max_workers=min(workers, len(queue)), mp_context=ctx,
                             initializer=setup, initargs=(stop,)) as pool:
        while actions or (queue and not stop.is_set()):
            while queue and len(actions) < workers and not stop.is_set():
                job = queue.popleft()
                actions[pool.submit(run_one, root, *job, limit, reference)] = job
                status[job] = "running"
            if not actions:
                break
            done, _ = wait(actions, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                job = actions.pop(future)
                status[job] = future.result()
                print(*job, status[job], flush=True)
            progress(root, jobs, status, limit)
    return 1 if "failed" in status.values() else 130 if stop.is_set() else 0


def report(root, seeds):
    traces = {}
    for seed in seeds:
        for method in SETTINGS:
            _, _, name = job_for(seed, method)
            folder = root / "runs" / name
            if not (folder / "result.json").is_file():
                return
            traces[seed, method] = read(folder / "checkpoint.json")["trace"]
    draws = np.random.default_rng(2403).integers(0, len(seeds), (20000, len(seeds)))
    pairs, summary = [], []
    limit = min(trace[-1]["hf"] for trace in traces.values())
    for budget in CHECKPOINTS:
        if budget > limit:
            continue
        for charge in (0, *RATIOS):
            def value(seed, method):
                return next(row for row in reversed(traces[seed, method])
                            if 1000 * row["hf"] + charge * row["lf"] <= budget * 1000)

            setting = dict(axis="fixed_hf" if charge == 0 else "fixed_cost", budget=budget,
                           lf_over_hf=charge / 1000 if charge else "")
            a, b = zip(*[(value(seed, BBOT), value(seed, CONTROL)) for seed in seeds])
            ma, mb = (np.asarray([row["simple_regret"] for row in rows]) for rows in (a, b))
            delta = ma - mb
            relative = 100 * delta[draws].mean(1) / mb[draws].mean(1)
            lo, hi = np.quantile(delta[draws].mean(1), [0.025, 0.975])
            rlo, rhi = np.quantile(relative, [0.025, 0.975])
            summary.append(dict(setting, pairs=len(seeds), bbot_hf=a[0]["hf"], control_hf=b[0]["hf"],
                                bbot_mean=ma.mean(), control_mean=mb.mean(), mean_delta=delta.mean(),
                                ci_lo=lo if len(seeds) > 1 else "", ci_hi=hi if len(seeds) > 1 else "",
                                relative_pct=100 * delta.mean() / mb.mean(),
                                relative_lo=rlo if len(seeds) > 1 else "", relative_hi=rhi if len(seeds) > 1 else "",
                                bbot_wins=int(np.count_nonzero(delta < 0))))
            assert len({row["hf"] for row in a}) == len({row["hf"] for row in b}) == 1
            for seed, lf, hf, diff in zip(seeds, a, b, delta):
                pairs.append(dict(setting, seed=seed, bbot_hf=lf["hf"], bbot_lf=lf["lf"], control_hf=hf["hf"],
                                  bbot_regret=lf["simple_regret"], control_regret=hf["simple_regret"], delta=diff))
    save_csv(root / "paired_summary.csv", summary)
    save_csv(root / "paired_by_seed.csv", pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Continue one pair by one batch to 704 HF.")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        parser.error("Use at least one worker and at most 61 on Windows.")
    seeds, limit = ((SEEDS[0],), 704) if args.smoke else (SEEDS, 1024)
    jobs = [[seed, method] for seed in seeds for method in SETTINGS]
    versions = {package: version(package) for package in VERSIONS}
    if versions != VERSIONS:
        raise ValueError(f"Expected {VERSIONS}, found {versions}. Install requirements.txt.")
    reference = figure2_core.reference_info()
    rho = reference[CASE]["lf_agreement"]["1.0"]["spearman"]
    assert abs(rho - 0.7561242473943228) < 1e-12
    print(f"Rastrigin-20, Spearman={rho:.6f}, q=32, {len(jobs)} runs, 672 to {limit} HF.", flush=True)
    if args.plan:
        return 0
    root = (args.output or Path("results") / ("smoke" if args.smoke else "formal")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a+b") as lock:
        lock.write(b"0")
        lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initialize(root, jobs, limit, reference)
        status = launch(root, list(map(tuple, jobs)), limit, reference, args.workers)
        report(root, seeds)
        return status


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
