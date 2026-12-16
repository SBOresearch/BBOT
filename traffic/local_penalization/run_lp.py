"""Run the LP baseline on the two archived BO4Mob traffic benchmarks."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256

from runtime import source_files
from importlib.metadata import version
import multiprocessing as mp
from pathlib import Path
import signal
from statistics import median
import traceback

# Import first so the workers use one numerical-library thread each.
from experiment_io import SEEDS, SMOKE_SEEDS, init_worker, output_lock, read_json, write_csv
from run_io import save_json, save_text
from traffic import CASES, SIM_SEED, Traffic, find_sumo
from traffic_reports import report_curves
import traffic_search as search

ROOT = Path(__file__).resolve().parent
TITLE = "BBOT traffic baseline: Local Penalization"
SECTION = "4.3"  # Preserve the existing traffic archives' CSV names and schema.
RUN_GROUPS = {"2corridor": 1, "3junction": 2}
TARGETS = {"2corridor": .070, "3junction": .240}
SUMMARY_FIELDS = ("case", "method", "q", "lf_configuration", "seed", "simulation_workers",
                  "run_groups_configured", "initial_hf", "hf", "lf", "best_hf",
                  "elapsed_s", "lf_cost", "charged_cost", "best_od", "solver_warnings")
PROGRESS_FIELDS = ("case", "method", "q", "lf_configuration", "seed", "status", "stage", "step",
                   "hf", "hf_cap", "lf", "lf_cap", "best_hf", "elapsed_s", "hf_in_flight",
                   "lf_in_flight", "sections", "run")


@dataclass(frozen=True)
class Setting:
    case: str
    method: str = "LP"
    q: int = search.Q
    lf: str = "standard"  # Archive naming convention. LP performs zero LF evaluations.

    def folder(self, root, seed):
        return root / "runs" / f"{seed}_{self.case}_{self.method}_q{self.q}_{self.lf}"


def counts(case, formal):
    return CASES[case][1:] if formal else (4, 6)


def save_protocol(root, formal, simulators, group_limits):
    sources = source_files(ROOT, "traffic_lp")
    sources["requirements.txt"] = ROOT / "requirements.txt"
    sources.update((p.relative_to(ROOT).as_posix(), p)
                   for p in (ROOT / "third_party").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    protocol = {
        "experiment": TITLE, "mode": "formal" if formal else "smoke", "method": "LP",
        "simulators": simulators, "sumo_seed": SIM_SEED,
        "seeds": list(SEEDS if formal else SMOKE_SEEDS),
        "cases": {c: list(counts(c, formal)) for c in CASES}, "batch_size": search.Q,
        "run_groups_configured": group_limits, "lf_cap": 0, "offline_n": 0,
        "versions": {p: version(p) for p in ("numpy", "scipy", "pandas")},
        "source_sha256": {name: sha256(p.read_bytes()).hexdigest()
                          for name, p in sorted(sources.items())},
    }
    file = root / "protocol.json"
    saved = read_json(file)
    if saved is not None and saved != protocol:
        raise ValueError("The saved protocol differs. Resume with the original settings or use another --output.")
    save_json(file, protocol)


def run_one(root, setting, seed, formal, tools, scratch, groups):
    initial, cap = counts(setting.case, formal)
    slots = setting.q if formal else min(setting.q, 4)
    folder = setting.folder(root, seed)
    folder.mkdir(parents=True, exist_ok=True)
    run = None
    try:
        traffic = Traffic(setting.case, tools, scratch)
        traffic.initial = initial
        metadata = {"q": setting.q, "lf_configuration": setting.lf,
                    "simulation_workers": slots, "run_groups_configured": groups}
        run = search.Run(traffic, seed, cap, folder, slots, read_json, write_csv,
                         q=setting.q, result_metadata=metadata)
        status, _ = run.execute()
        return status
    except search.Paused:
        run.status("paused")
        return "paused"
    except Exception:
        save_json(folder / "failure.json", {"error": traceback.format_exc()})
        if run is not None:
            run.status("failed")
        return "failed"
    finally:
        if run is not None:
            run.pool.shutdown()


def snapshot(root, jobs, formal, active=(), outcomes=None):
    active = set(active)
    outcomes = outcomes or {}
    rows, completed = [], []
    for setting, seed in jobs:
        folder = setting.folder(root, seed)
        result = read_json(folder / "result.json")
        status = read_json(folder / "status.json", {})
        if result is not None:
            completed.append(result)
            status = {**status, **result, "status": "complete"}
        else:
            default = "running" if (setting, seed) in active else (
                "checkpointed" if status.get("hf") else "queued")
            status["status"] = outcomes.get((setting, seed), default)
        rows.append({**status, "case": setting.case, "method": setting.method, "q": setting.q,
                     "lf_configuration": setting.lf, "seed": seed, "hf_cap": counts(setting.case, formal)[1],
                     "lf_cap": 0, "sections": SECTION, "run": folder.name})
    write_csv(root / "progress.csv", PROGRESS_FIELDS, rows)
    write_csv(root / "summary_4_3.csv", SUMMARY_FIELDS, completed)
    totals = Counter(row["status"] for row in rows)
    headline = " | ".join([f"Complete {totals['complete']}/{len(rows)}"] +
                          [f"{k} {v}" for k, v in sorted(totals.items()) if k != "complete"])
    lines = [f"# {TITLE}", "", headline, "",
             "| Case | Method | Seed | Stage / batch | HF | In flight | Best NRMSE | Status |",
             "|---|---|---:|---|---:|---:|---:|---|"]
    for row in rows:
        best = f"{row['best_hf']:.7g}" if "best_hf" in row else "—"
        lines.append(f"| {row['case']} | LP | {row['seed']} | {row.get('stage','—')} / {row.get('step','—')} | "
                     f"{row.get('hf',0)}/{row['hf_cap']} | {row.get('hf_in_flight',0)} | {best} | {row['status']} |")
    save_text(root / "progress.md", "\n".join(lines) + "\n")
    return headline


def report(root, jobs, formal):
    report_curves(root, SECTION, jobs, {c: counts(c, formal) for c in CASES})
    detail = []
    for setting, seed in jobs:
        folder = setting.folder(root, seed)
        if not (folder / "result.json").exists():
            continue
        target = TARGETS[setting.case]
        with (folder / "trace.csv").open(encoding="utf-8", newline="") as file:
            reached = next((r for r in csv.DictReader(file) if float(r["best_hf"]) <= target), None)
        detail.append({"section": SECTION, **asdict(setting), "target": target, "seed": seed,
                       "reached": reached is not None, "first_elapsed_s": float(reached["elapsed_s"]) if reached else None,
                       "first_hf": int(reached["hf"]) if reached else None})
    grouped = []
    for case in CASES:
        rows = [r for r in detail if r["case"] == case]
        if rows:
            durations = [r["first_elapsed_s"] for r in rows if r["reached"]]
            grouped.append({"section": SECTION, **asdict(Setting(case)), "target": TARGETS[case],
                            "completed": len(rows), "reached": len(durations),
                            "fraction_reached": len(durations)/len(rows),
                            "median_seconds_among_reached": median(durations) if durations else None})
    base = ("section", "case", "method", "q", "lf", "target")
    write_csv(root / "time_to_target_runs_4_3.csv",
              (*base, "seed", "reached", "first_elapsed_s", "first_hf"), detail)
    write_csv(root / "time_to_target_4_3.csv",
              (*base, "completed", "reached", "fraction_reached", "median_seconds_among_reached"), grouped)


def launch_case(root, jobs, case, formal, tools, scratch, groups, context, stop, outcomes):
    pending_jobs = [(s, seed) for s, seed in jobs if s.case == case
                    and not (s.folder(root, seed) / "result.json").exists()]
    if not pending_jobs or stop.is_set():
        return
    pending = iter(pending_jobs)
    active = {}
    with ProcessPoolExecutor(max_workers=groups, mp_context=context, initializer=init_worker,
                             initargs=(stop,)) as pool:
        while True:
            while len(active) < groups and not stop.is_set():
                job = next(pending, None)
                if job is None:
                    break
                setting, seed = job
                active[pool.submit(run_one, root, setting, seed, formal, tools, scratch, groups)] = job
            if not active:
                return
            done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                setting, seed = active.pop(future)
                try:
                    outcome = future.result()
                except Exception:
                    folder = setting.folder(root, seed)
                    folder.mkdir(parents=True, exist_ok=True)
                    save_json(folder / "failure.json", {"error": traceback.format_exc()})
                    outcome = "failed"
                outcomes[setting, seed] = outcome
                print(outcome.upper(), setting.folder(root, seed).name, flush=True)
            snapshot(root, jobs, formal, active.values(), outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    parser.add_argument("--seed-count", type=int, help="Use the first N seeds. The default uses all 20 formal seeds.")
    parser.add_argument("--workers", type=int, help="Override concurrent optimizer runs per case.")
    parser.add_argument("--sumo-bin", type=Path)
    parser.add_argument("--scratch", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true")
    action.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    formal = args.mode == "formal"
    seeds = SEEDS if formal else SMOKE_SEEDS
    limit = len(seeds) if args.seed_count is None else args.seed_count
    if not 1 <= limit <= len(seeds) or (args.workers is not None and not 1 <= args.workers <= 61):
        parser.error("Invalid seed count or concurrent-run limit")
    cases = [c for c in CASES if c in args.cases]
    groups = {c: args.workers or RUN_GROUPS[c] for c in CASES}
    jobs = [(Setting(case), seed) for case in cases for seed in seeds[:limit]]
    if args.plan:
        for case in cases:
            initial, budget = counts(case, formal)
            slots = search.Q if formal else 4
            print(f"{case}: {limit} LP runs, initial HF {initial}, HF cap {budget}, "
                  f"q={search.Q}, HF slots {slots}, run groups {groups[case]}")
        hf = sum(counts(setting.case, formal)[1] for setting, _ in jobs)
        print(f"Total: {len(jobs)} runs, {hf:,} HF, 0 LF, 0 offline evaluations.")
        return 0

    root = (args.output or ROOT / "results" / args.mode).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with output_lock(root / ".run.lock"):
        if args.summarize_only:
            report(root, jobs, formal)
            print(snapshot(root, jobs, formal), flush=True)
            return 0
        scratch = args.scratch.resolve() if args.scratch else root / "sumo_tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        tools, versions = find_sumo(args.sumo_bin)
        save_protocol(root, formal, versions, groups)
        context = mp.get_context("spawn")
        stop = context.Event()

        def pause(signum, _frame):
            if not stop.is_set():
                print(f"Signal {signum}: saving active checkpoints before stopping", flush=True)
                stop.set()

        signal.signal(signal.SIGINT, pause)
        signal.signal(signal.SIGTERM, pause)
        outcomes = {}
        print(snapshot(root, jobs, formal), flush=True)
        for case in cases:
            launch_case(root, jobs, case, formal, tools, scratch, groups[case], context, stop, outcomes)
        report(root, jobs, formal)
        print(snapshot(root, jobs, formal, outcomes=outcomes), flush=True)
        if "failed" in outcomes.values():
            return 1
        return 130 if stop.is_set() else 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())

