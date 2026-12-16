"""Run or resume BBOT v29 Sections 4.3, 4.4 and 4.5."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256

from runtime import source_files
from importlib.metadata import version
import math
import multiprocessing as mp
from pathlib import Path
import signal
from statistics import median
from time import perf_counter
import traceback

# This import limits numeric libraries to one thread before NumPy is loaded.
from experiment_io import (SEEDS, SMOKE_SEEDS, VALIDATION_SEED, init_worker,
                            offline_report, output_lock, read_json, validate,
                           validation_points, write_csv)
import numpy as np

from run_io import save_json, save_text
from traffic import CASES, SIM_SEED, Traffic, find_sumo
from traffic_reports import report_paired, report_curves
import traffic_search as search

TITLE = "BBOT v29 Sections 4.3–4.5"
ROOT = Path(__file__).resolve().parent
PACKAGES = ("numpy", "scipy", "torch", "botorch", "gpytorch", "pyro-ppl", "pandas")
STANDARD = "standard"
ALTERNATIVES = ("jam75", "unbounded")


@dataclass(frozen=True)
class Setting:
    case: str
    method: str
    q: int = 32
    lf: str = STANDARD

    def folder(self, root, seed):
        method = self.method.replace(" ", "_")
        return root / "runs" / f"{seed}_{self.case}_{method}_q{self.q}_{self.lf}"


MAIN = Setting("2corridor", "BBOT")
SECTIONS = {
    "4.3": tuple(Setting(case, method) for case in CASES for method in search.METHODS),
    "4.4": (MAIN, *(Setting("2corridor", method) for method in
                  ("BBOT-HF", "BBOT-mean", "BBOT-mean-variance"))),
    "4.5": (*(Setting("2corridor", "BBOT", q) for q in (2, 4, 8, 16)),
            MAIN, *(Setting("2corridor", "BBOT", 32, lf) for lf in ALTERNATIVES)),
}
FIELDS = ("case", "method", "q", "lf_configuration", "seed",
          "simulation_workers", "run_groups_configured", "initial_hf", "hf", "lf",
          "best_hf", "elapsed_s", "lf_cost", "charged_cost", "best_od", "solver_warnings")
PROGRESS_FIELDS = ("case", "method", "q", "lf_configuration", "seed", "status",
                   "stage", "step", "hf", "hf_cap", "lf", "lf_cap", "best_hf", "elapsed_s",
                   "hf_in_flight", "lf_in_flight", "sections", "run")


def setup_counts(case, formal):
    return CASES[case][1:] if formal else (4, 6)


def save_protocol(root, formal, versions):
    sources = source_files(ROOT, "traffic")
    sources.update((p.relative_to(ROOT).as_posix(), p)
                   for p in (ROOT / "third_party").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    protocol = {"experiment": TITLE, "mode": "formal" if formal else "smoke",
                "simulators": versions, "sumo_seed": SIM_SEED,
                "seeds": list(SEEDS if formal else SMOKE_SEEDS),
                "cases": {case: setup_counts(case, formal) for case in CASES},
                "offline_seed": VALIDATION_SEED, "offline_n": 128 if formal else 4,
                "settings": {section: [asdict(s) for s in settings]
                             for section, settings in SECTIONS.items()},
                "versions": {p: version(p) for p in PACKAGES},
                "source_sha256": {name: sha256(p.read_bytes()).hexdigest()
                                  for name, p in sorted(sources.items())}}
    # Serialize tuples as arrays before comparing a saved protocol.
    protocol["cases"] = {case: list(x) for case, x in protocol["cases"].items()}
    file = root / "protocol.json"
    saved = read_json(file)
    if saved is not None and saved != protocol:
        raise ValueError("The saved protocol differs. Use the original files, mode, and software or another --output.")
    save_json(file, protocol)


def validate_alternatives(root, n, tools, scratch, stop):
    base = root / "lf_validation"
    pairs = read_json(base / "2corridor" / "pairs.json")
    if len(pairs) != n:
        raise ValueError("The alternate LF configurations require all standard Sobol pairs")
    reports = {}
    for lf in ALTERNATIVES:
        folder = base / f"2corridor_{lf}"
        folder.mkdir(exist_ok=True)
        data_file = folder / "pairs.json"
        data = read_json(data_file, [])
        report = read_json(folder / "summary.json")
        if report is not None and len(data) == n:
            reports[lf] = report
            continue
        simulator = Traffic("2corridor", tools, scratch, lf)
        progress = base / "alternatives_progress.md"
        save_text(progress, f"# Section 4.5 alternate LF validation\n\n{lf}: {len(data)}/{n}\n")
        for pair in pairs[len(data):]:
            if stop.is_set():
                raise search.Paused()
            low = simulator.low(pair["x"])
            data.append({**pair, "lf_nrmse": low.value, "lf_seconds": low.seconds})
            save_json(data_file, data)
            detail = f"# Section 4.5 alternate LF validation\n\n{lf}: {len(data)}/{n}\n"
            save_text(progress, detail)
            save_text(root / "progress.md", detail)
            if len(data) % 16 == 0 or len(data) == n:
                print(f"LF validation | 2corridor {lf}: {len(data)}/{n}", flush=True)
        report = offline_report(data, n)
        save_json(folder / "summary.json", report)
        reports[lf] = report
    standard = read_json(base / "2corridor" / "summary.json")
    save_json(base / "2corridor_configurations.json", {STANDARD: standard, **reports})
    save_text(base / "alternatives_progress.md", f"# Section 4.5 alternate LF validation\n\nBoth alternatives {n}/{n}.\n")
    return {name: row["lf_cost"] for name, row in reports.items()}


def run_one(root, setting, seed, formal, cost, tools, scratch, groups):
    case = setting.case
    initial, cap = setup_counts(case, formal)
    slots = setting.q if formal else min(setting.q, 4)
    folder = setting.folder(root, seed)
    folder.mkdir(parents=True, exist_ok=True)
    run = None
    try:
        traffic = Traffic(case, tools, scratch, setting.lf)
        traffic.initial = initial
        metadata = {"q": setting.q, "lf_configuration": setting.lf,
                    "simulation_workers": slots, "run_groups_configured": groups}
        run = search.Run(traffic, setting.method, seed, cap, cost, folder, slots,
                         read_json, write_csv, q=setting.q, result_metadata=metadata)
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


def snapshot(root, jobs, sections, formal, active, outcomes):
    rows, completed = [], {}
    for setting, seed in jobs:
        key = (setting, seed)
        folder = setting.folder(root, seed)
        result = read_json(folder / "result.json")
        status = read_json(folder / "status.json", {})
        if result is not None:
            completed[key] = result
            status = {**status, **result, "status": "complete"}
        else:
            name = outcomes.get(key)
            if name is None:
                name = ("running" if key in active else "checkpointed" if status.get("hf") else "queued")
            status["status"] = name
        _, cap = setup_counts(setting.case, formal)
        rows.append({**status, "case": setting.case, "method": setting.method, "q": setting.q,
                     "lf_configuration": setting.lf, "seed": seed, "hf_cap": cap,
                     "lf_cap": cap if setting.method in search.MULTI else 0,
                     "sections": "/".join(sec for sec in sections if setting in SECTIONS[sec]),
                     "run": folder.name})
    write_csv(root / "progress.csv", PROGRESS_FIELDS, rows)
    counts = Counter(row["status"] for row in rows)
    headline = " | ".join([f"Complete {counts['complete']}/{len(rows)}"]
                         + [f"{k} {v}" for k, v in sorted(counts.items()) if k != "complete"])
    lines = [f"# {TITLE}", "", headline, "", "[LF validation](lf_validation/progress.md)", "",
             "| Section | Case | Method | q | LF model | Seed | Stage / step | HF | LF | Best NRMSE | Status |",
             "|---|---|---|---:|---|---|---|---|---|---|---|"]
    for row in rows:
        best = f"{row['best_hf']:.7g}" if "best_hf" in row else "—"
        lines.append(f"| {row['sections']} | {row['case']} | {row['method']} | {row['q']} | "
                     f"{row['lf_configuration']} | {row['seed']} | {row.get('stage', '—')} / {row.get('step', '—')} | "
                     f"{row.get('hf', 0)}/{row['hf_cap']} | {row.get('lf', 0)}/{row['lf_cap']} | "
                     f"{best} | {row['status']} |")
    save_text(root / "progress.md", "\n".join(lines) + "\n")
    for sec in sections:
        write_csv(root / f"summary_{sec.replace('.', '_')}.csv", FIELDS,
                  [r for (s, _), r in completed.items() if s in SECTIONS[sec]])
    return headline


def report_results(root, jobs, sections, targets, formal):
    counts = {case: setup_counts(case, formal) for case in CASES}
    for section in sections:
        selected = [(setting, seed) for setting, seed in jobs if setting in SECTIONS[section]]
        report_curves(root, section, selected, counts)
        if section == "4.3":
            contrasts = [("BBOT", method) for method in search.METHODS if method != "BBOT"]
            report_paired(root, "paired_final_hf_4_3.csv", selected, contrasts)
        elif section == "4.4":
            contrasts = [("BBOT-mean", "BBOT-HF"), ("BBOT-mean-variance", "BBOT-mean"),
                         ("BBOT", "BBOT-mean")]
            report_paired(root, "paired_ablation.csv", selected, contrasts)
    report_targets(root, jobs, sections, targets)


def report_targets(root, jobs, sections, targets):
    if not targets:
        return
    for sec in sections:
        if sec == "4.4":
            continue
        rows, detail = [], []
        for setting in SECTIONS[sec]:
            if setting.case not in targets or (sec == "4.5" and setting.lf != STANDARD):
                continue
            target = targets[setting.case]
            durations, completed = [], 0
            for s, seed in jobs:
                if s != setting:
                    continue
                folder = setting.folder(root, seed)
                if not (folder / "result.json").exists():
                    continue
                completed += 1
                with (folder / "trace.csv").open(encoding="utf-8", newline="") as file:
                    reached = next((r for r in csv.DictReader(file) if float(r["best_hf"]) <= target), None)
                elapsed = float(reached["elapsed_s"]) if reached is not None else None
                if elapsed is not None:
                    durations.append(elapsed)
                detail.append({"section": sec, **asdict(setting), "target": target, "seed": seed,
                               "reached": reached is not None, "first_elapsed_s": elapsed,
                               "first_hf": int(reached["hf"]) if reached is not None else None})
            if completed:
                rows.append({"section": sec, **asdict(setting), "target": target,
                             "completed": completed, "reached": len(durations),
                             "fraction_reached": len(durations) / completed,
                             "median_seconds_among_reached": median(durations) if durations else None})
        suffix = sec.replace(".", "_")
        write_csv(root / f"time_to_target_{suffix}.csv", ("section", "case", "method", "q", "lf",
                  "target", "completed", "reached", "fraction_reached", "median_seconds_among_reached"), rows)
        write_csv(root / f"time_to_target_runs_{suffix}.csv", ("section", "case", "method", "q",
                  "lf", "target", "seed", "reached", "first_elapsed_s", "first_hf"), detail)


def launch(root, jobs, sections, formal, costs, tools, scratch, groups, context, stop):
    pending = iter((s, seed) for s, seed in jobs if not (s.folder(root, seed) / "result.json").exists())
    outcomes, futures = {}, {}
    print(snapshot(root, jobs, sections, formal, (), outcomes), flush=True)
    with ProcessPoolExecutor(max_workers=groups, mp_context=context, initializer=init_worker,
                             initargs=(stop,)) as pool:
        while True:
            while len(futures) < groups and not stop.is_set():
                job = next(pending, None)
                if job is None:
                    break
                setting, seed = job
                future = pool.submit(run_one, root, setting, seed, formal,
                                     costs[(setting.case, setting.lf)], tools, scratch, groups)
                futures[future] = job
            if not futures:
                break
            done, _ = wait(futures, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                setting, seed = futures.pop(future)
                key = setting, seed
                try:
                    outcomes[key] = future.result()
                except Exception:
                    folder = setting.folder(root, seed)
                    folder.mkdir(parents=True, exist_ok=True)
                    save_json(folder / "failure.json", {"error": traceback.format_exc()})
                    outcomes[key] = "failed"
                print(outcomes[key].upper(), setting.folder(root, seed).name, flush=True)
            snapshot(root, jobs, sections, formal, futures.values(), outcomes)
    print(snapshot(root, jobs, sections, formal, (), outcomes), flush=True)
    if "failed" in outcomes.values():
        return 1
    return 130 if stop.is_set() else 0


def check_parallel(root, cases, tools, scratch):
    rows = []
    for case in cases:
        simulator = Traffic(case, tools, scratch)
        points = validation_points(simulator, search.Q)
        print(f"{case}: starting up to {search.Q} simultaneous HF jobs", flush=True)
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=search.Q) as pool:
            results = list(pool.map(simulator.high, points))
        seconds = perf_counter() - start
        if not np.isfinite([result.value for result in results]).all():
            raise RuntimeError(f"Nonfinite preflight objective for {case}")
        rows.append({"case": case, "hf_completed": len(results), "elapsed_s": seconds})
        write_csv(root / "parallel_preflight.csv", ("case", "hf_completed", "elapsed_s"), rows)
        print(f"{case}: {len(results)} HF jobs in {seconds:.2f} seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", nargs="+", choices=(*SECTIONS, "all"), default=["all"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    parser.add_argument("--seed-count", type=int, help="First N formal seeds; all 20 by default.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent complete optimization runs.")
    parser.add_argument("--sumo-bin", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--target", action="append", default=[], metavar="CASE=NRMSE")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true")
    action.add_argument("--summarize-only", action="store_true")
    action.add_argument("--check-parallel", action="store_true",
                        help="Check 32 concurrent HF jobs per selected traffic case.")
    args = parser.parse_args()
    formal = args.mode == "formal"
    seeds = SEEDS if formal else SMOKE_SEEDS
    count = len(seeds) if args.seed_count is None else args.seed_count
    if not 1 <= count <= len(seeds) or not 1 <= args.workers <= 61:
        parser.error("Invalid seed count or run worker count")
    sections = tuple(SECTIONS) if "all" in args.section else tuple(dict.fromkeys(args.section))
    settings = [s for s in dict.fromkeys(s for sec in sections for s in SECTIONS[sec]) if s.case in args.cases]
    if not settings:
        parser.error("The selected sections do not include the requested cases")
    cases = tuple(case for case in CASES if any(s.case == case for s in settings))
    sections = tuple(sec for sec in sections if any(s in SECTIONS[sec] for s in settings))
    jobs = [(s, seed) for seed in seeds[:count] for s in settings]
    targets = {}
    try:
        for value in args.target:
            case, raw = value.split("=", 1)
            target = float(raw)
            if case not in CASES or not math.isfinite(target) or target <= 0 or case in targets:
                raise ValueError
            targets[case] = target
    except ValueError:
        parser.error("--target expects a positive NRMSE assigned once per case, for example CASE=0.1")
    print(f"{args.mode}: {len(jobs)} unique runs in sections {', '.join(sections)}.", flush=True)
    if args.plan:
        for section in sections:
            print(f"{section}: {sum(s in SECTIONS[section] for s, _ in jobs)} runs")
        hf = sum(setup_counts(s.case, formal)[1] for s, _ in jobs)
        lf = sum(setup_counts(s.case, formal)[1] for s, _ in jobs if s.method in search.MULTI)
        print(f"Total: {hf:,} search HF, {lf:,} search LF")
        n = 128 if formal else 4
        print(f"Offline: {n * len(cases)} standard pairs, "
              f"{2 * n if '4.5' in sections else 0} alternate LF calls")
        return 0
    if args.output is None:
        parser.error("--output is required")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        with output_lock(root / ".run.lock"):
            report_results(root, jobs, sections, targets, formal)
            print(snapshot(root, jobs, sections, formal, (), {}), flush=True)
        return 0

    scratch = args.scratch.resolve() if args.scratch else root / "sumo_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    tools, versions = find_sumo(args.sumo_bin)
    if args.check_parallel:
        with output_lock(root / ".run.lock"):
            check_parallel(root, cases, tools, scratch)
        return 0
    context = mp.get_context("spawn")
    stop = context.Event()

    def pause(signum, _frame):
        if not stop.is_set():
            print(f"Signal {signum}: finishing active checkpoint before stopping.", flush=True)
            stop.set()

    signal.signal(signal.SIGINT, pause)
    signal.signal(signal.SIGTERM, pause)
    with output_lock(root / ".run.lock"):
        save_protocol(root, formal, versions)
        try:
            n = 128 if formal else 4
            standard = validate(root, cases, n, tools, scratch, stop, TITLE)
            costs = {(case, STANDARD): ratio for case, ratio in standard.items()}
            if "4.5" in sections:
                variants = validate_alternatives(root, n, tools, scratch, stop)
                costs.update({("2corridor", lf): ratio for lf, ratio in variants.items()})
        except search.Paused:
            return 130
        status = launch(root, jobs, sections, formal, costs, tools, scratch, args.workers,
                        context, stop)
        report_results(root, jobs, sections, targets, formal)
        return status


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
