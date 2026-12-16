"""Run the supplementary 2corridor ablations in matched seed order."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from hashlib import sha256

from runtime import source_files
from importlib.metadata import version
import multiprocessing as mp
from pathlib import Path
import signal
import traceback

# This import limits numeric libraries to one thread before NumPy is loaded.
from experiment_io import SEEDS, SMOKE_SEEDS, init_worker, output_lock, read_json, write_csv
from run_io import save_json, save_text
from traffic import CASES, SIM_SEED, Traffic, find_sumo
from paired import summarize
import traffic_search as search

TITLE = "2corridor supplementary ablation"
ROOT = Path(__file__).resolve().parent
PACKAGES = ("numpy", "scipy", "pandas")
STANDARD = "standard"


@dataclass(frozen=True)
class Setting:
    case: str
    method: str
    q: int = 32
    lf: str = STANDARD

    def folder(self, root, seed):
        method = self.method.replace(" ", "_")
        return root / "runs" / f"{seed}_{self.case}_{method}_q{self.q}_{self.lf}"


SECTIONS = {"ablation": tuple(Setting("2corridor", m) for m in search.METHODS)}
FIELDS = ("case", "method", "q", "lf_configuration", "seed",
          "simulation_workers", "run_groups_configured", "initial_hf", "hf", "lf",
          "best_hf", "elapsed_s", "lf_cost", "charged_cost", "best_od", "solver_warnings")
PROGRESS_FIELDS = ("case", "method", "q", "lf_configuration", "seed", "status",
                   "stage", "step", "hf", "hf_cap", "lf", "lf_cap", "best_hf", "elapsed_s",
                   "hf_in_flight", "lf_in_flight", "sections", "run")


def setup_counts(case, formal):
    return CASES[case][1:] if formal else (4, 8)


def save_protocol(root, formal, versions):
    sources = source_files(ROOT, "traffic")
    sources["reference_2corridor.csv"] = ROOT / "reference_2corridor.csv"
    sources.update((p.relative_to(ROOT).as_posix(), p)
                   for p in (ROOT / "third_party").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    protocol = {"experiment": TITLE, "mode": "formal" if formal else "smoke",
                "simulators": versions, "sumo_seed": SIM_SEED,
                "seeds": list(SEEDS if formal else SMOKE_SEEDS),
                "cases": {case: setup_counts(case, formal) for case in ("2corridor",)},
                "offline_evaluations": 0,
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
    lines = [f"# {TITLE}", "", headline, "", 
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



def main():
    from paired import reference_rows
    parser = argparse.ArgumentParser(description="2corridor matched supplementary ablations")
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sumo-bin", type=Path)
    parser.add_argument("--scratch", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--plan", action="store_true")
    actions.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    formal = args.mode == "formal"
    settings = SECTIONS["ablation"] if formal else tuple(Setting("2corridor", m, 4) for m in search.METHODS)
    SECTIONS["ablation"] = settings
    seeds = SEEDS if formal else SMOKE_SEEDS
    jobs = [(s, seed) for seed in seeds for s in settings]
    costs = {float(row["lf_cost"]) for row in reference_rows()}
    if len(costs) != 1:
        raise ValueError("Historical LF accounting rate differs across runs")
    ratio = costs.pop()
    init, cap = setup_counts("2corridor", formal)
    print(f"{args.mode}: {len(jobs)} runs; q={settings[0].q}; {init} initial HF included in {cap}; "
          f"total {len(jobs)*cap} HF, {len(seeds)*2*cap} LF. One run active at a time.", flush=True)
    if args.plan:
        return 0
    root = (args.output or Path("results") / args.mode).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with output_lock(root / ".run.lock"):
        if args.summarize_only:
            protocol = read_json(root / "protocol.json", {})
            if protocol.get("mode") != args.mode:
                parser.error("Output directory has no matching run protocol")
            summarize(root, jobs, formal)
            return 0
        scratch = (args.scratch or root / "sumo_tmp").resolve()
        scratch.mkdir(parents=True, exist_ok=True)
        tools, versions = find_sumo(args.sumo_bin)
        save_protocol(root, formal, versions)
        context = mp.get_context("spawn")
        stop = context.Event()
        def pause(signum, frame):
            stop.set()
            print("Pausing after the current batch checkpoint.", flush=True)
        signal.signal(signal.SIGINT, pause)
        signal.signal(signal.SIGTERM, pause)
        status = launch(root, jobs, tuple(SECTIONS), formal, {("2corridor", STANDARD): ratio},
                        tools, scratch, 1, context, stop)
        summarize(root, jobs, formal)
        return status


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())

