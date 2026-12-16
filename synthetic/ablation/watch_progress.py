"""Show current Section 4.2 progress in a separate terminal."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from pathlib import Path
import shutil
import sys
import time


def report(path, limit):
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    totals = Counter(row["status"] for row in rows)
    now = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"BBOT PEI ablation | Section 4.2 | Updated {now}",
        f"Complete {totals['complete']}/{len(rows)}  Running {totals['running']}  "
        f"Failed {totals['failed']}  Paused {totals['paused'] + totals['checkpointed']}  Queued {totals['queued']}",
        "",
    ]
    method_counts = Counter(row["method"] for row in rows)
    complete_counts = Counter(row["method"] for row in rows if row["status"] == "complete")
    lines.append("   ".join(f"{name} {complete_counts[name]}/{total}" for name, total in method_counts.items()))
    lines.append("")
    relevant = [row for row in rows if row["status"] in ("running", "failed", "paused", "checkpointed")]
    if relevant:
        lines.append(f"{'Seed':>10}  {'Function':13} {'LF':7} {'Method':16} "
                     f"{'HF':>7} {'LF calls':>8} {'Step':>5} {'Regret':>12}  Status")
        for row in relevant[:limit]:
            hf = f"{row['hf'] or '0'}/{row['budget']}"
            lf = row["lf"] or "0"
            if row.get("lf_budget"):
                lf = f"{lf}/{row['lf_budget']}"
            regret = f"{float(row['simple_regret']):.6g}" if row["simple_regret"] else "-"
            lines.append(
                f"{row['seed']:>10}  {row['case']:13} {row['lf_bias']:7} {row['method']:16} "
                f"{hf:>7} {lf:>8} {row['step'] or '-':>5} {regret:>12}  {row['status']}"
            )
        if len(relevant) > limit:
            lines.append(f"{len(relevant) - limit} more rows in {path}")
    lines.extend(("", f"All runs: {path}"))
    finished = totals["complete"] + totals["failed"] == len(rows)
    return "\n".join(lines), finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    path = args.output / "progress.csv"
    while True:
        try:
            lines = max(5, shutil.get_terminal_size().lines - 10)
            message, finished = report(path, lines)
        except FileNotFoundError:
            message, finished = f"Waiting for {path}", False
        if sys.stdout.isatty() and not args.once:
            print("\033[2J\033[H", end="")
        print(message, flush=True)
        if args.once or finished:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
