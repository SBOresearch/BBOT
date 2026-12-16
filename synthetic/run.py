"""Run the synthetic-function experiments and export their figures."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithm.runtime import run_script


EXPERIMENTS = {
    "main": ("synthetic/main/run_experiment.py", "synthetic"),
    "mfmes": ("synthetic/mfmes/run_experiment.py", "synthetic"),
    "cost-grid": ("synthetic/cost_grid/run_experiment.py", "cost_grid"),
    "ablation": ("synthetic/ablation/run_experiment.py", "synthetic"),
    "extended-budget": ("synthetic/extended_budget/run_experiment.py", "synthetic"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=(*EXPERIMENTS, "figures"))
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Options passed to the selected runner.")
    options = parser.parse_args()
    if options.experiment == "figures":
        return run_script("synthetic/figures/plot_figures.py", options.args or ["2", "3", "10"])
    runner, profile = EXPERIMENTS[options.experiment]
    return run_script(runner, options.args, profile)


if __name__ == "__main__":
    sys.exit(main())
