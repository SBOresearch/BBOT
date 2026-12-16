"""Run the BO4Mob experiments and analyses."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithm.runtime import run_script


EXPERIMENTS = {
    "corridor": ("traffic/corridor/run_sections.py", "traffic"),
    "junction": ("traffic/junction/run_sections.py", "traffic"),
    "ablation": ("traffic/ablation/run_ablation.py", "traffic"),
    "lp": ("traffic/local_penalization/run_lp.py", "traffic_lp"),
}
ANALYSES = {
    "feedback-stage": ("traffic/analysis/feedback_stage.py", None),
    "batch-distances": ("traffic/analysis/batch_distances.py", None),
    "replay": ("traffic/analysis/replay_corridor.py", "traffic"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=(*EXPERIMENTS, "batch-size", *ANALYSES, "figures"))
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Options passed to the selected runner.")
    options = parser.parse_args()
    if options.experiment == "figures":
        return run_script("synthetic/figures/plot_figures.py", options.args or ["4", "5", "6", "7", "8", "9"])
    if options.experiment == "batch-size":
        runner, profile = EXPERIMENTS["corridor"]
        return run_script(runner, ["--section", "4.5", "--cases", "2corridor", *options.args], profile)
    runner, profile = (EXPERIMENTS | ANALYSES)[options.experiment]
    return run_script(runner, options.args, profile)


if __name__ == "__main__":
    sys.exit(main())
