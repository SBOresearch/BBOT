# BBOT

Batch Bayesian Optimization for Transportation (BBOT) uses corrected low-fidelity simulation responses to guide batch selection before parallel high-fidelity evaluation.

## Code

- [algorithm/](algorithm/) contains the shared BBOT implementation.
- [synthetic/](synthetic/run.py) contains the Ackley-20 and Rastrigin-20 experiments.
- [traffic/](traffic/run.py) contains the BO4Mob traffic experiments and analyses.

## Run

Use Python 3.10 or 3.11 and the selected experiment's requirements.txt. Install CPU PyTorch from the [CPU wheel index](https://download.pytorch.org/whl/cpu) when required. Traffic simulations use SUMO 1.12.0 with sumo and od2trips on PATH.

```sh
python synthetic/run.py main --plan
python traffic/run.py corridor --plan
```

Use `--help` with either entry point to list the available experiments.

Traffic inputs and helper code come from [BO4Mob](https://github.com/UMN-Choi-Lab/BO4Mob) and [BO4Mob Data](https://github.com/UMN-Choi-Lab/BO4Mob_data). The upstream license files are included. Basemaps come from the [U.S. Geological Survey's National Map](https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map).

## Paper figures, tables, and data

This repository accompanies the BBOT manuscript. The figure and table indexes
follow manuscript revision v253.

- [Figures 1?10](figures/index.csv) lists the exact vector PDF panels and legends used in the paper.
- [Tables 1?6, A.1, and D.1?D.4](results/paper_tables/index.csv) lists the CSV tables and their manuscript page numbers. [Table notes](results/paper_tables/notes.csv) are stored separately.
- [Experiment data and coverage](results/README.md) describes the per-run records, plotting data, and supplementary analyses.
- [Original experiment and analysis scripts](code/README.md) documents the runners associated with the archived data.

From the repository root, use the archived data to regenerate Figures 2?10 and
recompute the feedback accuracy and batch-distance summaries:

```sh
python code/figures/plot_figures.py
python code/analysis/feedback_stage.py
python code/analysis/batch_distances.py
```

The Figure 1 workflow is supplied as a [vector PDF](figures/fig01.pdf) and an [editable Visio drawing](figures/fig01.vsdx). The root
[SHA-256 inventory](MANIFEST.sha256) records the published paper files. Use the
repository's **Download ZIP** option or the source archive of the matching
GitHub release to retrieve the complete snapshot.

## License

The original BBOT code is licensed under the [MIT License](LICENSE). Third-party code and data remain subject to their respective licenses and notices.
