# Archived experiment scripts

These scripts accompany the saved experiment protocols and run outputs under
[results](../results). The repository-level entry points are documented in the
[main README](../README.md).

| Paper section | Script or entry point |
| --- | --- |
| 5.2.1 and Table D.1 | synthetic_main/run_experiment.py and synthetic_mfmes/run_experiment.py |
| 5.2.2?5.2.3 and Tables D.2?D.3 | traffic_corridor/run_sections.py, traffic_junction/run_sections.py, and traffic_lp/run_lp.py |
| 5.3.1 and Tables 5?6 and D.4 | traffic_ablation/run_ablation.py, analysis/batch_distances.py, analysis/replay_corridor.py, and analysis/feedback_stage.py |
| 5.3.2 | traffic_corridor/run_sections.py with archived section argument 4.5 and case 2corridor |
| 5.4 | lf_cost_grid/run_experiment.py and figures/plot_figures.py |
| Figures 2?10 | figures/plot_figures.py |
| Table CSV export | analysis/export_paper_tables.py with the manuscript TeX and compiled AUX as inputs |

Each runner's requirements file lists its Python dependencies. The archived
traffic experiments used SUMO 1.12.0 and od2trips. The BO4Mob network identifiers
are 2corridor and 3junction. Simulation inputs and notices remain in the
corresponding third_party directories.

The plotting script uses NumPy, Matplotlib, Pillow, and the Arial and Times New
Roman fonts. It reads the saved arrays and maps from results/figure_data and
writes vector panels and previews under code/figures. The
[figures directory](../figures) contains the exact final panels used in the
manuscript, including its workflow drawing.

Appendix A.1's archived timing medians are under results/cholesky_timing. The
incremental update implementation is included; the original standalone timing
driver and individual timing repetitions are unavailable in the saved archive.

See [third-party notices](NOTICE.md) for BO4Mob sources and licensing.
