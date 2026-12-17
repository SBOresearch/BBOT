# Experiment and analysis scripts

The [main README](../README.md) describes the shared implementation, runner
commands, and environment. The saved experiment protocols and run outputs
are under [results](../results/).

| Experiment or analysis | Script |
| --- | --- |
| Synthetic main comparisons | synthetic_main/run_experiment.py and synthetic_mfmes/run_experiment.py |
| Two BO4Mob calibration cases | traffic_corridor/run_sections.py, traffic_junction/run_sections.py, and traffic_lp/run_lp.py |
| Corridor component ablation | traffic_ablation/run_ablation.py |
| Batch distances and feedback accuracy | analysis/batch_distances.py and analysis/feedback_stage.py |
| Corridor feedback replay | analysis/replay_corridor.py |
| Batch-size sensitivity | traffic_corridor/run_sections.py with section argument 4.5 and case 2corridor |
| Cost, rank agreement, and budget | lf_cost_grid/run_experiment.py |
| Plotting from the archived arrays | figures/plot_figures.py |

Appendix A.1's timing medians and speedups are in results/cholesky_timing.
The incremental update implementation is included. The original standalone
timing driver and individual repetitions are unavailable in the saved archive.

See [third-party notices](NOTICE.md) for the BO4Mob sources and licensing.
