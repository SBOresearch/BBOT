# Experiment results

The folders below contain the saved run records, summaries, and numerical data
for the BBOT experiments.

| Directory | Contents |
| --- | --- |
| synthetic_main and synthetic_mfmes | Ackley-20 and Rastrigin-20 comparisons, per-seed trajectories, and final results |
| traffic_corridor, traffic_junction, and traffic_lp | BO4Mob calibration, LF validation, detector counts, and elapsed time |
| traffic_ablation | Feedback and position-penalty ablation, batch distances, and paired summaries |
| feedback_replay | The 5,968 paired inputs and their HF and LF feedback values |
| traffic_corridor/summary_4_5.csv | Results for tested batch sizes and LF settings |
| lf_cost_grid | Rank agreement, LF evaluation cost, and total evaluation budget study |
| figure_data | Numerical plotting arrays, metadata, and basemap inputs |
| cholesky_timing | Recorded timing medians and speedups |
| synthetic_ablation and extended_budget | Supplementary synthetic experiments |

Some directory and method names follow the original run protocols.
[Provenance](provenance.json) records the source archives.
The [experiment guide](../code/README.md) maps the results to the scripts.
