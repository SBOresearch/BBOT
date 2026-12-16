# Experiment data

The table CSVs reflect manuscript revision **v253**, including the numbering
and displayed precision. Start with the [table index](paper_tables/index.csv)
and [notes](paper_tables/notes.csv).

| Data directory | Contents |
| --- | --- |
| synthetic_main, synthetic_mfmes | Ackley-20 and Rastrigin-20 main comparisons, per-seed trajectories, final results and protocols |
| traffic_corridor, traffic_junction, traffic_lp | Corridor and freeway junction calibration, LF validation, count fits, elapsed-time records and local-penalization comparisons |
| traffic_ablation | Feedback and position-penalty ablation, per-seed batch distances, and paired summaries |
| feedback_replay | All 5,968 archived paired inputs used in Table 6 and the corresponding feedback estimates |
| traffic_corridor/summary_4_5.csv | Batch sizes 2, 4, 8, 16 and 32 under standard LF in Figure 9; also includes archived sensitivity settings |
| lf_cost_grid | Rastrigin-20 cost, rank agreement and total budget study in Figure 10 |
| figure_data | Saved numerical plotting arrays, metadata and maps for Figures 2?10 |
| cholesky_timing | Archived timing medians and speedups for Table A.1 |
| synthetic_ablation, extended_budget | Supplementary synthetic ablation and 1,024-HF extension records |
| paper_tables | All 11 tables as displayed in the manuscript and the associated notes |

Some archive directory and method names follow the original run protocols.
[Provenance](provenance.json) records the source archive names. The
[original experiment scripts](../code/README.md) are mapped to manuscript sections.
The traffic runners bundle the relevant BO4Mob inputs and the original project
maintains the full [BO4Mob dataset](https://github.com/UMN-Choi-Lab/BO4Mob_data).
