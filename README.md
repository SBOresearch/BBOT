# BBOT

Batch Bayesian Optimization for Transportation (BBOT) uses corrected
low-fidelity responses to guide batch selection before parallel high-fidelity
evaluation.

## Code and data

- [algorithm](algorithm/) contains the shared BBOT implementation.
- [synthetic](synthetic/) contains the Ackley-20 and Rastrigin-20 experiments.
- [traffic](traffic/) contains the BO4Mob traffic experiments and their case inputs.
- [code](code/) contains the archived experiment and analysis scripts.
- [results](results/) contains the run records, summaries, and data used in the analyses.

## Run

Use Python 3.10 or 3.11 and install the dependencies listed in the selected
experiment's requirements.txt. Traffic cases use SUMO 1.12.0 with sumo and
od2trips on PATH.

```sh
python synthetic/run.py main --plan
python traffic/run.py corridor --plan
python traffic/run.py junction --plan
```

Use the [experiment guide](code/README.md) for the other entry points and the
[results index](results/README.md) to locate the archived data.

Traffic inputs and helper code come from [BO4Mob](https://github.com/UMN-Choi-Lab/BO4Mob)
and [BO4Mob Data](https://github.com/UMN-Choi-Lab/BO4Mob_data).
Basemap inputs come from the [USGS National Map](https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map).

The original BBOT code uses the [MIT License](LICENSE). Third-party materials
retain their upstream licenses and notices.
