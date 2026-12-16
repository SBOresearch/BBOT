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

## License

The original BBOT code is licensed under the [MIT License](LICENSE). Third-party code and data remain subject to their respective licenses and notices.
