# WRF-GEN

[![Docker](https://img.shields.io/badge/Docker-openeuler%2Fwrf-2496ED?logo=docker)](https://hub.docker.com/r/openeuler/wrf)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**WRF-GEN** is an AI-assisted ensemble weather forecasting framework combining ERA5 reanalysis data, TABGAN-based ensemble generation, and the Weather Research and Forecasting (WRF) model.

It generates multiple atmospheric initial conditions and runs WRF simulations to explore forecast uncertainty.

## Requirements

- Docker installed and running
- A [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/) account and API token
- Internet access (ERA5 and WPS geographical data downloads)
- Sufficient disk space (the geographical data alone needs about 30 GB, plus datasets and outputs)

## Setup

### 1. Clone the repository

```bash
git clone -b main https://github.com/Mohamed-01-git/WRF-GEN-Research.git
cd WRF-GEN-Research
```

### 2. Configure CDS API credentials

Create `~/.cdsapirc` **before** launching the container:

```yaml
url: https://cds.climate.copernicus.eu/api
key: YOUR-PERSONAL-ACCESS-TOKEN
```

Your token is shown on your CDS profile page. You must also accept the terms of use of each ERA5 dataset you download.

### 3. WPS geographical data

No manual step is needed. On the first run, the workflow downloads NCAR's high-resolution mandatory dataset into `wrf_inputs/WPS_GEOG/`. Later runs reuse it.

If you already have the data, extract its contents into `wrf_inputs/WPS_GEOG/` and mark it as complete to skip the download:

```bash
touch wrf_inputs/WPS_GEOG/.download_complete
```

### 4. Configure the simulation

Edit the configuration files in `namelists/` to set the simulation date, atmospheric variables, pressure levels, and run mode.

> **Note:** every `.yml` file in `namelists/` is run, one after another. Keep only the configurations you want to execute.

## Build and run

Build the Docker image from the project root:

```bash
docker build -t wrfgen:latest .
```

Launch the workflow:

```bash
chmod +x run_docker.sh
./run_docker.sh
```

For long simulations on a remote server, run the launcher inside `tmux` or `screen` so that an SSH disconnection does not interrupt your session.

The launcher mounts:

| Host path | Container path |
|---|---|
| `datasets/` | `/app/datasets` |
| `wrf_inputs/WPS_GEOG/` | `/data/WPS_GEOG` |
| `~/.cdsapirc` | `/root/.cdsapirc` (read-only) |

Datasets and geographical data remain on the host, outside the Docker image.

Rebuild the image after changing any file or dependency copied into it, including scripts and namelists.

## Workflow

1. **ERA5 acquisition:** Download the required atmospheric data.
2. **Ensemble generation:** TABGAN generates alternative atmospheric initial conditions.
3. **WRF simulation:** Run the control (`ens0`) and generated members (`ens1`–`ens10`).
4. **Evaluation:** Analyze forecast fields and ensemble performance.

## Project structure

```text
WRF-GEN-Research/
├── bash_scripts/       # Workflow automation
├── python_scripts/     # Data processing and TABGAN
├── namelists/          # Simulation configurations
├── wrf_inputs/         # WRF input data and WPS_GEOG
├── datasets/           # Persistent datasets and outputs
├── tabgan_ensemble_colab_supervisor.ipynb     # TABGAN ensemble notebook
├── WRF_GEN_evaluation_colab_optimized.ipynb   # Evaluation notebook
├── wrf_gen.yml         # Environment file
├── Dockerfile
├── run_docker.sh
├── LICENSE
└── README.md
```

## License

Distributed under the [MIT License](LICENSE).

## Acknowledgments

WRF-GEN builds on:

- [WRF](https://www.mmm.ucar.edu/models/wrf)
- [WPS](https://www2.mmm.ucar.edu/wrf/users/wps_overview.html)
- [ECMWF ERA5](https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5)
- [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)
- TABGAN and associated AI-based ensemble generation methods
