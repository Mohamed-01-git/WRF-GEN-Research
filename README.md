# WRF-GEN: Generative AI Ensemble Weather Forecasting with WRF-ARW

[![Docker](https://img.shields.io/badge/Docker-openeuler%2Fwrf-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/openeuler/wrf)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![WRF](https://img.shields.io/badge/WRF--ARW-v4.x-00599C)](https://www.mmm.ucar.edu/models/wrf)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**WRF-GEN** is an end-to-end, containerized numerical weather prediction (NWP) and generative machine learning framework. It automates the generation of **11-member initial-condition ensembles**—comprising one deterministic **ERA5** control run (`ens0`) and ten **TABGAN** (Tabular Generative Adversarial Network) perturbed ensemble members (`ens1`–`ens10`)—and executes full **WPS** and **WRF-ARW** dynamical simulations inside a reproducible Docker environment.

---

## Table of Contents

1. [Scientific & Architectural Overview](#1-scientific--architectural-overview)
2. [Repository Structure](#2-repository-structure)
3. [Container Architecture](#3-container-architecture)
4. [System Prerequisites](#4-system-prerequisites)
5. [Step-by-Step Installation & Setup](#5-step-by-step-installation--setup)
6. [Configuration Reference (`namelists/`)](#6-configuration-reference-namelists)
7. [Running the Pipeline](#7-running-the-pipeline)
8. [Probabilistic Verification & Evaluation](#8-probabilistic-verification--evaluation)
9. [Troubleshooting](#9-troubleshooting)
10. [Citation & License](#10-citation--license)

---

## 1. Scientific & Architectural Overview

Traditional dynamical ensemble forecasting relies on computationally expensive perturbation schemes (e.g., bred vectors, singular vectors, or EDA). **WRF-GEN** accelerates initial-condition ensemble generation by coupling deep tabular generative models with mesoscale atmospheric physics:

1. **Automated Reanalysis Ingestion:** Queries the Copernicus Climate Data Store (CDS) API for hourly ERA5 pressure-level and single-level atmospheric fields.
2. **Generative Initial-Condition Perturbations:** Uses **TABGAN** conditioned on local atmospheric states, refined via **Chebyshev $\epsilon$-band nearest-neighbor filtering** (`cKDTree`) and linear perturbation scaling:
   $$\mathbf{X}_{\text{ens}_k} = \mathbf{X}_{\text{ERA5}} + \alpha \left( \mathbf{X}_{\text{TABGAN}_k} - \mathbf{X}_{\text{ERA5}} \right), \quad k \in \{1, \dots, 10\}$$
   to prevent ensemble collapse (zero-spread) while preserving physical balance.
3. **Dynamical Downscaling (WPS & WRF-ARW):** Automatically symlinks pre-compiled `/WPS` and `/WRF` binaries into isolated simulation workspaces, executes `geogrid.exe`, `ungrib.exe`, `metgrid.exe`, `real.exe`, and `wrf.exe`, and tracks member completion states.

---

## 2. Repository Structure

```text
WRF-GEN/
├── Dockerfile                                  # Multi-layer openEuler + Miniconda + yq build definition
├── .dockerignore                               # Excludes datasets, run artifacts, and credentials from image context
├── wrf_gen.yml                                 # Conda environment specification (Python 3.11, PyTorch, xarray, cdsapi)
├── LICENSE                                     # Repository license
├── README.md                                   # Documentation
│
├── bash_scripts/                               # Pipeline orchestration & execution wrappers
│   ├── run_it.sh                               # Container ENTRYPOINT: initializes environment and launches runs
│   ├── all.sh                                  # Master controller managing control (ens0) and ensemble loops
│   └── wps.sh                                  # Automates WPS preprocessing (ungrib, metgrid) and binary linking
│
├── python_scripts/                             # Data ingestion, TABGAN perturbation, and GRIB/NetCDF I/O
│   └── ...                                     # CDS API downloader, TABGAN generator, perturbation scaler
│
├── namelists/                                  # Simulation templates and YAML run configurations
│   └── ...                                     # namelist.wps, namelist.input, and YAML experiment configs
│
├── datasets/                                   # Static geographical data (WPS_GEOG) or reference station tables
├── wrf_inputs/                                 # Mounted volume workspace for ERA5 GRIB files, met_em, and wrfout_*
├── wrf_status/                                 # Execution logs and per-member completion tracking flags
│
├── tabgan_ensemble_colab_supervisor.ipynb      # Notebook for TABGAN training & perturbation diagnostics
└── WRF_GEN_evaluation_colab_optimized.ipynb    # Probabilistic verification suite (CRPS, CRPSS, BSS, Rank Histograms)
