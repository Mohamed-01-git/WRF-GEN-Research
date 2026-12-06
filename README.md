
# WRF-GEN: AI-Powered Weather Forecasting

[![Docker](https://img.shields.io/badge/Docker-openeuler%2Fwrf-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/openeuler/wrf)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**WRF-GEN** is an automated weather forecasting framework that combines Numerical Weather Prediction (NWP) with Artificial Intelligence (AI).

The framework integrates historical atmospheric data from ECMWF ERA5, AI-based ensemble generation using TABGAN, and the Weather Research and Forecasting (WRF) model to produce multiple possible weather scenarios.

By integrating the complete workflow inside a Docker container, WRF-GEN simplifies installation, configuration, and execution across different operating systems.

> **IMPORTANT — Before running WRF-GEN:**
> 1. You MUST customize the simulation namelist according to your requirements.
> 2. You MUST download the WRF high-resolution geographical static data and place them inside the `wrf_inputs/` directory.
> 3. You MUST configure your Copernicus CDS API credentials.

---

## Table of Contents

- [1. Requirements](#1-requirements)
- [2. Install Docker](#2-install-docker)
- [3. Configure Copernicus CDS API](#3-configure-copernicus-cds-api)
- [4. Clone the Repository](#4-clone-the-repository)
- [5. Configure the Simulation Namelist](#5-configure-the-simulation-namelist)
- [6. Download WRF Geographical Static Data](#6-download-wrf-geographical-static-data)
- [7. Build and Run WRF-GEN](#7-build-and-run-wrf-gen)
- [8. How WRF-GEN Works](#8-how-wrf-gen-works)
- [9. Project Structure](#9-project-structure)
- [10. Troubleshooting](#10-troubleshooting)
- [11. License](#11-license)

---

## 1. Requirements

Before installing WRF-GEN, make sure you have:

- Docker installed and running.
- A Copernicus Climate Data Store (CDS) account.
- Internet access for ERA5 data acquisition.
- Sufficient disk space for atmospheric datasets and WRF simulations.
- WRF high-resolution geographical static data.

## 2. Install Docker

Install Docker according to your operating system.

- **Windows/macOS:** [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- **Linux:** [Docker Engine](https://docs.docker.com/engine/install/)

Verify the installation:

```bash
docker --version
docker compose version
```

## 3. Configure Copernicus CDS API

WRF-GEN downloads ERA5 atmospheric data from the Copernicus Climate Data Store.

### Step 1: Create an account

Register for a free account:

https://cds.climate.copernicus.eu/

### Step 2: Accept the dataset terms

Open the ERA5 dataset page and accept its terms and conditions. This is required before downloading data.

### Step 3: Configure API credentials

Obtain your API credentials from your CDS profile.

Create a file named `.cdsapirc` in your home directory.

**Linux/macOS:**

```bash
vim ~/.cdsapirc
```

**Windows:**

```text
C:\Users\YourName\.cdsapirc
```

Add the following configuration:

```ini
url: https://cds.climate.copernicus.eu/api
key: YOUR-USER-ID:YOUR-SECRET-API-KEY
```

Replace the placeholders with your actual credentials.

Keep your API credentials private. Never upload `.cdsapirc` to GitHub.

## 4. Clone the Repository

Clone the Docker branch:

```bash
git clone -b docker https://github.com/Mohamed-01-git/WRF-GEN.git
cd WRF-GEN
```

## 5. Configure the Simulation Namelist

**MANDATORY: Customize the namelist before running the simulation.**

The namelist contains the main parameters controlling your experiment, including the simulation date, atmospheric variables, pressure levels, and simulation mode.

Navigate to the `namelists/` directory and open the appropriate configuration file.

For example:

```bash
vim namelists/namelist.yaml
```

Example configuration:

```yaml
YEAR: 2023
MONTH: 6
DAY: 1

SURFACE_VARIABLES: t2m u10 v10 d2m

PRESSURE_VARIABLES: t r

LEVEL: 850 850

MODE: both
```

### Namelist parameters

| Parameter | Description |
|---|---|
| `YEAR` | Simulation year |
| `MONTH` | Simulation month |
| `DAY` | Simulation day |
| `SURFACE_VARIABLES` | Required ERA5 surface variables |
| `PRESSURE_VARIABLES` | Required ERA5 pressure-level variables |
| `LEVEL` | Corresponding pressure levels |
| `MODE` | Simulation configuration |

### Available simulation modes

| Mode | Description |
|---|---|
| `surface` | Surface atmospheric variables only |
| `pressure` | Pressure-level variables only |
| `both` | Surface and pressure-level variables |

**Important considerations:**

- Change the date to the period you want to simulate.
- Select the atmospheric variables required for your experiment.
- Ensure pressure levels correspond to the selected pressure-level variables.
- Use a supported simulation mode.
- Make sure the selected variables are supported by the ERA5 download and processing scripts.

The configuration above is an example. You are responsible for adapting the namelist to your own experiment.

## 6. Download WRF Geographical Static Data

**MANDATORY: WRF requires geographical static datasets to perform its preprocessing and numerical simulations.**

These datasets are different from ERA5 atmospheric data and are NOT automatically downloaded by WRF-GEN.

### Step 1: Download the geographical data

Visit the official NCAR WPS geographical data download page:

https://www2.mmm.ucar.edu/wrf/users/download/get_sources_wps_geog.html

Download the appropriate high-resolution geographical static data package.

Select the geographical datasets and resolutions suitable for your simulation domain.

### Step 2: Extract the downloaded data

Extract the downloaded geographical data into the project's `wrf_inputs/` directory.

The expected structure is:

```text
WRF-GEN/
│
├── wrf_inputs/
│   └── WPS_GEOG/
│       ├── geog_data_res/
│       ├── albedo_ncep/
│       ├── landuse_30s/
│       ├── soiltype_top_30s/
│       └── ...
```

The directory names above are illustrative. Actual contents depend on the geographical datasets downloaded.

### Step 3: Verify the installation

Make sure the extracted geographical datasets are accessible inside:

```text
WRF-GEN/wrf_inputs/WPS_GEOG/
```

The expected path inside the Docker container is:

```text
/app/wrf_inputs/WPS_GEOG/
```

Ensure that the WPS configuration points to the correct geographical data directory.

> **Without the required geographical static data, WRF preprocessing and simulation will fail.**

## 7. Build and Run WRF-GEN

After completing the previous steps, you can build the Docker image and launch the simulation.

### Step 1: Build the Docker image

From the root directory of the repository:

```bash
docker build -t wrf-gen-project:latest .
```

The Docker image contains the required software environment.

You only need to rebuild it when the Dockerfile or its dependencies change.

### Step 2: Run the simulation

**Linux/macOS:**

```bash
docker run -it --rm \
    --name wrfgen_run \
    -v "$(pwd)":/app \
    -v "$HOME/.cdsapirc":/root/.cdsapirc:ro \
    wrf-gen-project:latest
```

**Windows PowerShell:**

```powershell
docker run -it --rm `
    --name wrfgen_run `
    -v "${PWD}:/app" `
    -v "$HOME/.cdsapirc:/root/.cdsapirc:ro" `
    wrf-gen-project:latest
```

The project directory is mounted inside the container at `/app`.

This allows the container to access:

- Simulation configuration files.
- Python and Bash scripts.
- WRF geographical static data.
- Intermediate datasets.
- Simulation outputs.

Once launched, the automated pipeline executes the configured workflow.

---

## 8. How WRF-GEN Works

Traditional numerical weather prediction generally produces a deterministic forecast from a single initial atmospheric state.

However, the atmosphere is a chaotic system. Small uncertainties in initial conditions can lead to significantly different forecast outcomes.

Ensemble forecasting addresses this uncertainty by running multiple simulations with slightly different initial atmospheric conditions.

WRF-GEN introduces an AI-based approach to generate these atmospheric perturbations.

### Workflow

**1. ERA5 Data Acquisition**

The framework downloads historical atmospheric variables from the Copernicus Climate Data Store.

**2. AI-Based Ensemble Generation**

TABGAN generates alternative atmospheric states using the ERA5 baseline data.

**3. Perturbation Scaling**

A scaling factor controls the amplitude of the AI-generated perturbations:

```text
New Weather Member =
Baseline ERA5 + alpha * (AI Generated Variation - Baseline ERA5)
```

The parameter `alpha` controls the contribution of the AI-generated variation.

**4. WRF Numerical Simulation**

The generated atmospheric members are processed by the WRF model.

The control simulation (`ens0`) and generated ensemble members (`ens1` to `ens10`) produce multiple weather scenarios.

**5. Forecast Outputs**

The resulting simulations provide atmospheric fields that can be analyzed to evaluate forecast uncertainty and ensemble performance.

---

## 9. Project Structure

The main project directories are organized as follows:

```text
WRF-GEN/
│
├── bash_scripts/
│   └── Automated execution scripts
│
├── python_scripts/
│   └── ERA5 processing and TABGAN scripts
│
├── namelists/
│   └── Simulation configuration files
│
├── wrf_inputs/
│   ├── WPS_GEOG/
│   │   └── WRF geographical static data
│   └── Other required WRF input files
│
├── Dockerfile
├── README.md
└── LICENSE
```

### Main directories

| Directory | Purpose |
|---|---|
| `bash_scripts/` | Controls and automates the simulation pipeline |
| `python_scripts/` | ERA5 processing and AI ensemble generation |
| `namelists/` | Simulation configuration files |
| `wrf_inputs/` | Geographical static data and other WRF input files |

Simulation outputs and intermediate datasets are generated according to the pipeline configuration.

---

## 10. Troubleshooting

### Missing configuration file `/root/.cdsapirc`

**Cause:** Docker cannot access your CDS API credentials.

**Solution:**

Check that the file exists:

```bash
ls -l ~/.cdsapirc
```

Verify that the volume mount in the Docker command is correct.

### HTTP 403 Forbidden during ERA5 download

**Cause:** The CDS account may not have accepted the dataset terms, or the API credentials may be incorrect.

**Solution:**

1. Log in to your CDS account.
2. Accept the terms of the requested ERA5 dataset.
3. Verify your `.cdsapirc` credentials.

### WRF geographical data not found

**Cause:** The required geographical datasets are missing or the configured directory is incorrect.

**Solution:**

1. Download the WPS geographical static data from NCAR.
2. Extract them into `wrf_inputs/WPS_GEOG/`.
3. Verify the geographical data path used by WPS.

### Incorrect namelist configuration

**Cause:** The namelist contains unsupported variables, incorrect pressure levels, or an invalid simulation mode.

**Solution:**

Review your namelist and ensure that its parameters are compatible with the ERA5 download and processing scripts.

### Insufficient disk space

**Cause:** ERA5 datasets, generated ensemble members, and WRF outputs can require significant storage.

**Solution:**

Check available disk space:

```bash
df -h
```

Ensure sufficient storage is available before starting large simulations.

---

## 11. License

WRF-GEN is distributed under the MIT License.

See [LICENSE](LICENSE) for details.

---

## Acknowledgments

WRF-GEN builds upon several open-source scientific tools and datasets:

- [Weather Research and Forecasting Model (WRF)](https://www.mmm.ucar.edu/models/wrf)
- [WRF Preprocessing System (WPS)](https://www2.mmm.ucar.edu/wrf/users/wps_overview.html)
- [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)
- [ERA5 Reanalysis](https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5)
- TABGAN and associated AI-based ensemble generation methods.

**WRF-GEN — Combining Artificial Intelligence and Numerical Weather Prediction for Ensemble Weather Forecasting.**
