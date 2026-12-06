# WRF-GEN: AI-Powered Weather Forecasting Made Easy

[![Docker](https://img.shields.io/badge/Docker-openeuler%2Fwrf-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/openeuler/wrf)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**WRF-GEN** is an automated tool that combines real weather data with Artificial Intelligence (AI) to create weather forecasts. Normally, running weather models requires complex computer setups. This project wraps everything inside a **Docker container** so it runs smoothly on any computer with a single command.

---

## Beginner's Guide: How to Run This from Absolute Zero

If you are new to Docker or weather modeling, follow these 4 simple steps to get your first forecast running:

### Step 1: Install Docker on Your Computer
Docker is like a self-contained virtual box that runs our program without messing up your computer.
- Download and install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (for Windows/Mac) or Docker Engine (for Linux).

### Step 2: Get a Free Weather Data Account (Copernicus CDS)
Our tool downloads real weather maps from Europe's climate database.
1. Create a free account at [cds.climate.copernicus.eu](https://cds.climate.copernicus.eu/).
2. Go to the ERA5 dataset page on their website and click **"Agree to Terms"** (this is required, or downloads will fail).
3. Copy your API Key from your profile page and create a text file named `.cdsapirc` in your computer's home directory (`C:\Users\YourName\.cdsapirc` on Windows, or `~/.cdsapirc` on Linux/Mac) containing:
   ```ini
   url: https://cds.climate.copernicus.eu/api
   key: YOUR-USER-ID:YOUR-SECRET-API-KEY
   ```

### Step 3: Download the Project
Open your terminal or command prompt and clone this repository:
```bash
git clone -b docker https://github.com/Mohamed-01-git/WRF-GEN.git
cd WRF-GEN
```

### Step 4: Build and Run!
Build the container once, then run it. The program will automatically download weather data, generate AI variations, and run the weather simulation:

```bash
# Build the virtual environment
docker build -t wrf-gen-project:latest .

# Run the simulation (Windows users replace $(pwd) with ${PWD})
docker run -it --rm \
  --name wrfgen_run \
  -v "$(pwd)":/app \
  -v "$HOME/.cdsapirc":/root/.cdsapirc:ro \
  wrf-gen-project:latest
```

---

## How the AI Perturbation Works (Simple Explanation)

Traditional weather forecasting runs a single simulation. But weather is chaotic, so forecasters create an **ensemble** (multiple simulations with slight variations) to see what *might* happen.

Instead of using complex mathematical physics formulas to guess variations, **WRF-GEN** uses an AI model called **TABGAN**:
1. **Baseline Data:** We take real historical weather data from Copernicus (ERA5).
2. **AI Variations:** The AI generates 10 realistic alternative weather patterns.
3. **The Scaling Formula:** To ensure the AI doesn't create physically impossible weather, we blend the AI variation back into the baseline using a tuning factor (alpha):
   `New Weather Member = Baseline ERA5 + alpha * (AI Generated Variation - Baseline ERA5)`
4. **Simulation:** These 10 variations plus 1 baseline run through the official **WRF weather model** (`wrf.exe`) to produce 11 possible future weather outcomes!

---

## Project Folder Structure

Inside your project folder, you will find:
- **`bash_scripts/`**: The automated control scripts (`run_it.sh`) that kick off the pipeline.
- **`python_scripts/`**: Python scripts that talk to the weather database and run the AI.
- **`namelists/`**: Configuration files where you can change dates, locations, and weather settings.
- **`wrf_inputs/`**: Where downloaded weather files and final simulation outputs (`wrfout_*`) are saved.

---

## Troubleshooting Common Mistakes

- **Error: `Missing configuration file /root/.cdsapirc`**
  - *Fix:* Make sure you created the `.cdsapirc` file in your user home folder and that it is correctly mounted in the `docker run` command.
- **Error: `403 Forbidden` when downloading data**
  - *Fix:* You haven't accepted the dataset terms of use on the Copernicus website yet. Log into your CDS account and accept the ERA5 terms.

---

## License
Distributed under the MIT License. See [LICENSE](LICENSE) for details.
