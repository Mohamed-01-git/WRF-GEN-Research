#!/bin/bash

docker run -it --rm --name wrfgen \
    -v "$(pwd)/datasets:/app/datasets" \
    -v "$(pwd)/wrf_inputs/WPS_GEOG:/data/WPS_GEOG" \
    -v "$HOME/.cdsapirc:/root/.cdsapirc:ro" \
    wrfgen:latest
