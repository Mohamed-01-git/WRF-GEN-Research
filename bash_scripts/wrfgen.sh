#!/bin/sh


# ============================================================
# WPS GEOGRAPHICAL DATA
# ============================================================

GEOG_DIR="/data/WPS_GEOG"
GEOG_URL="https://www2.mmm.ucar.edu/wrf/src/wps_files/geog_high_res_mandatory.tar.gz"
GEOG_ARCHIVE="/tmp/geog_high_res_mandatory.tar.gz"

download_geog() {

    if [ -f "$GEOG_DIR/.download_complete" ]; then
        echo "WPS geographical data already available."
        return 0
    fi

    echo "WPS geographical data not found."
    echo "Downloading official NCAR high-resolution dataset..."

    mkdir -p "$GEOG_DIR"

    if [ ! -f "$GEOG_ARCHIVE" ]; then
        wget -c -O "$GEOG_ARCHIVE" "$GEOG_URL" || {
            echo "ERROR: WPS_GEOG download failed."
            return 1
        }
    fi

    echo "Extracting geographical data..."

    tar -xzf "$GEOG_ARCHIVE" -C "$GEOG_DIR" || {
        echo "ERROR: Extraction failed."
        return 1
    }

    # Mark successful extraction
    touch "$GEOG_DIR/.download_complete"

    # Remove compressed archive to save storage
    rm -f "$GEOG_ARCHIVE"

    echo "WPS geographical data installed successfully."
}

download_geog || exit 1

#======RUN THE WRFGEN SYSTEM===========================

root_dir="/app"

for yml in "$root_dir"/namelists/*.yml;do
        bash ./bash_scripts/all.sh $root_dir $yml
done
