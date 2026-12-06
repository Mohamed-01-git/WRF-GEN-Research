#!/bin/bash

set -Eeuo pipefail

# ============================================================
# WRF-GEN AUTOMATIC UPLOADER
# ============================================================

PROJECT="$HOME/workdir"
SOURCE="$PROJECT/datasets"
STATUS_ROOT="$PROJECT/wrf_status"
DEST="gdrive:WRF-GEN"

LOG_DIR="$HOME/.local/state/wrfgen"
LOG_FILE="$LOG_DIR/upload.log"

LOCK_FILE="/tmp/wrfgen-rclone-upload.lock"

mkdir -p "$LOG_DIR"

exec >> "$LOG_FILE" 2>&1

echo
echo "=================================================="
echo "WRF-GEN UPLOADER: $(date)"
echo "=================================================="

# ------------------------------------------------------------
# Prevent concurrent upload executions
# ------------------------------------------------------------

exec 9>"$LOCK_FILE"

if ! flock -n 9; then
    echo "Another upload process is running. Exiting."
    exit 0
fi

# ------------------------------------------------------------
# Check source directory
# ------------------------------------------------------------

if [[ ! -d "$SOURCE" ]]; then
    echo "No datasets directory: $SOURCE"
    exit 0
fi

# ------------------------------------------------------------
# Check Google Drive connection
# ------------------------------------------------------------

if ! timeout 30s rclone lsd "$DEST" >/dev/null 2>&1; then
    echo "Google Drive unavailable. Exiting."
    exit 1
fi

FOUND=0

# ------------------------------------------------------------
# Common rclone upload function
# ------------------------------------------------------------

upload_folder() {

    local SRC="$1"
    local DST="$2"
    local NAME="$3"

    echo
    echo "Uploading: $NAME"

    if rclone copy "$SRC" "$DST" \
        --min-age 2m \
        --transfers 4 \
        --checkers 8 \
        --retries 5 \
        --low-level-retries 10 \
        --log-level INFO; then

        echo "SUCCESS: $NAME"
    else
        echo "ERROR: $NAME"
        return 1
    fi
}

# ============================================================
# 1. UPLOAD INPUT DATASETS
# ============================================================

echo
echo "========== INPUT DATASETS =========="

for DIR in "$SOURCE"/datain*; do

    [[ -d "$DIR" ]] || continue

    FOUND=1

    NAME=$(basename "$DIR")

    upload_folder \
        "$DIR" \
        "$DEST/$NAME" \
        "$NAME" || true

done

# ============================================================
# 2. UPLOAD COMPLETED TABGAN SIMULATIONS
# ============================================================

echo
echo "========== TABGAN SIMULATIONS =========="

for STATUS in "$STATUS_ROOT"/tabgan_sim_*; do

    [[ -d "$STATUS" ]] || continue
    [[ -f "$STATUS/tabgan.done" ]] || continue

    NAME=$(basename "$STATUS")
    NAME="${NAME#tabgan_}"

    DIR="$SOURCE/$NAME"

    [[ -d "$DIR" ]] || continue

    FOUND=1

    upload_folder \
        "$DIR" \
        "$DEST/$NAME" \
        "$NAME" || true

done

# ============================================================
# 3. UPLOAD COMPLETED WRF ENSEMBLES
# ============================================================

echo
echo "========== WRF ENSEMBLES =========="

for STATUS in "$STATUS_ROOT"/sim_*; do

    [[ -d "$STATUS" ]] || continue

    SIM_NAME=$(basename "$STATUS")

    for MARKER in "$STATUS"/ens*.done; do

        [[ -f "$MARKER" ]] || continue

        ENS_NAME=$(basename "$MARKER" .done)

        WRF_DIR="$SOURCE/$SIM_NAME/$ENS_NAME/wrf_out"

        [[ -d "$WRF_DIR" ]] || {
            echo "Missing WRF output: $WRF_DIR"
            continue
        }

        FOUND=1

        upload_folder \
            "$WRF_DIR" \
            "$DEST/$SIM_NAME/$ENS_NAME/wrf_out" \
            "$SIM_NAME/$ENS_NAME"

    done

done

# ============================================================
# FINISH
# ============================================================

if [[ "$FOUND" -eq 0 ]]; then
    echo "No eligible data found. Nothing to upload."
fi

echo
echo "Uploader finished: $(date)"
echo "=================================================="
