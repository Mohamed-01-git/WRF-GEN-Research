#!/bin/bash

set -Eeuo pipefail

# ============================================================
# 1. EXECUTION CONFIGURATION
# ============================================================

# WRF EXECUTION:
#   no  = TabGAN only
#   yes = TabGAN + WPS + WRF

RUN_WRF="yes"


# ============================================================
# 2. PATHS AND ARGUMENTS
# ============================================================

if [[ $# -lt 2 ]]; then
    echo "Usage: bash all.sh WORKDIR YAMLFILE"
    exit 1
fi

workdir="$(realpath "$1")"
yamlfile="$(realpath "$2")"

py_dir="${workdir}/python_scripts"
bash_dir="${workdir}/bash_scripts"
dataset_dir="${workdir}/datasets"
status_root="${workdir}/wrf_status"

if [[ ! -d "$py_dir" ]]; then
    echo "ERROR: python directory not found: $code_dir"
    exit 1
fi

if [[ ! -d "$bash_dir" ]]; then
    echo "ERROR: bash directory not found: $bash_dir"
    exit 1
fi

if [[ ! -f "$yamlfile" ]]; then
    echo "ERROR: YAML file not found: $yamlfile"
    exit 1
fi

if [[ "$RUN_WRF" != "yes" && "$RUN_WRF" != "no" ]]; then
    echo "ERROR: RUN_WRF must be yes or no."
    exit 1
fi

for cmd in yq python date find; do
    command -v "$cmd" >/dev/null 2>&1 || {
        echo "ERROR: Missing command: $cmd"
        exit 1
    }
done

mkdir -p "$dataset_dir" "$status_root"


# ============================================================
# 3. READ YAML CONFIGURATION
# ============================================================

YEAR=$(yq eval '.YEAR' "$yamlfile")
MONTH=$(yq eval '.MONTH' "$yamlfile")
DAY=$(yq eval '.DAY' "$yamlfile")

SURFACE_VARIABLES=$(yq eval '.SURFACE_VARIABLES' "$yamlfile")
PRESSURE_VARIABLES=$(yq eval '.PRESSURE_VARIABLES' "$yamlfile")

LEVEL=$(yq eval '.LEVEL' "$yamlfile")
MODE=$(yq eval '.MODE' "$yamlfile")

MODE=$(echo "$MODE" | tr '[:upper:]' '[:lower:]')

case "$MODE" in
    surface|pressure|both)
        ;;
    *)
        echo "ERROR: Invalid MODE in YAML: $MODE"
        exit 1
        ;;
esac

if ! date -d "${YEAR}-${MONTH}-${DAY}" >/dev/null 2>&1; then
    echo "ERROR: Invalid date in YAML."
    exit 1
fi

SIM_NAME="sim_${YEAR}_${MONTH}_${DAY}_${MODE}"

SIM_DIR="${dataset_dir}/${SIM_NAME}"

TABGAN_STATUS="${status_root}/tabgan_${SIM_NAME}"

WRF_STATUS="${status_root}/${SIM_NAME}"

mkdir -p "$SIM_DIR" "$TABGAN_STATUS"


# ============================================================
# 4. DISPLAY CONFIGURATION
# ============================================================

echo
echo "================================================"
echo "                WRF-GEN"
echo "================================================"

echo "WORKDIR       : $workdir"
echo "YAML          : $yamlfile"
echo "DATE          : ${YEAR}-${MONTH}-${DAY}"
echo "MODE          : $MODE"
echo "WRF           : $RUN_WRF"
echo "SIMULATION    : $SIM_NAME"

echo "================================================"


# ============================================================
# 5. CHECK TABGAN COMPLETION
# ============================================================

RUN_TABGAN="yes"

if [[ -f "${TABGAN_STATUS}/tabgan.done" ]]; then

    echo "TabGAN completion marker found."

    RUN_TABGAN="no"

    if [[ "$RUN_WRF" == "no" ]]; then
        echo "TabGAN already completed. Nothing to do."
        exit 0
    fi

    echo "Skipping TabGAN. Proceeding to WRF."

fi


# ============================================================
# 6. DOWNLOAD INPUT DATA
# ============================================================

if [[ "$RUN_TABGAN" == "yes" ]]; then

    echo
    echo "========== DOWNLOADING INPUT DATA =========="

            python "${py_dir}/get_single_level.py" \
                --root "$workdir" \
                --year "$YEAR" \
                --month "$MONTH" \
                --day "$DAY" \
                --mode "$MODE"

            python "${py_dir}/levels.py" \
                --root "$workdir" \
                --year "$YEAR" \
                --month "$MONTH" \
                --day "$DAY" \
                --mode "$MODE"
fi


# ============================================================
# 7. TABGAN GENERATION
# ============================================================

if [[ "$RUN_TABGAN" == "yes" ]]; then

    echo
    echo "========== TABGAN GENERATION =========="

    # Clean old index files
    rm -f "${SIM_DIR}"/*.idx

    rm -f "${dataset_dir}/datain_${YEAR}_${MONTH}_${DAY}"/*.idx

    # --------------------------------------------------------
    # SURFACE
    # --------------------------------------------------------

    if [[ "$MODE" == "surface" || "$MODE" == "both" ]]; then

        echo "Running surface TabGAN..."

        python "${py_dir}/tabgan_code.py" \
            --root "$workdir" \
            --year "$YEAR" \
            --month "$MONTH" \
            --day "$DAY" \
            --target_variables $SURFACE_VARIABLES \
            --mode "$MODE"

        echo "Surface TabGAN completed."

    fi


    # --------------------------------------------------------
    # PRESSURE
    # --------------------------------------------------------

    if [[ "$MODE" == "pressure" || "$MODE" == "both" ]]; then

        echo "Running pressure TabGAN..."

        python "${py_dir}/tabgan_level.py" \
            --root "$workdir" \
            --year "$YEAR" \
            --month "$MONTH" \
            --day "$DAY" \
            --target_variables $PRESSURE_VARIABLES \
            --level $LEVEL \
            --mode "$MODE"

        echo "Pressure TabGAN completed."

    fi


    # --------------------------------------------------------
    # TABGAN COMPLETION
    # --------------------------------------------------------

    touch "${TABGAN_STATUS}/tabgan.done"

    echo "TabGAN generation completed."

else

    echo "Skipping TabGAN generation."

fi


# ============================================================
# 8. SKIP WRF IF DISABLED
# ============================================================

if [[ "$RUN_WRF" == "no" ]]; then
	
    mkdir -p "$WRF_STATUS"
    touch "$WRF_STATUS/wrf.skipped"

    echo
    echo "================================================"
    echo "               EXECUTION FINISHED"
    echo "================================================"

    echo "TabGAN : COMPLETED"
    echo "WPS   : SKIPPED"
    echo "WRF   : SKIPPED"

    echo "Simulation: $SIM_DIR"

    echo "================================================"

    exit 0

fi


# ============================================================
# 9. WRF PREPARATION
# ============================================================

echo
echo "========== WRF PREPARATION =========="

WPS_BUILD="/WPS"
WRF_BUILD="/WRF"

NAMELIST_DIR="${workdir}/wrf_inputs"

if [[ ! -d "$WRF_BUILD" ]]; then
    echo "ERROR: WRF installation not found: $WRF_BUILD"
    exit 1
fi

if [[ ! -d "$NAMELIST_DIR" ]]; then
    echo "ERROR: Namelist directory not found: $NAMELIST_DIR"
    exit 1
fi

for file in namelist.wps namelist.input met.txt ml.txt pl.txt; do
    if [[ ! -f "${NAMELIST_DIR}/${file}" ]]; then
        echo "ERROR: Missing ${NAMELIST_DIR}/${file}"
        exit 1
    fi
done


# ============================================================
# 10. CALCULATE WRF DATES
# ============================================================

START_DATE=$(date -d "${YEAR}-${MONTH}-${DAY} -1 days" \
    "+%Y-%m-%d 00:00:00")

END_DATE=$(date -d "${YEAR}-${MONTH}-${DAY} +2 days" \
    "+%Y-%m-%d 00:00:00")

START_DATE_UNDERSCORE=$(echo "$START_DATE" | sed 's/ /_/')
END_DATE_UNDERSCORE=$(echo "$END_DATE" | sed 's/ /_/')

START_YEAR=$(date -d "$START_DATE" +%Y)
START_MONTH=$(date -d "$START_DATE" +%m)
START_DAY=$(date -d "$START_DATE" +%d)
START_HOUR=$(date -d "$START_DATE" +%H)

END_YEAR=$(date -d "$END_DATE" +%Y)
END_MONTH=$(date -d "$END_DATE" +%m)
END_DAY=$(date -d "$END_DATE" +%d)
END_HOUR=$(date -d "$END_DATE" +%H)

start_seconds=$(date -d "$START_DATE" +%s)
end_seconds=$(date -d "$END_DATE" +%s)

diff_seconds=$((end_seconds - start_seconds))

run_days=$((diff_seconds / 86400))
run_hours=$(((diff_seconds % 86400) / 3600))


# ============================================================
# 11. CREATE WRF RUN DIRECTORY
# ============================================================

run_dir="${dataset_dir}/run_${YEAR}_${MONTH}_${DAY}_${MODE}"

mkdir -p "$run_dir"

ln -sfn "$WPS_BUILD"/ "$run_dir/"
ln -sfn "$WRF_BUILD"/ "$run_dir/"

WPS="${run_dir}/WPS/namelist.wps"
INPUT="${run_dir}/WRF/run/namelist.input"

MET="${run_dir}/WPS/met.txt"
ML="${run_dir}/WPS/ml.txt"
PL="${run_dir}/WPS/pl.txt"

cp "${NAMELIST_DIR}/namelist.wps" "$WPS"
cp "${NAMELIST_DIR}/namelist.input" "$INPUT"

cp "${NAMELIST_DIR}/met.txt" "$MET"
cp "${NAMELIST_DIR}/ml.txt" "$ML"
cp "${NAMELIST_DIR}/pl.txt" "$PL"


# ============================================================
# 12. UPDATE WRF NAMELISTS
# ============================================================

for FILE in "$WPS" "$ML" "$PL" "$MET"; do

    sed -i "s/^ start_date.*/ start_date = '${START_DATE_UNDERSCORE}',/" "$FILE"

    sed -i "s/^ end_date.*/ end_date   = '${END_DATE_UNDERSCORE}',/" "$FILE"

done

sed -i "s/^ start_year.*/ start_year = ${START_YEAR},/" "$INPUT"
sed -i "s/^ start_month.*/ start_month = ${START_MONTH},/" "$INPUT"
sed -i "s/^ start_day.*/ start_day = ${START_DAY},/" "$INPUT"
sed -i "s/^ start_hour.*/ start_hour = ${START_HOUR},/" "$INPUT"

sed -i "s/^ end_year.*/ end_year = ${END_YEAR},/" "$INPUT"
sed -i "s/^ end_month.*/ end_month = ${END_MONTH},/" "$INPUT"
sed -i "s/^ end_day.*/ end_day = ${END_DAY},/" "$INPUT"
sed -i "s/^ end_hour.*/ end_hour = ${END_HOUR},/" "$INPUT"

sed -i "s/^ run_days.*/ run_days = ${run_days},/" "$INPUT"
sed -i "s/^ run_hours.*/ run_hours = ${run_hours},/" "$INPUT"



# ============================================================
# 13. WPS + WRF ENSEMBLES
# ============================================================

count_wrf() {
    local d="$1"
    if [[ -d "$d" ]]; then
        find "$d" -maxdepth 1 -type f -name 'wrfout_d01_*' | wc -l | tr -d ' '
    else
        echo 0
    fi
}

mkdir -p "$WRF_STATUS"
rm -f "$WRF_STATUS/wrf.skipped"

echo
echo "========== WRF EXECUTION =========="

for i in $(seq 0 10); do

    ENS="ens${i}"
    MARKER="${WRF_STATUS}/${ENS}.done"
    OUT_DIR="${SIM_DIR}/${ENS}/wrf_out"

    if [[ -f "$MARKER" ]]; then
        echo "SKIPPING ${ENS}: completion marker exists."
        continue
    fi

    NFILES=$(count_wrf "$OUT_DIR")

    if [[ "$NFILES" -eq 25 ]]; then
        echo "SKIPPING ${ENS}: 25 existing WRF files."
        touch "$MARKER"
        continue
    fi

    echo "RUNNING ${ENS}: ${NFILES}/25 files."

    if bash "${bash_dir}/wps.sh" \
        "$YEAR" "$MONTH" "$DAY" "$ENS" "$MODE" "$workdir"; then

        NFILES_AFTER=$(count_wrf "$OUT_DIR")

        if [[ "$NFILES_AFTER" -eq 25 ]]; then
            touch "$MARKER"
            echo "COMPLETED ${ENS}: marker created."
        else
            echo "WARNING ${ENS}: ${NFILES_AFTER}/25 files."
        fi
    else
        echo "FAILED ${ENS}: WPS/WRF execution failed."
    fi

done


# ======Vizualise======

python ${py_dir}/visualise_wrfgen.py

# ============================================================
# 14. FINAL REPORT
# ============================================================

COMPLETED=$(find "$WRF_STATUS" -maxdepth 1 \
    -name 'ens*.done' -type f | wc -l)

echo
echo "================================================"
echo "               EXECUTION FINISHED"
echo "================================================"

echo "Simulation : $SIM_NAME"
echo "MODE       : $MODE"
echo "WRF        : ENABLED"
echo "Completed  : ${COMPLETED}/11 ensembles"

echo "================================================"

echo "OK !! !! !!"

