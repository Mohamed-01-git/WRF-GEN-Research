#!/bin/bash
# WRF-GEN safe cleanup. Default is a DRY RUN.
#   bash cleanup.sh              -> verify and report only
#   DRY_RUN=0 bash cleanup.sh    -> really delete

set -Eeuo pipefail

PROJECT="$HOME/workdir"
SOURCE="$PROJECT/datasets"
STATUS_ROOT="$PROJECT/wrf_status"
DEST="${DEST:-gdrive:WRF-GEN}"

LOCK_FILE="/tmp/wrfgen-rclone-upload.lock"
LOG_DIR="$HOME/.local/state/wrfgen"
LOG_FILE="$LOG_DIR/cleanup.log"

DRY_RUN="${DRY_RUN:-1}"
EXPECTED_WRF_FILES=25
ENSEMBLES=(ens0 ens1 ens2 ens3 ens4 ens5 ens6 ens7 ens8 ens9 ens10)

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

log() { echo "[$(date +%F\ %T)] $*"; }

echo
echo "================================================"
log "WRF-GEN SAFE CLEANUP  (DRY_RUN=$DRY_RUN)"
echo "================================================"

# ---------------- lock (shared with the upload job) ----------------
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    log "Another transfer is running. Skipping."
    exit 0
fi

# ---------------- sanity checks ----------------
[[ -d "$SOURCE" && -d "$STATUS_ROOT" ]] || { log "Missing datasets or wrf_status."; exit 1; }
SOURCE_REAL="$(realpath -e "$SOURCE")"

if ! timeout 60s rclone lsd "${DEST%%:*}:" >/dev/null 2>&1; then
    log "ERROR: Google Drive unavailable."
    exit 1
fi

# ---------------- helpers ----------------
count_wrf() {
    local d="$1"
    if [[ -d "$d" ]]; then
        find "$d" -maxdepth 1 -type f -name 'wrfout_d01_*' | wc -l | tr -d ' '
    else
        echo 0
    fi
}

# Everything local must exist on Drive with matching checksums.
verify_on_drive() {
    local local_dir="$1" remote="$2"
    if [[ -z "$(find "$local_dir" -type f -print -quit)" ]]; then
        log "  local folder empty, refusing: $local_dir"
        return 1
    fi
    rclone check "$local_dir" "$remote" --one-way
}

safe_rm() {
    local real
    real="$(realpath -e -- "$1")" || return 1
    if [[ "$real" != "$SOURCE_REAL"/* ]]; then
        log "SAFETY: $real is outside $SOURCE_REAL"
        return 1
    fi
    if [[ "$DRY_RUN" == "1" ]]; then
        log "  [DRY RUN] would delete $real ($(du -sh "$real" | cut -f1))"
        return 0
    fi
    rm -rf -- "$real"
    log "  deleted $real"
}

# run_* only contains symlinks into ~/Build_WRF: unlink them, never follow.
remove_run_dir() {
    local d="$1"
    [[ -d "$d" ]] || return 0
    if [[ "$DRY_RUN" == "1" ]]; then
        log "  [DRY RUN] would delete run dir $d"
        return 0
    fi
    find -P "$d" -maxdepth 1 -type l -delete
    safe_rm "$d"
}

sim_complete() {
    local sim="$1" e n
    if [[ ! -f "$STATUS_ROOT/tabgan_${sim}/tabgan.done" ]]; then
        log "KEEP $sim: TabGAN incomplete"; return 1
    fi
    for e in "${ENSEMBLES[@]}"; do
        if [[ ! -f "$STATUS_ROOT/$sim/$e.done" ]]; then
            log "KEEP $sim: missing $e.done"; return 1
        fi
        n="$(count_wrf "$SOURCE/$sim/$e/wrf_out")"
        if [[ "$n" -ne "$EXPECTED_WRF_FILES" ]]; then
            log "KEEP $sim: $e has $n/$EXPECTED_WRF_FILES wrfout files"; return 1
        fi
    done
}

# ============================================================
# PASS 1: simulations (TabGAN + WRF output + run dir)
# ============================================================
declare -A CLEAN=()      # sims cleaned (or that would be, in dry run)
cleaned=0; kept=0

for ts in "$STATUS_ROOT"/tabgan_sim_*; do
    [[ -d "$ts" ]] || continue
    sim="$(basename "$ts")"; sim="${sim#tabgan_}"

    if [[ ! "$sim" =~ ^sim_([0-9]{4})_([0-9]{2})_([0-9]{2})_(surface|pressure|both)$ ]]; then
        log "SKIP unexpected name: $sim"; continue
    fi
    Y="${BASH_REMATCH[1]}"; M="${BASH_REMATCH[2]}"; D="${BASH_REMATCH[3]}"; MODE="${BASH_REMATCH[4]}"

    if [[ -f "$STATUS_ROOT/$sim/cleaned.done" ]]; then
        CLEAN["$sim"]=1; continue
    fi

    if pgrep -f "namelist_${Y}_${M}_${D}_${MODE}" >/dev/null 2>&1; then
        log "KEEP $sim: all.sh still running"; kept=$((kept+1)); continue
    fi

    SIM_DIR="$SOURCE/$sim"
    [[ -d "$SIM_DIR" ]] || { log "KEEP $sim: no sim dir"; kept=$((kept+1)); continue; }

    if ! sim_complete "$sim"; then kept=$((kept+1)); continue; fi

    log "WRF COMPLETE: $sim, verifying on Drive..."
    if ! verify_on_drive "$SIM_DIR" "$DEST/$sim"; then
        log "KEEP $sim: Drive verification FAILED"; kept=$((kept+1)); continue
    fi
    log "  Drive verification OK"

    safe_rm "$SIM_DIR"
    remove_run_dir "$SOURCE/run_${Y}_${M}_${D}_${MODE}"

    if [[ "$DRY_RUN" != "1" ]]; then
        touch "$STATUS_ROOT/$sim/cleaned.done"
    fi
    CLEAN["$sim"]=1
    cleaned=$((cleaned+1))
done

# ============================================================
# PASS 2: datain_YYYY_MM_DD (only when no nearby sim still needs it)
# ============================================================
for di in "$SOURCE"/datain_*; do
    [[ -d "$di" ]] || continue
    name="$(basename "$di")"
    if [[ ! "$name" =~ ^datain_([0-9]{4})_([0-9]{2})_([0-9]{2})$ ]]; then continue; fi
    day="${BASH_REMATCH[1]}-${BASH_REMATCH[2]}-${BASH_REMATCH[3]}"

    blocked=0; has_own=0
    for off in -2 -1 0 1; do
        e="$(date -d "$day $off days" +%Y_%m_%d)"
        for ts in "$STATUS_ROOT"/tabgan_sim_${e}_*; do
            [[ -d "$ts" ]] || continue
            s="$(basename "$ts")"; s="${s#tabgan_}"
            [[ "$off" -eq 0 ]] && has_own=1
            if [[ -z "${CLEAN[$s]:-}" ]]; then
                log "KEEP $name: $s not cleaned yet"
                blocked=1
            fi
        done
    done

    if [[ "$has_own" -eq 0 ]]; then log "KEEP $name: no sim for that date"; continue; fi
    [[ "$blocked" -eq 1 ]] && continue

    log "Verifying $name on Drive..."
    if verify_on_drive "$di" "$DEST/$name"; then
        safe_rm "$di"
    else
        log "KEEP $name: Drive verification FAILED (is datain uploaded?)"
    fi
done

echo
log "FINISHED: sims cleaned=$cleaned, kept=$kept, DRY_RUN=$DRY_RUN" 
