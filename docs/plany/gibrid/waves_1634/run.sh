#!/bin/sh
# Default is read-only audit. There is intentionally no new issuance in this file.
set -eu
cd "$(dirname "$0")/../../../.."
P=docs/plany/gibrid/waves_1634
A=docs.plany.gibrid.waves_1634
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
module() {
    program=$1
    shift
    python3 -B -W error -m "$A.$program" "$@"
}
verified_cache() {
    if [ -z "${GIBRID_CACHE:-}" ]; then
        scratch=$(mktemp -d "${TMPDIR:-/tmp}/g006-series.XXXXXXXX")
        export GIBRID_CACHE="$scratch/bank"
        printf '%s\n' "GIBRID_CACHE=$GIBRID_CACHE"
    fi
    if [ ! -e "$GIBRID_CACHE" ]; then
        module bank "$GIBRID_CACHE"
    fi
    cmp "$P/SEAL.json" "$GIBRID_CACHE/seal.json"
    storage=$(dirname "$GIBRID_CACHE")
    if [ ! -f "$storage/paths-T2019.npz" ]; then module pathdata; fi
    if [ ! -f "$storage/clocks-T2019.npz" ]; then module clockdata; fi
    if [ ! -f "$storage/project-T2019.npz" ]; then module projection; fi
    if [ ! -f "$storage/ages-T2019.npz" ]; then module settlement; fi
    module h1.effect
}
check_screen() {
    case "$1" in
        10) module signed 10 ;;
        11) module soft ;;
        12) module soft_extra 12 ;;
        13) module coherent 13 ;;
        1|2|3|4|5|6|7|8|9|14|15|16|17) module screen "$1" ;;
        *) exit 2 ;;
    esac
}
diagnostics() {
    for experiment in box hull joint scale common regime_limit order refine ordinal extend bind cold finalbound
    do
        module "$experiment"
    done
}
case "${1:-check}" in
    check) sh "$P/check_research.sh"; module rounds 10 ;;
    audit) module audit; module rounds 10 ;;
    rebuild) verified_cache ;;
    replay)
        case "${2:-}" in 1|2|3|4|5|6|7|8|9|10) verified_cache; module run "$2" --replay ;; *) exit 2 ;; esac ;;
    bounds) verified_cache; check_screen "${2:?1-17}" ;;
    geometry) verified_cache; diagnostics ;;
    full)
        sh "$P/check_research.sh"
        module rounds 10
        verified_cache
        for g in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17; do check_screen "$g"; done
        for w in 1 2 3 4 5 6 7 8 9 10; do module run "$w" --replay; done
        diagnostics ;;
    *) printf '%s\n' 'check | audit | rebuild | replay 1-10 | bounds 1-17 | geometry | full'; exit 2 ;;
esac
