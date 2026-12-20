#!/bin/sh
# Проверка уже выданной десятки. Нет режима нового выпуска или сетевых запросов.
set -eu
cd "$(dirname "$0")/../../../.."
F=docs/plany/gibrid/fundamental_2133
B=docs.plany.gibrid.fundamental_2133
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
module() {
    program=$1
    shift
    python3 -B -W error -m "$B.$program" "$@"
}
case "${1:-audit}" in
    audit|full) ;;
    *) printf '%s\n' 'audit | full' >&2; exit 2 ;;
esac
for s in history derivatives liquidity figure; do python3 -B -W error "$F/$s.py"; done
module audit
module process
module verify_support
if [ "${1:-audit}" = full ]; then
    if [ -z "${GIBRID_CACHE:-}" ]; then
        scratch=$(mktemp -d "${TMPDIR:-/tmp}/g006curve.XXXXXXXX")
        export GIBRID_CACHE="$scratch/bank"
        printf '%s\n' "GIBRID_CACHE=$GIBRID_CACHE"
    fi
    sh docs/plany/gibrid/waves_1634/run.sh rebuild
    module verify_path --bank
    for s in verify_features verify_extend verify_fit joint; do module "$s"; done
    module limits 0
    module limits 1
    module release --replay
    for s in effects verify_effects verify_bands separate regime verify_regime support; do module "$s"; done
fi
