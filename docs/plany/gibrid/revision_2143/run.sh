#!/bin/sh
# Read-only reproduction in an existing or fresh verified early cache.
set -eu
cd "$(dirname "$0")/../../../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [ -z "${GIBRID_CACHE:-}" ]; then
    root=$(mktemp -d "${TMPDIR:-/tmp}/g006-revision.XXXXXXXX")
    export GIBRID_CACHE="$root/bank"
    printf 'GIBRID_CACHE=%s\n' "$GIBRID_CACHE"
fi
sh docs/plany/gibrid/waves_1634/run.sh rebuild
revision_check() {
    module=$1
    shift
    printf '\nChecking %s\n' "$module"
    python3 -B -W error -m "docs.plany.gibrid.revision_2143.$module" "$@"
}
revision_check measurement
revision_check contrast
revision_check verify_history --compare
for step in weights events timing verify_timing verify_laws verify_transfer verify_influence frontier verify_limits
do
    revision_check "$step"
done
revision_check issue --replay
revision_check verify_release
revision_check review
revision_check validate_sensitivity
revision_check order
revision_check secant
revision_check selection
revision_check transport
printf '%s\n' 'PASS revision 2143, no new issuance'
