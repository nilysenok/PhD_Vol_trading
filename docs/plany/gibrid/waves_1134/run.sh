#!/bin/sh
# Default is read-only verification of the released development series.
set -eu
cd "$(dirname "$0")/../../../.."
export PYTHONDONTWRITEBYTECODE=1
package=docs.plany.gibrid.waves_1134
folder=docs/plany/gibrid/waves_1134
run_module() {
    module="$1"
    shift
    python3 -B -W error -m "$package.$module" "$@"
}
check_series() {
    run_module joint
    run_module extension
    run_module reconcile
    run_module switch
    run_module readiness
    run_module personal
    run_module summary
    run_module report
}
case "${1:-check}" in
    check)
        check_series
        for test_name in test test_next test_third test_fourth test_fifth test_sync test_sixth test_seventh test_eighth target_dispersion test_ninth test_tenth; do
            run_module "$test_name"
        done ;;
    replay)
        for wave in 1 2; do run_module runner "$wave" --replay; done
        for wave in 3 4 5 6 7 8 9 10; do run_module "run$wave" "$wave" --replay; done
        run_module bound
        run_module hull
        run_module screen
        run_module feasibility
        run_module target_bound
        check_series ;;
    source)
        run_module test_sync
        run_module sync ;;
    bounds) run_module bound; run_module hull; run_module screen; run_module feasibility; run_module target_bound ;;
    report) check_series ;;
    next) check_series; cat "$folder/NEXT1634.md" ;;
    preview|continue)
        test "$(git branch --show-current)" = gl3-v-gibrid
        test "$(basename "$(git rev-parse --show-toplevel)")" = PhD_Vol_trading_gl3v_gibrid
        check_series
        if [ "$1" = preview ]; then set -- --preview; else set --; fi
        exec sh .claude/kanon/codex-auto.sh "$@" - <"$folder/CONTINUE.txt" ;;
    *) echo "Usage: sh run.sh [check|report|replay|bounds|source|next|preview|continue]" >&2; exit 2 ;;
esac
