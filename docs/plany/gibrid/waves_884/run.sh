#!/bin/sh
# Use from any directory. Reproduction has no new DEV scores or access to final tests.
set -eu
cd "$(dirname "$0")/../../../.."
export PYTHONDONTWRITEBYTECODE=1
package=docs.plany.gibrid.waves_884
run_module() {
    module="$1"
    shift
    python3 -B -W error -m "$package.$module" "$@"
}
check_series() {
    for number in 1 2 3 4 5; do
        run_module validate "$number"
    done
    run_module review
    run_module by_name
}
case "${1:-check}" in
    check)
        check_series
        for fixture in test test2 test3 test4 test5 score_probe tail_probe; do run_module "$fixture"; done ;;
    replay)
        for number in 1 2; do run_module experiment "$number" --replay; done
        for runner in third fourth fifth; do run_module "$runner" --replay; done
        for number in 1 2 3 4 5; do run_module validate "$number"; done ;;
    probe) run_module score_probe; run_module tail_probe ;;
    stress) run_module stress ;;
    report) run_module review ;;
    continue|preview)
        test "$(git branch --show-current)" = gl3-v-gibrid
        test "$(basename "$(git rev-parse --show-toplevel)")" = PhD_Vol_trading_gl3v_gibrid
        check_series
        if [ "$1" = preview ]; then set -- --preview; else set --; fi
        exec sh .claude/kanon/codex-auto.sh "$@" - <docs/plany/gibrid/waves_884/CONTINUE.txt ;;
    next) check_series; cat docs/plany/gibrid/waves_884/NEXT.md ;;
    *) echo "Usage: sh run.sh [check|replay|probe|stress|report|next|preview|continue]" >&2; exit 2 ;;
esac
