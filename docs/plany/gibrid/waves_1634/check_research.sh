#!/bin/sh
set -eu
cd "$(dirname "$0")/../../../.."
P=docs/plany/gibrid/waves_1634
A=docs.plany.gibrid.waves_1634
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -W error "$P/dm/diagnose.py" --check
python3 -B -W error "$P/dm_verify.py"
python3 -B -W error -m "$A.h1.source"
python3 -B -W error -m "$A.h1.check"
(cd "$P/h5" && python3 -B -W error breadth.py && python3 -B -W error verify.py && python3 -B -W error support.py)
python3 -B -W error "$P/h22/amplitude.py"
(cd "$P/selection" && python3 -B -W error test_selection.py && python3 -B -W error audit.py &&
 python3 -B -W error contribution.py && python3 -B -W error current.py)
(cd "$P" && shasum -c CLOCK.sha256 PATH.sha256 DUE.sha256)
for program in independent second verify2 verify3 verify4 verify5 verify6 verify7 verify8 verify9 verify10 verify11 verify12 verify13 verify14 verify15 verify16 verify17 verify_order verify_ordinal verify_path verify_clock verify_project verify_box verify_settle verify_hull verify_joint verify_scale
do
    python3 -B -W error -m "$A.$program"
done
python3 -B -W error -m "$A.audit"
