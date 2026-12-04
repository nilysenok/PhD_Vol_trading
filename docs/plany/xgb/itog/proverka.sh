#!/bin/bash
# Сгенерировано itog_cmds.py; правка — через генератор.
cd "$(dirname "$0")/../../../.." || exit 2
bad=0
echo "== h5"
OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.h5_main --check || { echo "КРАСНОЕ: h5"; bad=1; }
echo "== h22"
OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.h22_run --check || { echo "КРАСНОЕ: h22"; bad=1; }
echo "== spec"
OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --check || { echo "КРАСНОЕ: spec"; bad=1; }
echo "== razl"
OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.razl_run --check || { echo "КРАСНОЕ: razl"; bad=1; }
echo "== tabl28"
OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.tabl28_run --check || { echo "КРАСНОЕ: tabl28"; bad=1; }
echo "== итог"
OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.itog_run --check || { echo "КРАСНОЕ: итог"; bad=1; }
echo "== лестница XL6"
OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.lest_xg5.run --check || { echo "КРАСНОЕ: лестница XL6"; bad=1; }
echo "== pytest"
OMP_NUM_THREADS=2 python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_xg5_decide.py tests/test_gl3v_lest_xg5_popravka.py tests/test_gl3v_lest_xg5_report.py tests/test_gl3v_lest_xg5_series.py tests/test_gl3v_lest_xg5_spec.py tests/test_gl3v_xgbfix_h22_boot.py tests/test_gl3v_xgbfix_h22_boot2.py tests/test_gl3v_xgbfix_h22_core.py tests/test_gl3v_xgbfix_h22_cover.py tests/test_gl3v_xgbfix_h22_d1.py tests/test_gl3v_xgbfix_h22_dates.py tests/test_gl3v_xgbfix_h22_krug2.py tests/test_gl3v_xgbfix_h22_mut.py tests/test_gl3v_xgbfix_h22_pair.py tests/test_gl3v_xgbfix_h22_real.py tests/test_gl3v_xgbfix_h22_sverka.py tests/test_gl3v_xgbfix_h5_calc.py tests/test_gl3v_xgbfix_h5_doc.py tests/test_gl3v_xgbfix_h5_pack.py tests/test_gl3v_xgbfix_h5_r2.py tests/test_gl3v_xgbfix_itog_known.py tests/test_gl3v_xgbfix_itog_mut.py tests/test_gl3v_xgbfix_razl_core.py tests/test_gl3v_xgbfix_razl_files.py tests/test_gl3v_xgbfix_razl_ladder.py tests/test_gl3v_xgbfix_razl_literals.py tests/test_gl3v_xgbfix_razl_md.py tests/test_gl3v_xgbfix_razl_nodes.py tests/test_gl3v_xgbfix_razl_refuse.py tests/test_gl3v_xgbfix_razl_sha.py tests/test_gl3v_xgbfix_razl_shag1.py tests/test_gl3v_xgbfix_razl_trees.py tests/test_gl3v_xgbfix_spec_cal.py tests/test_gl3v_xgbfix_spec_cal_doc.py tests/test_gl3v_xgbfix_spec_calc.py tests/test_gl3v_xgbfix_spec_mut.py tests/test_gl3v_xgbfix_spec_real.py tests/test_gl3v_xgbfix_spec_win.py tests/test_gl3v_xgbfix_tabl28_how.py tests/test_gl3v_xgbfix_tabl28_note.py tests/test_gl3v_xgbfix_tabl28_src.py || { echo "КРАСНОЕ: pytest"; bad=1; }
if [ "$bad" -eq 0 ]; then echo "XGB ПРОВЕРКА: ЗЕЛЁНАЯ"; exit 0; fi
echo "XGB ПРОВЕРКА: КРАСНАЯ"
exit 1
