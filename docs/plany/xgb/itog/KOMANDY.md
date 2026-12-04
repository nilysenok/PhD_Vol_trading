# Команды проверки XGBoost

Все команды запускаются из корня копии; только чтение, ничего не пишут. Одна команда на всё — `bash docs/plany/xgb/itog/proverka.sh` (печатает последней строкой «XGB ПРОВЕРКА: ЗЕЛЁНАЯ» или «КРАСНАЯ», код возврата 0 или 1).

## `--check` модулей

- h5: `OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.h5_main --check`
- h22: `OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.h22_run --check`
- spec: `OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --check`
- razl: `OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.razl_run --check`
- tabl28: `OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.tabl28_run --check`
- итог: `OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.itog_run --check`
- лестница XL6: `OMP_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.lest_xg5.run --check`

## pytest (явный список файлов)

```
OMP_NUM_THREADS=2 python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_xg5_decide.py tests/test_gl3v_lest_xg5_popravka.py tests/test_gl3v_lest_xg5_report.py tests/test_gl3v_lest_xg5_series.py tests/test_gl3v_lest_xg5_spec.py tests/test_gl3v_xgbfix_h22_boot.py tests/test_gl3v_xgbfix_h22_boot2.py tests/test_gl3v_xgbfix_h22_core.py tests/test_gl3v_xgbfix_h22_cover.py tests/test_gl3v_xgbfix_h22_d1.py tests/test_gl3v_xgbfix_h22_dates.py tests/test_gl3v_xgbfix_h22_krug2.py tests/test_gl3v_xgbfix_h22_mut.py tests/test_gl3v_xgbfix_h22_pair.py tests/test_gl3v_xgbfix_h22_real.py tests/test_gl3v_xgbfix_h22_sverka.py tests/test_gl3v_xgbfix_h5_calc.py tests/test_gl3v_xgbfix_h5_doc.py tests/test_gl3v_xgbfix_h5_pack.py tests/test_gl3v_xgbfix_h5_r2.py tests/test_gl3v_xgbfix_itog_known.py tests/test_gl3v_xgbfix_itog_mut.py tests/test_gl3v_xgbfix_razl_core.py tests/test_gl3v_xgbfix_razl_files.py tests/test_gl3v_xgbfix_razl_ladder.py tests/test_gl3v_xgbfix_razl_literals.py tests/test_gl3v_xgbfix_razl_md.py tests/test_gl3v_xgbfix_razl_nodes.py tests/test_gl3v_xgbfix_razl_refuse.py tests/test_gl3v_xgbfix_razl_sha.py tests/test_gl3v_xgbfix_razl_shag1.py tests/test_gl3v_xgbfix_razl_trees.py tests/test_gl3v_xgbfix_spec_cal.py tests/test_gl3v_xgbfix_spec_cal_doc.py tests/test_gl3v_xgbfix_spec_calc.py tests/test_gl3v_xgbfix_spec_mut.py tests/test_gl3v_xgbfix_spec_real.py tests/test_gl3v_xgbfix_spec_win.py tests/test_gl3v_xgbfix_tabl28_how.py tests/test_gl3v_xgbfix_tabl28_note.py tests/test_gl3v_xgbfix_tabl28_src.py
```

Файлов тестов в списке: 41.
