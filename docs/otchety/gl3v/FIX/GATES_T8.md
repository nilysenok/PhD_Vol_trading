# GATES — Р7-T8: тесты под выпуск FIX R8 и красный тест t4c8 (30.11.2026)

Владение: `tests/` (правка и новые файлы), этот файл. Код `models_v2/` не меняется. Параллельно кодер Р7-FIX8 пишет `common/fix_h_s8.py` и потребителей; живые манифесты `FIX_h*.json` — R7, заморозку R8 делает дирижёр.
Потоки `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, процесс один. Запреты листа учтены (нет `.env`, `test_locked/`, `data/fwd*`, данных ≥ 2026-03-02).

## Гейты

### G1 — красный тест t4c8 проверяет число потоков листа, а не окружение процесса
- CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_nn3_fit.py tests/test_gl3v_t4c8_d_run.py` (порядок, где тест падал) и `tests/test_gl3v_t4c8_*.py tests/test_gl3v_m7*.py` одним процессом
- EXPECT: 0 failed; мутанты «лист не задаёт 2 потока» (NUM_THREADS = 1; цикл установки удалён; значение 1) тест ловит
- EVIDENCE: 30.11 13:2x: `pytest tests/test_gl3v_nn3_fit.py tests/test_gl3v_t4c8_d_run.py` — 25 passed (до правки тест падал в этой паре); пять мутантов исходника `run.py` (`NUM_THREADS = 1`, тело цикла `pass`, значение `'1'`, `OMP_NUM_THREADS` убран из списка, `import numpy` до цикла) — `test_mutant_t4c8_does_not_set_two_threads_is_caught` 5 passed; `test_thread_check_ignores_process_environment` passed; общий прогон `t4c8_* + m7*` одним процессом (в составе G7) — без падений. Закрыт.

### G2 — тесты, закреплённые на R7, читают ожидания из манифеста текущего выпуска и архива своего выпуска; на R7 зелёные
- CHECK: `python3 -m pytest -q -p no:cacheprovider` по `test_gl3v_fix_h.py test_gl3v_def7_fix_h.py test_gl3v_stat_res.py test_gl3v_svod_src.py test_gl3v_stat_d1.py test_gl3v_cov_status.py test_gl3v_t2019_hyb_calc.py test_gl3v_tab3_hyb.py test_gl3v_fixt_manifest.py` и остальных тронутых
- EXPECT: 0 failed
- EVIDENCE: 30.11 13:2x, тот же прогон G7: 0 failed. Перечень: fix_h, def7_fix_h, stat_res, stat_d1, svod_src, cov_status, cov_final, stat_final_rows, stat_final_gen, stat_gen, svod_povtor, tab3_dm, fixt_manifest, t2019_hyb_calc, tab3_hyb. Ожидания — из блока `hybrid` манифеста и его `frame`, из архива по имени коммита; ряды закрытых циклов C4 (`T4C4K.full_h1`) сверяются независимым пересчётом из файла. Тесты, которым нужен блок `hybrid` с описанием `frame` в живом манифесте (код R8 уже требует его, манифесты — R7), помечены `L8.NEEDS_R8` = `xfail(strict=True)` и включатся сами после заморозки R8 — из 60 xfailed 12 в `test_gl3v_fix_r8.py` (G4), остальные — эти. ОТСТУПЛЕНИЕ: эти тесты на живом R7 не зелёные, а xfail; зелёными их сделать нельзя — потребители в дереве уже читают только блок R8. Закрыт с этой оговоркой.

### G3 — мутант «константа вместо манифеста» ловится
- CHECK: `tests/test_gl3v_fix_r8_const.py` (сканер констант канала R7 в тестах + синтетический манифест R8, на котором константа расходится с ожиданием из манифеста)
- EXPECT: passed
- EVIDENCE: `pytest tests/test_gl3v_fix_r8_const.py` — 14 passed (12 файлов из `MANIFEST_DRIVEN` без констант `T4C7H5`, `.ANC.`, 0,6166, 0,3689, 0,6106; сканер на литералах ловит константы и не трогает docstring и комментарии; синтетический манифест: ожидание из манифеста следует за числом, константа — нет, проверяльщик блока краснеет). Закрыт.

### G4 — новые тесты R8: роли `FIX_R4_SPEC.csv` против манифеста, архив R7 по имени коммита, канал гибрида C8 на трёх h, отображение вердиктов; пока R8 не заморожен — `xfail(strict=True)` с причиной
- CHECK: `tests/test_gl3v_fix_r8.py`
- EXPECT: xfailed (R8 не заморожен), 0 failed, 0 xpassed; независимые части (число C8 из ряда = отчёт, синтетический R8 на мутантах) passed
- EVIDENCE: `pytest tests/test_gl3v_fix_r8.py` — 15 passed, 12 xfailed (канал C8 на 3 h; роли `FIX_R4_SPEC.csv` против манифеста; архив R7 по имени коммита, sha R7 закреплены; новые версии ждут проверки или имеют отчёт; отображение вердиктов; потребители `stat` читают канал из блока). Синтетический R8 (роли + блок с `frame`, `stage`, dev-единицей) чист, 13 мутантов на каждый h пойманы. Закрыт.

### G5 — независимый пересчёт М17 рядов C8 из parquet равен числам отчёта `T4/C8/C8_FULL.md`
- CHECK: тот же файл, тест `test_c8_series_m17_equals_report`
- EXPECT: passed (h1 0,3606; h5 0,6168; h22 0,9433 — числа `C8_FULL.md`)
- EVIDENCE: `test_c8_series_m17_equals_report[1|5|22]` — 3 passed: независимый М17 full (QLIKE r−ln r−1, 17 бумаг) = число отчёта до 4 знака, B0 из отчёта совпал, канал ≠ резерв. Закрыт.

### G6 — тесты не пишут в боевые каталоги и реестр (классы № 222 (г), 226 (а))
- CHECK: sha `REESTR.csv`, `FIX/*.json`, `FIX/arhiv/*` до и после прогона; автоиспользуемая проверка в новых файлах
- EXPECT: sha равны
- EVIDENCE: автоиспользуемая проверка `_nothing_written` в `test_gl3v_fix_r8.py` (sha `FIX/*.json`, `FIX/*.csv`, `FIX/arhiv/*`, `REESTR.csv` до и после модуля) — passed; сторож `REESTR.csv` в `test_gl3v_t2019_hyb_calc.py` — passed. `REESTR.csv` в рабочем дереве изменён в 12:29 строками `T3c10.*` — это регистрация соседнего листа, не тестов (прогоны этого листа — после 12:29, проверка модуля зелёная). `FIX_R4_SPEC.csv` изменён в 12:21 кодером Р7-FIX8. Тесты листа в боевые каталоги не пишут. Закрыт.

### G7 — сводный прогон
- CHECK: `python3 -m pytest -q -p no:cacheprovider` по всем тронутым файлам и `tests/test_gl3v_t4c8_*.py tests/test_gl3v_m7*.py` одним процессом
- EXPECT: 0 failed
- EVIDENCE: `python3 -m pytest -p no:cacheprovider` по fix_h, def7_fix_h, stat_res, stat_d1, svod_src, cov_status, cov_final, stat_final_rows, stat_final_gen, stat_gen, svod_povtor, tab3_dm, fixt_manifest, fix_r8, fix_r8_const, t2019_hyb_calc, tab3_hyb, `t4c8_*`, `m7*` одним процессом (OMP/OPENBLAS = 2): 515 passed, 3 skipped, 60 xfailed in 395 s, 0 failed. Закрыт.
