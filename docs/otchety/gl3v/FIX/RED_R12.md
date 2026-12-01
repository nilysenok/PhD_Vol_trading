# RED_R12 — красные тесты затронутых модулей (лист Р9-R12, 01.12.2026)

Команда: `pytest -q -p no:cacheprovider tests/test_gl3v_fix*.py tests/test_gl3v_def7_fix_h.py tests/test_gl3v_fx4*.py tests/test_gl3v_r11*.py tests/test_gl3v_r12*.py` (живой репозиторий: манифесты R11, код R12, спецификация R11 + наложение `FIX_R12_SPEC.csv`): **29 красных**, 239 passed, 12 skipped, 1 xfailed (≈ 4 мин). Новые `test_gl3v_r12_block.py` (35) и `test_gl3v_r12_roles.py` (26) — 61 passed. Существующие тесты листом не менялись. Дефектов кода среди красных нет: 28 — ожидания R11 или состав синтетического дерева (класс (а), правит тестировщик), 1 — гейт (126) по HAR-J h22 (класс (в), решение дирижёра, `FIX_R12_PLAN.md` п. 3).

## Класс (а) — ожидания выпуска R11 (8 тестов `test_gl3v_r11_block.py`)

Тесты закрепляют R11 как «текущий»: `test_release_is_11` (`RELEASE` теперь 12); `test_channel_and_simple_ids[1|5|22]` (простая версия — `T4C12H5.F5s` / `T4C12H22.HS22ss`, у h1 блока `simple` нет; в R12 простая — `T4ABLH<h>.<кандидат>` у всех h); `test_numbers_equal_independent_report_table[1|5|22]` (сверка простой версии с таблицей `C12_FULL_V2.csv`; в R12 простая — кандидат абляции, независимый путь — `ABL_TABLE.csv`, он в `test_gl3v_r12_block.py`); `test_freeze_writes_release_11_with_simple_and_check_green` (release 11, h1 без `simple`). Это тесты закрытого выпуска R11: после заморозки R12 их место — под архивом выпуска (как `fix_r10` после R11) или с проверкой «release == 12». Код не виноват.

## Класс (а) — синтетическое дерево `make_tree` без входов абляции (19 тестов)

`test_gl3v_fix_h.py` (16): `test_freeze_check_roundtrip`, `test_series_substituted_is_red`, `test_numbers_changed_is_red`, `test_code_change_only_warns`, `test_second_freeze_refused_and_manifest_untouched`, `test_mutant_check_that_writes_is_caught`, `test_mutant_kl_ignored_in_verification_is_caught`, `test_hybrid_block_numbers_equal_independent_recount`, `test_hybrid_series_substituted_is_red`, `test_hybrid_number_changed_is_red`, `test_manifest_without_hybrid_block_is_red_and_other_h_follow_live_manifest`, `test_simple_block_numbers_equal_independent_recount`, `test_simple_series_substituted_is_red`, `test_simple_number_changed_is_red`, `test_manifest_without_simple_block_is_red`, `test_simple_block_h1_absent_h5_h22_present_in_plan` (последний — ожидание R11 «у h1 простой нет»). `test_gl3v_def7_fix_h.py` (3): `test_unreadable_hybrid_series_is_red_message_not_traceback`, `test_unreadable_version_series_is_red_message_too`, `test_readable_substituted_series_still_red_without_unreadable_note`.

Причина: `make_tree` копирует в синтетический корень `models_v2/gl3v` и файлы канала и простой версии из блока плана; простая версия R12 читает `docs/otchety/gl3v/T4/ABL/ABL_TABLE.csv`, ряд `data/regen/gl3v/T4/T4ABLH<h>.full_h<h>.parquet`, единицу `T4ABLH<h>.unit_h<h>_O.pkl` и строку реестра `ABL h<h> <id>`, которых в дереве нет. Заморозка в дереве отказывает сообщением «препятствие: гибрид: простая версия: правило (134) не нашло кандидата абляции для h5» (не трассировкой; файла таблицы нет — пустой список кандидатов). Что нужно тестировщику: в `make_tree` брать таблицу, ряд и единицу из `LIVE["simple"]["series"]` и `LIVE["simple"]["selection"]["table"]` (parquet — копия живого ряда, таблица — копия, единица — заглушка) и дописывать строку реестра `ABL h5 <id>` в копию `VERIFY_STATUS_ITOG.csv` дерева (`reg=False` — без неё). Ожидаемое для h1: блок `simple` есть (A_L).

## Класс (а) — роли R11 в `test_gl3v_fx4_roles.py` (1 тест)

`test_h5_exact_by_126_prior_exact_as_separate_rows_recommended_unchanged`: словарь `RECOMMENDED` держит рекомендованные R11 (`T2S5.K2`, `T3S4.h5.S1`); в R12 — `UPR8.XG5.I5`, `UPR8.LG5.GF175` ((134)). Точные не изменились. Ожидание правит тестировщик (проверка идёт по `FIX_R4_SPEC.csv`: после слияния спецификации — по R12).

## Класс (в) — гейт (126), HAR-J h22 (1 тест, решение дирижёра)

`test_gl3v_fx4_roles.py::test_gate_empty_and_exact_is_minimum_dev_for_every_model[22]`: `fix_h.blockers(plan(22))` не пуст — «роль „точная“ у T1c10.J1b + KL0 (М17 dev 0.532317), наиболее точная — UPR8.HJ22.N1 + KL0 (0.532234) (59)» и два препятствия «нет файла ряда UPR8.HJ22.N1_dev / _full». Не дефект кода: правило (126) сработало на новой версии; требует решения (А) или (Б) — `FIX_R12_PLAN.md` п. 3. Тест `[1]`, `[5]` зелёные.

## Ожидаемые красные после живой заморозки R12 (не прогонялись — заморозка не делалась)

По опыту R10 и R11 (`RED_R11.md`) — класс (а): тесты, закрепляющие `release == 11`, роли R11 или `hybrid.simple` у h5 и h22 (R12: у всех h): `fix_r10`, `fix_r8_const`, `fixt_manifest`, `cov_cells`, `pres_r5_labels`, `otd10_*` и `otd11_*`; `tests/gl3v_fixt8_lib.py` — ожидаемый номер выпуска. Тесты `stat*` на «R10-строки не изменились в R11» — после `--write` `R11_ZNACH` перезаписывается (`FIX_R12_PLAN.md` п. 5).

## Прочее

- Предупреждение `fix_h --check`: «код гибрид … изменён после заморозки: `fix_h_hyb.py`» — ожидаемо до заморозки R12.
- Живой `fix_h --check 1|5|22` (манифесты R11, код R12) — «ряды и числа совпали», rc 0 (тест `test_live_manifests_check_green_after_role_change`).
- Параллельные листы пишут `REESTR.csv`, `VERIFY_STATUS_ITOG.csv`: тесты, читающие живой реестр, могут краснеть случайно (класс № 224 (г)); в одиночном прогоне — зелёные. Хук «после правки» (`sdf_hook`) прогоняет `test_gl3v_fix_h*.py` с лимитом 60 с и сообщает «не уложились»: тесты идут ≈ 4 мин, это не результат проверки.
