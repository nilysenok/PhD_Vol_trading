# RED_R11 — красные тесты затронутых модулей (лист Р8-R11, 01.12.2026)

Команда: `pytest -q -p no:cacheprovider tests/test_gl3v_fix*.py tests/test_gl3v_fx4*.py` (живой репозиторий: манифесты R10, код R11) — **11 красных**, 175 passed, 1 skipped, 1 xfailed (≈ 2 мин). `tests/test_gl3v_t4c12*.py` — 78 passed, 3 skipped. Новые `tests/test_gl3v_r11_block.py` (16) и `tests/test_gl3v_r11_report.py` (6) — 22 passed. Существующие тесты листом не менялись.

## Класс (а) — ожидания выпуска R10 в дереве теста (правит тестировщик; 11 тестов `test_gl3v_fix_h.py`)

`make_tree` копирует в синтетический корень только файлы **канала** гибрида h5 (`LIVE["series"]`), а код R11 требует ещё и файлы простой версии (`hybrid.simple`: `T4C12H5.F5s.full_h5.parquet`, `T4C12H5.unit_h5_O.pkl`). Заморозка в дереве отказывает: «препятствие: гибрид: простая версия: нет файла …». Это не дефект кода: блок обязан отказывать при отсутствии файла простой версии (мутант проверен `r11_block::test_mutation_simple_file_missing_refuses`).

Красные: `test_freeze_check_roundtrip`, `test_series_substituted_is_red`, `test_numbers_changed_is_red`, `test_code_change_only_warns`, `test_second_freeze_refused_and_manifest_untouched`, `test_mutant_check_that_writes_is_caught`, `test_mutant_kl_ignored_in_verification_is_caught`, `test_hybrid_block_numbers_equal_independent_recount`, `test_hybrid_series_substituted_is_red`, `test_hybrid_number_changed_is_red`, `test_manifest_without_hybrid_block_is_red_and_other_h_follow_live_manifest` — все через `make_tree` (`tests/test_gl3v_fix_h.py:45`), `rc == 2` вместо 0.

Что нужно тестировщику: в `make_tree` брать имена файлов и из `LIVE.get("simple", {}).get("series")` (parquet — копия действующего ряда, остальное — заглушки), строки реестра вердиктов для простой версии (`T4C12H5.F5s.full_h5`, `T4C12H5.unit_h5_O`) — копия реестра в дереве; числа блока простой версии пересчитываются независимо тем же способом, что у канала. Ожидаемое для h1: блок без `simple`; h5 и h22 — с `simple`.

## Ожидаемые красные после живой заморозки R11 (не прогонялись — заморозка не делалась)

По опыту R10 (`RED_R10.md` п. 2–3, 5) — класс (а), правит тестировщик: тесты, закрепляющие канал h1 цикла 10 (`T4C10H1.F`, HG, `C10_FULL.md`): `cov_cells::test_hybrid_h1_o_scale_is_not_target`, `pres_r5_labels::test_slide7_hybrid_h1_row_no_bare_fix_h1_claim`, `fix_r10` (ожидания канала h1 и `release == 10`), `fix_r8` (канал выпуска), `otd10_status`, `otd10_synth`; `tests/gl3v_fixt8_lib.py` — ожидаемый номер выпуска. После архива R10 (`FIX_R11_PLAN.md` п. 1.2) `rep12 --check` и `chk11_closed` должны оставаться зелёными: отчёты C9–C12 сверяются со своим выпуском по архиву.

## Прочее

- Предупреждение `fix_h --check` на живом R10: «код гибрид … изменён после заморозки: `fix_h_hyb.py`» — ожидаемо до заморозки R11 (как в R10).
- Параллельные листы пишут `REESTR.csv`, `VERIFY_STATUS_ITOG.csv`: тесты, читающие живой реестр, могут краснеть случайно (класс № 224 (г)); в одиночном прогоне — зелёные.
