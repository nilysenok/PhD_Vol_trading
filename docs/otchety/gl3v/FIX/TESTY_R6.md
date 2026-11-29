# TESTY_R6 — тесты после выпуска FIX R6 (лист Р5-FIXT, волна 5k, 29.11.2026)

Правило (№ 224 (г)): ожидание читается из текущего манифеста и архива (`FIX/arhiv/`, прежний выпуск — файл с именем коммита действующего манифеста), верность чисел сверена независимым пересчётом М17 из рядов (свой код в `tests/test_gl3v_fixt_lib.py`, не `fix_h_num`/`kal.evalu`). Код и выходы не менялись.

| Тест | Было зашито | Читает теперь | Мутант (ловится) |
|---|---|---|---|
| `fix_h_r4::test_roles_table_known_answer` | таблица ролей под R5 (`T1S.S1`, `T1-U5-K6x0` …) | `r4.roles` против выведенного из полей `role`/`recommended`; одна версия — три роли; роль HAR-J не на строке контроля HAR-RV (101) | рекомендованная HAR-J переписана на контроль HAR-RV (`test_mutation_roles_table_pointing_to_har_rv_is_caught`; `fixt::test_mutation_role_on_har_rv_is_caught`) |
| `fix_h_r4::test_every_version_has_decision_reference` | regex `\(\d{2}\)`, статус «ждёт проверки (Р4-V)» у `T1S.S1`, `US.L4` | ссылка `\(\d{2,3}\)` или файл; новая версия (нет в прежнем архиве) не «воспроизведено»; «воспроизведено» только со ссылкой, где есть это слово | статус «воспроизведено» у новой T1S4; пустое решение; без ссылки (`fixt::test_mutation_status_and_decision_reference_are_caught`) |
| `fix_h_r4::test_reissue_keeps_old_series_and_numbers_bitwise` | сверка архива R4 с живым FIX строгим равенством `series` | все архивы: sha рядов и числа прежних строк те же (допускаются добавленные файлы ряда, `files_by_window`); прежний выпуск — целиком | число прежней версии изменено; sha ряда подменён; строка удалена (`fixt::test_mutation_reissue_changes_are_caught`); архив перезаписан/удалён (`fixt::test_archives_pinned_and_mutation_overwrite_is_caught`) |
| `fix_h_r4b::test_real_manifests_exact_is_most_accurate_by_dev` | «точная = минимум dev» без исключений | то же, исключение — только если решение версии содержит «(92) п. 3» и версия была точной в архиве; исключений ровно одно (XGBoost h5) | завышенное dev у точной HAR-J h1; исключение без записи в решении (`test_mutation_exact_less_accurate_…`, `fixt::test_mutation_exact_not_most_accurate_is_caught`) |
| `fix_h_r4b::test_roles_table_by_59_known_answer` | таблица (h, модель) → id под R5 | точная = `role == exact`, простейшая = рекомендованная = версия с `recommended`; снятые роли — строка сохранена (`moved_out_problems`) | те же, что у `fixt::test_mutation_role_missing_duplicated_or_inconsistent_is_caught` |
| `fix_h_r4b::test_previous_manifests_archived_and_series_numbers_unchanged` | `set(old) == set(new)`, `recommended` не менялся | `old ⊆ new`, sha рядов и числа те же, смена `recommended` — только в `extra:`/точную | sha ряда прежней версии подменён (в тесте) |
| `cov_cells::test_recommended_versions_follow_current_fix_68_and_show_55` | id `T1-U5-K6x0`, `T2U.Kv.r2`, `T2-FULL`, 0,3751; (55) для HAR-J h1 и LightGBM h5 | рекомендованная и М17 из манифеста; (55): дополнение «рекомендована по действующему FIX» есть тогда и только тогда, когда `STAT/NI_FIX.csv` называет иную версию; рекомендованная — не контроль | рекомендованная = контроль; решение называет прежнюю версию, а дополнения в тексте нет (`need ≠ shown`) |
| `t1s4_roles::…has_jump_feature[1]`, `[5]` | метка xfail(strict) | снята | `test_mutant_role_without_jump_is_caught` (прежний) |
| `t1s4_roles::test_current_fix_h1_h5_violations…` (был skip) | — | заменён: проверка красная на прежнем выпуске ровно на ролях HAR-RV (id из архива), чистая на действующем | роли остались на HAR-RV = прежний выпуск |
| числа манифеста против рядов (новый) `fixt_manifest::test_role_version_numbers_equal_independent_recompute` | — | М17 full версий с ролями — пересчёт из `full`-файлов (T1S4.h1.R1, T1S4.h5.Cjfe, T3c5.F2f, T3c3.F3 и др.; ряд без столбцов `date,ticker,rv,f` или без 2017 — вне пересчёта) | число манифеста +0,001; под T1S4 подставлен ряд другой версии; известный ответ `ln 2 − 0,5` (`…known_answer`) |
| матрица COV, научная половина (новый) | — | «самостоятельные модели: N из 9» = число рекомендованных с М17 full ≤ цели (TSELI.csv) | достигнутая цель не засчитана в ячейке |

## Остаётся красным

- `cov_cells::test_matrix_separates_readiness_and_scientific_goal` — верно красный до повторной проверки (106): таблица 3.7 «ждёт повторной проверки: файл изменён после проверки (sha 28.11 13:59)»; ожидание «да: воспроизведено … готова» оставлено. Остальные утверждения теста сверены отдельно: «гибрид: 0 из 3», «6 из 9», слайды (0, 10) верны (независимый счёт — `fixt_manifest::test_matrix_scientific_goal_half_…`).
- Вне моих файлов (RED_V6, классы а/г): `fixv5b_cov101` ×2, `t2019_calc::…resolve_full…`, `t2019_snap` ×3, `stat_kl_cols` ×2, `stat_res`, `stat_seed_ni` ×4, `stat_slozh2_gen`, `svod_povtor`, `cov_matrix` ×2, `cov_verify` ×2 (последние четыре — (106)).

Прогон: `pytest -q tests/test_gl3v_{fix_h_r4,fix_h_r4b,cov_cells,t1s4_roles,fixt_manifest}*.py` — 74 passed, 1 failed (выше). Общий прогон по маске листа: 22 failed (21 различных; `fixv5b_cov101` собран двумя масками), 696 passed.

## Р5-FIXV2 после R6: `fixv5b_cov101`

Тесты были закреплены под промежуточный выпуск (пометка «HAR-RV, заменяется (101)», рекомендованная `T1S2.R1`; класс № 224 (г)). Переписаны под смысл, не зависящий от выпуска.
- Основание HAR-J h1/h5 (STATUSY/cov): «со скачками», «HAR-RV», «контроль», «(101)»; у h22 HAR-RV нет. Мутанты: «контроль»→«замена», «со скачками»→«без скачков» — проверка основания их не пропускает.
- Живой FIX: `roles_without_jump` пуст (h1, h5, h22); архив `*_5f5e6188.json` хранит прежние роли (`T1S2.R1`, `T1-U5-K6x0`), проверка скачков на нём красная. Мутант «архив переписан на новые роли» отличается от закреплённых ролей.
- Прогон: `pytest -q tests/test_gl3v_fixv5b_*.py tests/test_gl3v_fixt_*.py tests/test_gl3v_t1s4_roles.py` — 53 passed.

## Р5-COVT: `cov_verify` после повторной проверки (106), класс № 224 (г)

- `cov_verify::test_real_ready_rows_carry_sha_and_time_from_last_verdict`: зашитые «14:42»/«13:59» убраны. Ожидание читается из `VERIFY_STATUS_ITOG.csv` своим разбором csv (`_own_rows`, не кодом `cov`): последняя строка «воспроизведено» объекта блока 3.7 (сейчас 29.11 00:52) — время и sha[:12] в ячейке матрицы «Таблица 3.8»; время первого вердикта не подставлено.
- Новый `test_own_parser_last_not_first_on_synthetic_and_first_mutant_caught`: синтетический реестр («расхождение» раньше «воспроизведено»); последняя строка ≠ первой, мутант «первая строка» даёт другое время — ловится.
- Остальные `cov_*` (cells, final, matrix, status, verify_slides): зашитых времён и sha вердиктов нет (в matrix/verify_slides sha и время — синтетические, из временного реестра).
- Прогон: `pytest -q tests/test_gl3v_cov*.py` — 59 passed.
