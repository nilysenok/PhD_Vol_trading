# RED_R9 — красные тесты затронутых модулей (лист Р7-R9, 30.11.2026)

**Репетиция в песочнице** (манифесты R9 после `--freeze` + архив R8; тесты не менялись). Команда: `pytest -q -p no:cacheprovider tests/test_gl3v_{fix*,stat*,tab3*,svod*,cov*,otd*,pres*,fig4*}.py` — **39 красных, 634 зелёных, 3 пропущено, 1 xfail** (436 с). В живом репозитории до заморозки красных больше (манифесты R8).
Классы: (а) ожидание выпуска R8 в тесте (число, id канала `T4C8H<h>.F`, релиз 8, состав ролей) — правит тестировщик по новым манифестам; (б) расхождение, которое требует решения дирижёра или правки кода/реестра, а не только ожиданий.

## Класс (б) — требует решения

**Б1. Роль «точная» у `T1-FULL-FINAL` на h5 и h22 при более точной простой (PIN «(92) п. 3», ↺ задания).** `T1c10.J1b` на h22 лучше точной на dev (0,5323 против 0,5363) и на full (0,8921 против 0,9137). Следствия: статус SVOD h22 «таргет достигнут» (по рекомендованной) при строке точной «0,914 > цели» — противоречие; тест «точная — наименьший dev» без объявленного исключения красный. Решение дирижёра: (1) оставить FINAL точной и дописать исключения в тесты и в проверку статуса SVOD; или (2) сделать `T1c10.J1b` точной (и `T1S7.h5.Z.E2P6`/`T1c10.E1` — по dev) и убрать PIN — тогда ничего из этой группы не краснеет, цель h22 достигнута и точной. Тесты: `fix_h_r4b::test_real_manifests_exact_is_most_accurate_by_dev`; `fixt_manifest::test_exact_is_most_accurate_by_dev_except_declared_previous_exact`; `svod_fixstatus::test_real_fixed_statuses_have_manifest_and_green_check`; `svod_k3::test_real_svod_is_buildable_with_calibration_column`, `…::test_every_target_status_uses_calibrated_value_and_checks`; `stat_final_rows::test_real_bases_equal_ni_fix_definition` (база HAR-J h22 в `FINAL_ZH1`: точная FINAL, в `NI_FIX`: рекомендованная J1b — разные определения базы по ожиданию теста).

**Б2. Имя ряда в реестре вердиктов не совпадает с id серии.** Реестр: `HAR-J h5 T1S7.Z.E2P6 КЛ1 dev/full` (воспроизведено), манифест и файлы рядов: `T1S7.h5.Z.E2P6`. Помощник тестов `tests/gl3v_fixt_lib.backed` ищет id серии и не находит отчёт → «новая версия выдана за воспроизведённую без отчёта проверки». Решение: дописать в реестр строку с id `T1S7.h5.Z.E2P6` (пишет координатор) либо научить помощника алиасу. Тесты: `fix_h_r4::test_every_version_has_decision_reference`; `fixt_manifest::test_every_version_has_decision_reference_and_honest_status[5]`, `…::test_new_versions_of_release_are_not_marked_reproduced`. Тут же `fixv5b_cov101::test_live_fix_harj_roles_have_jumps_and_archive_keeps_previous_roles`: `s4_spec.roles_without_jump` не знает решений `T1/S7` (E2P6 — со скачком γJ, 2 признака).

**Б3. Строка резерва `reserve` в `FINAL_ZH4.csv` исчезла** (h5: у канала C9 нет `ref` — опорного ряда C7 ANC). `stat_final_gen::test_written_holm_uses_declared_m_per_family_and_window`; `stat_final_rows::test_h5_reference_row_is_the_frame_ref_not_the_channel` (`KeyError 'ref'` в `fix_h_hyb.frame`). По толкованию (67) резерв — F последнего цикла; решение, нужна ли справочная строка «против ANC» на h5, — за дирижёром.

## Класс (а) — ожидания R8 (правит тестировщик)

- `fix_r8.py` (12 тестов: `test_r8_hybrid_block_on_three_horizons_from_manifest[1|5|22]`, `test_r8_roles_from_spec_and_manifest`, `test_r8_archive_of_r7_by_commit_name_is_bitwise[1|5|22]`, `test_r8_new_versions_pending_or_backed_by_a_report`, `test_r8_manifest_status_of_new_items_equals_registry`, `test_r8_consumers_read_hybrid_channel_from_manifest[5|22]`, `test_r7_pins_are_the_live_release_or_its_archive`): релиз 8, каналы `T4C8H<h>.F`, 0,6168 / 0,9433, состав версий R8.
- `pres_claims.py` (8) и `pres_struct.py::test_index_lists_all_slides_and_dependency_note`: подпись канала `T4C8H<h>.F` и «FIX R8» зашиты в ожидания; генератор теперь требует `T4C<цикл>H<h>.F`.
- `cov_cells.py` (3), `cov_status.py` (2): счётчики «6 из 9» и статус «цель не достигнута» у HAR-J h22 → теперь «7 из 9» / достигнута по рекомендованной (J1b 0,8921 ≤ 0,900).
- `otd_real.py::test_t3_cells_equal_sources`: ожидает М17 гибрида h5 0,6168 (R8), в R9 0,6228.

## Красные только в живом репозитории (до заморозки), из хука Stop 30.11

Живые манифесты ещё R8, код уже R9: `fix_h_r4::test_check_green_and_new_series_substituted_is_red[1|5]` (`--check` манифеста R8 кодом R9 даёт rc 1; в песочнице после `--freeze` оба зелёные); `pres_claims` (5 из перечисленных выше, класс (а)); `def7_claims::test_joint_mention_h5_h22_needs_both_channels` — вне масок листа, зашит `T4C8H<h>.F`, класс (а). Исчезают после живой заморозки (`FIX_R9_PLAN.md`, п. 3) и правки ожиданий тестировщиком; до коммита кода гейт G8 остаётся передачей.

## Не красные, но замечено

Закрытые модули (`t2tab`, `t2019`, `t2ust`, `slozhnost2`, `dx5.gen`) отдельно не пересобирались и не проверялись; их тесты в состав масок не входят.
