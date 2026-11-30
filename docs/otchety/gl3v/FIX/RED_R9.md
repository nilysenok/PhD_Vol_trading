# RED_R9 — красные тесты затронутых модулей (лист Р7-R9, 30.11.2026; обновлено листом Р7-R9b)

**Р7-R9b — репетиция в песочнице `sbx9c`** (код с решениями (125) Б1–Б3, манифесты R9 после `--freeze` + архив R8, `--write` и `--check` цепочки; тесты не менялись). Команда: `pytest -q -p no:cacheprovider tests/test_gl3v_{fix*,stat*,tab3*,svod*,cov*,otd*,pres*,fig4*}.py` — **34 красных** (17 в `fix*`+`stat*`, 17 в `tab3*`+`svod*`+`cov*`+`otd*`+`pres*`+`fig4*`), остальные зелёные (350 + 286 + пропуски/xfail). Было (до R9b): 39 красных. В живом репозитории до заморозки красных больше (манифесты R8).
Классы: (а) ожидание выпуска R8 в тесте (число, id канала, релиз 8, состав ролей, статус цели) — правит тестировщик по новым манифестам; (б) расхождение, которое требует решения дирижёра или правки кода вне владения листа.

## Решения (125) Б1–Б3 — что сделано в коде

- **Б1.** HAR-J h22: точная = простая = рекомендованная `T1c10.J1b`, `T1-FULL-FINAL` — «прежняя точная» (`FIX_R4_SPEC.csv`); метка «(92) п. 3» у h22 снята. HAR-J h5: точная `T1-FULL-FINAL` (метка остаётся) ❓ — `T1c10.E1` dev 0,3739 < 0,3740: правило «наименьший М17 dev» буквально дало бы `T1c10.E1`; дирижёр в (125) сравнил с `T1S7.h5.Z.E2P6` (0,3744). Следствие: тесты «точная — наименьший dev, исключение одно (XGBoost h5)» видят второе исключение (HAR-J h5) — класс (а), если толкование (125) подтверждено.
- **Б2.** Код читает строки реестра с id серии `T1S7.h5.Z.E2P6` (`fix_h_s9.REG_IDS`); `--plan 5` — «воспроизведено» по ним; `fix_h_r4::test_every_version_has_decision_reference` зелёный.
- **Б3.** `fix_h_hyb.frame(…, "ref")` → `None` без `frame.ref`; опорная строка `reserve` печатается только если ряд есть; `stat.final --write/--check` rc 0.

## Класс (а) — ожидания R8 (правит тестировщик)

- `fix_r8.py` (12): релиз 8, каналы `T4C8H<h>.F`, 0,6168 / 0,9433, состав версий R8: `test_r8_hybrid_block_on_three_horizons_from_manifest[1|5|22]`, `test_r8_roles_from_spec_and_manifest`, `test_r8_archive_of_r7_by_commit_name_is_bitwise[1|5|22]`, `test_r8_new_versions_pending_or_backed_by_a_report`, `test_r8_manifest_status_of_new_items_equals_registry`, `test_r8_consumers_read_hybrid_channel_from_manifest[5|22]`, `test_r7_pins_are_the_live_release_or_its_archive`.
- `pres_claims.py` (8) и `pres_struct.py::test_index_lists_all_slides_and_dependency_note`: подпись канала `T4C8H<h>.F` и «FIX R8» зашиты в ожидания; генератор требует `T4C<цикл>H<h>.F`.
- Цель HAR-J h22 достигнута (J1b 0,8921 ≤ 0,900; точная и рекомендованная): `cov_cells` (`test_s_and_statuses_of_priority_cells`, `test_counters_known`, `test_matrix_separates_readiness_and_scientific_goal`), `cov_status` (`test_known_statuses`, `test_accepted_requires_deferred_check`), `svod_k3::test_real_svod_is_buildable_with_calibration_column` («> цели» и «зафиксирован» без «таргет»), `svod_fixstatus::test_mutant_target_reached_without_verification_is_caught` (мутант строится на том, что точная h22 > цели; теперь точная ≤ цели — подобрать другой мутант).
- Точная не наиболее точная по dev, исключений два (HAR-J h5, XGBoost h5): `fix_h_r4b::test_real_manifests_exact_is_most_accurate_by_dev` (ожидает `[(5, "XGBoost")]`), `fixt_manifest::test_exact_is_most_accurate_by_dev_except_declared_previous_exact` (ожидает `[(5, "XGBoost", "T2U.Kv.r2")]`) — класс (а), пока (125) оставляет FINAL точной на h5; если толкование меняется на `T1c10.E1` — красные исчезают без правки тестов (и тогда `T1-FULL-FINAL` h5 — «прежняя точная»).
- Нет опорного ряда у каналов цикла 9: `stat_final_rows::test_h5_reference_row_is_the_frame_ref_not_the_channel` (`read_hybrid(5, "ref")` теперь `None`; у h1, h5, h22 справочной строки нет), `stat_final_gen::test_written_holm_uses_declared_m_per_family_and_window` (ожидает строку семейства `reserve` на h5; по (125) Б3 её нет).
- `otd_real.py::test_t3_cells_equal_sources`: ожидает М17 full ступени ANC = М17 B0 блока канала (0,6168, R8); в R9 ячейка 0,6166, B0 канала h5 цикла 9 — P5½ (не ANC).

## Класс (б) — требует решения / правки вне владения листа

**Б-R9b-1.** `fixv5b_cov101::test_live_fix_harj_roles_have_jumps_and_archive_keeps_previous_roles` красный: `t1s4/s4_spec.roles_without_jump` не знает версий решений `T1/S7` (`T1S7.h5.Z.E2P6` — со скачком, 2 признака) и `T1/C10` (`T1c10.J1b`, `E1` — блок скачков есть): `spec_of_series_id` → `KeyError` → «без скачка». Правка в `s4_spec.py` меняет `code_sha()` закрытого этапа T1S4 (ключ реестра `s4_run.py:27,37`) — это правка закрытого модуля, не файл владения листа. Решение: либо тестировщик добавляет в тест разрешение S7/C10 (по `decision.json`), либо отдельный лист правит `s4_spec` с перерегистрацией T1S4 (толкование 13).

## Красные только в живом репозитории (до заморозки), из хука Stop 30.11

Живые манифесты ещё R8, код уже R9: `fix_h_r4::test_check_green_and_new_series_substituted_is_red[1|5]` (`--check` манифеста R8 кодом R9 даёт rc 1; в песочнице после `--freeze` оба зелёные); `pres_claims` (5 из перечисленных выше, класс (а)); `def7_claims::test_joint_mention_h5_h22_needs_both_channels` — вне масок листа, зашит `T4C8H<h>.F`, класс (а). Исчезают после живой заморозки (`FIX_R9_PLAN.md`, п. 3) и правки ожиданий тестировщиком; до коммита кода гейт G8 остаётся передачей.

## Не красные, но замечено

Закрытые модули (`t2tab`, `t2019`, `t2ust`, `slozhnost2`, `dx5.gen`) отдельно не пересобирались и не проверялись тестами; `dx5.gen --check` в песочнице — «входы совпали», «выходы совпали». Тесты `stat_final_gen` и ещё несколько читают живые выходы: проверять после `--write`.
