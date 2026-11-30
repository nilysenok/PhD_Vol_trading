# RED_R10 — красные тесты затронутых модулей (лист Р7-FX3, 30.11.2026)

**Репетиция в песочнице `sbx10`** (копия `models_v2`, `tests`, `scripts`, `docs/otchety/gl3v`, `docs/resheniya`, `docs/zadaniya`; `data/` и `moex_volatility/` — ссылки; отдельный git на блобах рабочего репозитория; код R10 + правка строки 94 реестра; манифесты R9 → архив `FIX_h<h>_1ad70926.json`, `--freeze` ×3, `--write` и `--check` 13 генераторов; тесты не менялись).
Команда: `pytest -q -p no:cacheprovider tests/test_gl3v_{fix*,stat*,t1s4*,def7*,tab3*,svod*,cov*,otd*,pres*,fig4*}.py` — **7 красных**, остальные зелёные (439 + 122 + 179 passed, 12 skipped, 3 xfailed). Живой репозиторий (манифесты R9, код R10): `tests/test_gl3v_t1s*.py` + `t1c*.py` — 767 passed, 3 красных = XPASS ниже (п. 1).
Без правки строки 94 реестра красных 9 (добавляются `cov_cells::test_counters_known`, `cov_status::test_known_statuses`, п. 3).

## 1. Б-T11-1 закрыт кодом — метки `xfail(strict)` снимает тестировщик (4 теста, XPASS strict)

`t1s4_roles::test_every_harj_role_in_fix_has_jump_feature[5]`, `…_h22`, `…::test_previous_fix_h1_h5_violations_are_exactly_the_harrv_roles_and_live_has_none`, `fixv5b_cov101::test_live_fix_harj_roles_have_jumps_and_archive_keeps_previous_roles`. Утверждения тестов не ослаблены, красными они стали потому, что отметка «ожидаемый провал» перестала выполняться (`XPASS(strict)`). Работает и в живом репозитории (манифесты R9), и в песочнице (R10). Независимая проверка свойства (101) по собственным спецификациям листов — `t1s4_roles::test_r9_harj_roles_not_known_to_s4_have_jump_by_own_specs` — зелёная.

## 2. Класс (а) — ожидания R9 / цикла 8 для h1 (правит тестировщик; 3 теста)

- `fix_r8::test_r8_roles_from_spec_and_manifest` — `FL.spec_archive(LIVE[1])` берёт архив спецификации действующего выпуска (при R10 — спецификация R9, 21 строка «нет в манифесте» R8). Нужно `FL.spec_archive` от манифеста R8 через цепочку `FL.chain(h, 8)` — тот же приём, что у архива манифеста R8; ожидаемое переведено в R9-тесты (`release != 9` → skip) на архив R9.
- `cov_cells::test_hybrid_h1_o_scale_is_not_target` — `L8.report_m17(1)` читает итог цикла 8 (`C8_FULL.md`, 0,3606); канал h1 в R10 — цикл 10 (`T4C10H1.F`, `C10_FULL.md`, 0,3488); число блока манифеста = `report_m17(1, cycle=cycle_of(L8.hybrid(1)))`.
- `pres_r5_labels::test_slide7_hybrid_h1_row_no_bare_fix_h1_claim` — строка слайда 7 «Гибрид h1» ожидается с `T4C8H1.F`; в R10 подпись — `T4C10H1.F: HG` (число строк 39236 то же); взять id канала из блока манифеста.

Не красные, но на заметку: в `tab3/spec.py`, `fig4/build.py`, `fig4/claims.py`, `svod/render.py` статическая проза «канал выпуска FIX R8 (HH½ h1, P5½ h5, M22 h22)» устарела ещё в R9 — на числа не влияет, тестами не проверяется; Б-T11-2 (литерал «FIX R8» в генераторах слайдов, `pres_struct::test_slides_name_only_the_live_fix_release`, `xfail(strict)`) остаётся открытым, этим листом не закрывался.

## 3. Данные дирижёра — строка 94 `VERIFY_STATUS_ITOG.csv` (2 теста без правки)

Запятая внутри ячейки объекта без кавычек: dev-единица HG читается как не подтверждённая. Красные без правки: `cov_cells::test_counters_known` (`assert 3 == 2`: `hybrid_verified_by_registry`), `cov_status::test_known_statuses` (гибрид h1 «горизонт завершён», ожидается «проводится проверка» при не проверенном канале — то есть читатель считает канал непроверенным). После правки (кавычки вокруг ячейки объекта; проверено на копии) — зелёные оба; без неё `--plan 1` берёт вердикт из запасного пути кода, не из реестра. Подробности и точная правка — `FIX_R10_PLAN.md`, п. 0.

## 4. Прочее

- Прогон `scripts/gl3v_check.sh` целиком не запускался (≈ 25 мин; тесты по маскам листа и `--check` 13 генераторов в песочнице — зелёные).
- `dx5.gen --check` зелёный всегда (снимок входов), даже когда DX5 устарел; после живой заморозки нужен `dx5.gen --write` (`FIX_R10_PLAN.md`, п. 2).
- Параллельные листы пишут `REESTR.csv` и `VERIFY_STATUS_ITOG.csv`: тесты, читающие живой реестр, могут краснеть случайно (класс № 224 (г)); в одиночном прогоне — зелёные.
