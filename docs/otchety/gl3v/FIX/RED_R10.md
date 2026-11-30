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

## 5. Лист Р7-FX4 (30.11.2026): роли «точная» по (126) и окно 2022–2025 по (127)

**Репетиция в песочнице `sbx11`** (копия `models_v2`, `tests`, `scripts`, `docs/otchety/gl3v`, `docs/resheniya`, `docs/zadaniya`; `data/`, `moex_volatility/` — ссылки; отдельный git). Код R10 + FX4; манифесты R9 → архив; `--freeze` ×3 (rc 0, `--check` «ряды и числа совпали» ×3); `--write` и `--check` 12 генераторов цепочки (кроме `otd.otchet`, п. 5.4) — все «OK / сверка ок»; тесты по маскам `fix*, fixt*, def7*, t1s4*, stat*, tab3*, fig4*, svod*, cov*, otd*, pres*, fx4*`. Тесты существующие не менялись.
Мутант (подтверждено прогоном): старый `fix_h_r4.py` (с `PIN`) + старый `FIX_R4_SPEC.csv` → `tests/test_gl3v_fx4_roles.py` — 6 красных из 9; восстановленные файлы — 9 зелёных.

### 5.1. Класс (а) — ожидания старых ролей h5 (правит тестировщик; 3 теста, красные после заморозки R10)

Исключения «(92) п. 3» (HAR-J h5 — FINAL, XGBoost h5 — `T2U.Kv.r2`) исчезли: точные — `T1c10.E1` и `T2S2.D1`; ожидаемый список исключений теперь пуст.
- `test_gl3v_fix_h_r4b.py::test_real_manifests_exact_is_most_accurate_by_dev` — `assert sorted(exceptions) == [(5, "HAR-J"), (5, "XGBoost")]` → `[]` (и убрать ветку исключения).
- `test_gl3v_fixt_manifest.py::test_exact_is_most_accurate_by_dev_except_declared_previous_exact` — ожидаемый список двух исключений h5 (HAR-J `T1-FULL-FINAL`, XGBoost `T2U.Kv.r2`) → пусто; имя теста («кроме объявленной прежней точной») устарело.
- `test_gl3v_fixt_manifest.py::test_mutation_exact_not_most_accurate_is_caught` — мутант строится на объявленном исключении (пустой список исключений); мутант нужен новый: роль «точная» у менее точной версии при метке в решении.
Не красные, но с ожиданием старых ролей (пропускаются при `release ≠ 9` и красными не становятся): `tests/gl3v_fixt8_lib.py::R9_ROLES` (строки 273, 277: HAR-J h5 `T1-FULL-FINAL` и XGBoost h5 `T2U.Kv.r2` — «exact»; ожидания R9, верны для манифестов R9), `test_gl3v_fixt_lib.py::EXC_92`. Для R10 нужен аналог `R10_ROLES`.

### 5.2. Красные до заморозки R10 в живом репозитории (манифесты R9, код R10; зеленеют после `--freeze`)

- `test_gl3v_fix_h_r4.py::test_check_green_and_new_series_substituted_is_red[5]` — ключ версии в `fix_h.check` включает роль (`team, role, series_id, kl`): у четырёх строк h5 роль другая («числа в источниках не совпали с манифестом»). В песочнице после заморозки — зелёный.
- `test_gl3v_fix_r8.py::test_r9_roles_from_spec_and_manifest` — сверка `FIX_R4_SPEC.csv` (роли R10) с манифестами R9. После заморозки тест пропускается (`release ≠ 9`).
- `test_gl3v_fix_h.py::test_manifest_without_hybrid_block_is_red_and_other_h_follow_live_manifest` — канал h1 плана (HG, R10) против `L8.hybrid(1)` манифеста R9 (код листа FX3); после заморозки — зелёный.
- XPASS(strict) Б-T11-1 (п. 1): в песочнице так же 4 (`t1s4_roles` ×3, `fixv5b_cov101`).

### 5.3. Класс (а) — ожидания R9 / цикла 8 для h1 (п. 2 выше; подтверждено в песочнице `sbx11`)

`cov_cells::test_hybrid_h1_o_scale_is_not_target`, `pres_r5_labels::test_slide7_hybrid_h1_row_no_bare_fix_h1_claim`, `fix_r8::test_r8_roles_from_spec_and_manifest` (последний — при наличии архива спецификации R9 `FIX/arhiv/FIX_R4_SPEC_<REV>.csv` из `FIX_R10_PLAN.md` п. 1.2; без него — FileNotFoundError). Итого в песочнице после FX4: **3 класса (а) из п. 2 + 3 класса (а) п. 5.1 + 4 XPASS (п. 1) = 10 красных** по маскам листа (`fix*, fixt*, def7*, t1s4*, fx4*`: 8 красных (в первом прогоне два теста `fixt_manifest` посчитаны дважды из-за пересечения масок); `stat*, tab3*, fig4*`: 327 passed; `svod*, cov*, otd*, pres*`: 237 passed, 2 красных — `cov_cells`, `pres_r5_labels`); все прочие зелёные.

### 5.4. Прочее

- `tests/test_gl3v_stat_gen.py::test_file_and_function_sizes` — файл в `stat/` ≤ 200 строк: первая версия `r10_znach.py` (243 строки) была красной; окно 2022–2025 вынесено в `stat/r10_oos.py` (120 строк), `r10_znach.py` — 134 строки; зелёный.
- `otd.otchet --write` в песочнице и в живом репозитории отказывает: `OTD/AGENTY.csv: строка 4 не разбирается (нужно 7 полей, время_мин — число ≥ 0)` — файл параллельного листа `otd/*`, этим листом не правился; без него `OTCHET_R10.md` не пересобирается (в `--write` цепочки п. 1.5 это шаг последний).
- Предупреждения numpy `overflow / invalid value encountered in matmul` в `core.nw_lrv` (macOS Accelerate) — те же, что у существующих тестов `stat_final_rows`; числа конечны и сходятся с независимым пересчётом аналитика Н1 (h5 против `Kv.r2` −0,25 %, p 0,69; h22 против J1b +10,8 %, p 0,015).

## 6. Лист Р7-T12 (30.11.2026, тестировщик): прогон на живом R10 после заморозки (`af412bcc`)

**До:** по маскам листа 11 красных = 6 класса (а) (`fix_h_r4b` ×1, `fix_r8` ×1, `fixt_manifest` ×2 — ожидание двух исключений h5; `cov_cells` ×1, `pres_r5_labels` ×1 — канал h1 цикла 10) + 5 XPASS(strict) (Б-T11-1 ×4, `pres_struct` — Б-T11-2). **После:** 0 красных по маскам (698 + 267 passed). Полный `gl3v_check.sh`: RC = 1 из-за одного красного вне масок — `t2019_snap::test_new_roles_series_equal_old_rec_bitwise` (класс (а): переименования `.rec` → `.both` в R10 нет); исправлено, `--check` 166 из 166 OK. Подробности — `GATES_T12.md`.
**Класс (б), для автора кода:** дефектов нет. Б-T11-1 (`s4_spec`) и Б-T11-2 (литерал «FIX R8» в слайдах) закрыты кодом R10: метки сняты, утверждения не менялись.
**Данные дирижёра:** строка 62 `VERIFY_STATUS_ITOG.csv` (`T4C9H1.unit_h1_O (HG1 h1, не принят)`) по-прежнему без кавычек, как строки 89, 94 до (129); свидетель — `tests/test_gl3v_fix_r10.py::test_registry_has_no_torn_object_cells_at_all` (`xfail(strict)`, метку снять после правки).
**Пробелы мутантов C12 (`VERIFY_C12.md` разд. 3):** код автора держит свойства M9b, M11c, M15c, M16a, M16b; тесты — `tests/test_gl3v_t4c12_t12_rule.py`, `…_t12_reg.py` (16 passed, 9 мутантов подложены текстом функции в памяти и пойманы). Замечание по M16b: подмена `R9.sync(out, False, …)` в `rep12.main` на существующих файлах с тем же содержимым ничего не пишет — мутант наблюдаем только созданием отсутствующего файла, поэтому тест строится на отсутствующем файле и на неизменности mtime/inode у совпавших.
**Остаётся незакрытым в тестах:** (1) тест статуса новых версий по реестру для R9 пропускается при `release != 9` (читает живой реестр); (2) `dx5.gen --check` зелёный даже при устаревшем DX5 (п. 4) — теста устаревания снимка нет; (3) полный `gl3v_check.sh` после правки `t2019_snap` не перезапускался.
