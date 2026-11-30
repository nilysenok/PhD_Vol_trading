# RED_R8 — красные тесты после заморозки FIX R8 (лист Р7-T8b, 30.11.2026)

Автор: тестировщик Р7-T8b. Правились только `tests/`; код `models_v2/` не менялся. Выпуск R8: коммит `6311809e`, манифесты `FIX/FIX_h{1,5,22}.json` (release 8), архивы `FIX/arhiv/FIX_h*_6311809e.json` (R7), `FIX/arhiv/FIX_h*_e62e88e7.json` (R6). Реестр вердиктов — `VERIFY_STATUS_ITOG.csv` (последняя строка объекта главнее).

## Итог

| этап | красных |
|---|---|
| исходно (после заморозки R8, 30.11) | 10 (`fix_r8` 7, `fix_h_r4` 1, `fixt_manifest` 2) |
| полный прогон `tests/test_gl3v_*.py` до правок | 91 (в том числе потребители, пересобранные Р7-W8) |
| после правок тестов (прогон f3, четыре части, 4 446 passed) | **7** |

Из 7: **5 — дефекты кода (б)**, переданы автору (ниже № 1–2); **2 — «ждёт Р7-W8»** (выходы потребителей ещё не пересобраны, № 3). Тесты не ослаблены: проверки (б) и «ждёт Р7-W8» красные, пока не исправлен код или не пересобраны выходы.

## Разбор исходных 10 красных (все класс (а): тест не знал выпуска R8 и реестра вердиктов)

Причина общая: тесты листа Р7-T8 (коммит `6311809e`) писались до заморозки и держали «R8 ещё не заморожен» (`@L8.NEEDS_R8`, xfail) либо брали ожидание из прозы `VERIFY_R*.md`, а R8 берёт статус проверки из реестра `VERIFY_STATUS_ITOG.csv` (`fix_h_ver.registry_status`). Исправлено в тестах: ожидания — из манифеста R8, архива `6311809e` (R7), реестра вердиктов; синтетический R8 строится от архива R7, а не от живого манифеста.

| # | тест | причина (цитата pytest до правки) | правка |
|---|---|---|---|
| 1 | `fix_r8::test_r8_like_roles_known_answer_and_mutants` | `test_gl3v_fix_r8.py:117: AssertionError: роль снята, строка не помечена extra — не поймано` | «R7 как предыдущий выпуск» читается из архива, а не из живого манифеста (стал R8) |
| 2 | `fix_r8::test_decision_problems_new_version_reproduced_needs_a_real_report` | `:150: assert ['T1S5.h1.Z.K...ёта проверки'] == []` — «воспроизведено» без отчёта проверки | `FL.decision_problems` требует ссылку на отчёт либо строку реестра с id версии (`backed`, `backed_refs`) |
| 3 | `fix_r8::test_verdict_mapping_checker_accepts_declared_mapping_and_rejects_r7_and_mutants` | `:166: assert False == True` | отображение вердиктов реестра → манифест (`MAP`, `map_verdict`) проверяется на объявленном отображении и мутантах |
| 4 | `fix_r8::test_synthetic_r8_is_clean_for_role_and_hybrid_checkers` | `:201: assert ['h1 T1S5.h1....ой (92) п. 3'] == []` | синтетический R8 строится от архива R7 |
| 5 | `fix_r8::test_synthetic_r8_mutants_are_caught` | `test_gl3v_fixt_lib.py:117: KeyError: ('T2', 'T2S4.Kc', 'KL0')` (`moved_out_problems`: пропавшая строка) | то же; при пропавшей строке — «строка исчезла», а не `KeyError` |
| 6 | `fix_r8::test_r8_new_versions_pending_or_backed_by_a_report` | `:277: AssertionError: 1` | новая версия R8 — «ждёт проверки (R8)» или опирается на реестр; ожидание `own_registry_status` — своё чтение csv |
| 7 | `fix_r8::test_r8_verdict_mapping_declared_in_code` | `:285: TypeError: 'NoneType' object is not subscriptable` | `MAP` объявлено в коде; маркер `@R8` снят |
| 8 | `fix_h_r4::test_every_version_has_decision_reference` | `test_gl3v_fix_h_r4.py:82: AssertionError: 1` | исправлено общим `FL.decision_problems` (реестр) |
| 9 | `fixt_manifest::test_every_version_has_decision_reference_and_honest_status[1]` | `:118: assert ['T1S5.h1.Z.K...ёта проверки'] == []` | то же |
| 10 | `fixt_manifest::test_new_versions_of_release_are_not_marked_reproduced` | `:145: assert ['версия T1S5...аниями»', ...] == []` | «воспроизведено» допустимо, если есть строка реестра (и блок `hybrid` — по семейству id, `L8.backed_block`) |

Новые мутанты (G4): ссылка на реестр без строки с id версии; последняя строка «не воспроизведено» побеждает предыдущую; объект в ссылке не тот; отображение «подтверждена» → «воспроизведено» и его мутанты (`test_gl3v_fix_r8.py`, имена с `registry`); `moved_out_problems` при исчезнувшей строке даёт «строка исчезла», а не `KeyError`.

Маркеры «до заморозки R8» сняты везде: `grep -rn "NEEDS_R8\|@R8\|^R8 = " tests/` — пусто.

## Остальные красные полного прогона (91): исправлено в тестах (класс (а))

Все — ожидания под выпуск R7: «резерв» гибрида (h5 — C7 ANC, h22 — LightGBM, `резерв = модель`), `C4_FULL.md` как источник канала, зашитые числа/ id прежнего FIX. С R8 канал гибрида — блок `hybrid` манифеста (`T4C8H<h>.F`), резерва нет. Ожидания взяты из манифеста R8 и независимого пересчёта.

- `stat_*` (d1, gen, final_gen, final_rows, final_hyp, res): снят `NEEDS_R8`; резерв — только там, где в манифесте нет блока; id канала — `hb["id"]`; порог отличия канала от B0 — 1e-5 (у P5½ h5 канал близок к B0 = C7 ANC: 1,7·10⁻⁴); строка «HAR-J FINAL» в описании канала (`LIN = C7 над HAR-J FINAL`) — не «резерв = HAR-J FINAL».
- `cov_*` (cells, final, status, verify): `оформлено` = 9 + число каналов, проверенных по реестру; `rec_id == hb["id"]`; снимок покрывает `FIX/FIX_h*.json` и реестр вердиктов, а не `C4_FULL.md`; у R8 «подтверждена частично» может быть 0; мутант ниже цели на всех h (0,25); число в `test_mutants_change_real_counts` сравнивается с «изменённый файл» (`honest − 1`), а не с `honest` (часть таблиц устарела после регенерации потребителей).
- `svod_povtor`, `svod_src`: число и id версии — из манифеста (прежде 0,375 / `T2-FULL`, в R8 `T2S3.S1` 0,364); `parse_md` (удалён Р7-W8) заменён известным ответом `hyb.parse` на блоке манифеста.
- `otd_real`, `otd_known`: 21 строка таблицы 1 (строки «Гибрид: резерв …» нет); ANC h5 = B0 блока R8 (C7_FULL_STATS); мутанты «резерв подан как гибрид» — на `lint` и `_hybrid`.
- `pres_claims`, `pres_nonum`, `pres_struct`, `pres_r5_labels`, `def7_claims`, `def7_texts` (слайд 3): правило подписи — канал `T4C8H<h>.F` в каждом упоминании h5/h22 вместо слова «резерв»; мутанты — снятие подписи канала, снятие статуса H1 (все четыре слайда).
- `tab3_res`: тесты на удалённые `_hyb_res`, `hybrid_reserve`, `spec.C4_FULL_MD` заменены проверкой блока манифеста (`S._hyb`), отказов без блока/`frame`/ряда и строки гибрида h22 = `T4C8H22.F` в `TAB_ITOG_3.8_63.csv`.
- `t1s4_roles` (prev-цепочка): «до R6» ищется по `release < 6`, R6 — `release == 6`, без привязки к числу выпусков после R6.
- `fixv5b_t2019`: наличие `files_by_window` сверяется с манифестом выпуска, а не константой XGBoost h1.

**Обновление Р7-T9 (30.11):** № 1 и № 2 (5 тестов) исправлены кодом Р7-FX2, метки сняты; остаются только 2 теста № 3 («ждёт Р7-W8»).

## Остаётся красным (7) — помечены `xfail(strict=True)` с причиной (проект: «xfail strict до исправления»)

Хук остановки не пускает при красных, поэтому 7 тестов помечены `xfail(strict=True)` со ссылкой на этот файл. Проверка не ослаблена: после исправления кода (или пересборки выходов) тест даст XPASS, strict превратит его в красный — метку нужно снять. Метки: `RED_R8_1` (`t1s4_roles` ×2, `fixv5b_cov101`), `RED_R8_2` (`t4c4_h1k` ×2), `otd_real::test_t2_cells…`, `def7_texts::test_t2019_h5…`. Прогон этих пяти файлов: `23 passed, 7 xfailed`.

### № 1. (б) дефект кода — `t1s4.s4_spec.roles_without_jump` не знает версий T1S5 (3 теста)
- Файл: `models_v2/gl3v/t1s4/s4_spec.py:84–93, 96–110`. `spec_of_series_id("T1S5.h1.Z.K1E1")` бросает `KeyError` (знает `SERIES_SPECS` и `T1S4.h<h>.*`); `roles_without_jump` трактует `KeyError` как «роль без скачка» и объявляет нарушением роль HAR-J h1 R8 (`T1S5.h1.Z.K1E1`: `simplest`, `recommended`). На самом деле скачок есть: `t1s5.spec.has_jump(S5.build(S5.comps_of("Z.K1E1")).regs)` — истина (регрессор `J0`).
- Воспроизведение: `python3 -m pytest -q -p no:cacheprovider "tests/test_gl3v_t1s4_roles.py::test_every_harj_role_in_fix_has_jump_feature[1]" tests/test_gl3v_t1s4_roles.py::test_previous_fix_h1_h5_violations_are_exactly_the_harrv_roles_and_live_has_none tests/test_gl3v_fixv5b_cov101.py::test_live_fix_harj_roles_have_jumps_and_archive_keeps_previous_roles`.
  Вывод: `AssertionError: assert [(1, 'T1S5.h1...ecommended'))] == []  Left contains one more item: (1, 'T1S5.h1.Z.K1E1', ('simplest', 'recommended'))`.
- Что должен сделать автор: научить `spec_of_series_id` версиям `T1S5.h<h>.<имя>` через `t1s5.spec` (`comps_of`, `build`; `has_jump(sp.regs)`); `KeyError` оставить для действительно неизвестных id.
- Тест листа Р7-T8b (зелёный, не заменяет проверку выше): `test_t1s5_roles_of_live_fix_h1_have_jump_by_t1s5_own_spec`.
- Статус перепроверки (конец листа): красный, код не исправлен.
- **Статус Р7-T9 (30.11): исправлено Р7-FX2** (`spec_of_series_id` знает `T1S5.h1.*`, неизвестное имя — `KeyError`). Метки `xfail` у трёх тестов сняты, тесты зелёные; добавлен `test_gl3v_t1s4_roles.py::test_s4_spec_knows_t1s5_versions_by_t1s5_own_spec_and_unknown_is_keyerror` (спецификация = `t1s5.spec`, неизвестное имя и `T1S5.h5.*` — `KeyError`, мутант «скачка нет» ловится).

### № 2. (б) дефект кода — закрытый этап цикла 4 читает живой FIX (класс № 178/215/222/223) (2 теста)
- Файл: `models_v2/gl3v/t4c4/h1k.py:33` (`gate` зовёт `CH.check_versions(H)`), `models_v2/gl3v/t4c4/chan.py:57–63` (`check_versions` читает `fix_of(h)` = живой `FIX_h{h}.json`; `DECLARED[1]["X"] = "T2-FULL"`). После выпуска R8 наиболее точная XGBoost h1 по М17 dev в живом манифесте — `T2S3.S1`, и проверка отказывает: `VersionMismatch: h1 X: объявлено T2-FULL, наиболее точная по М17 dev — T2S3.S1`.
- В коде уже есть нужное: `models_v2/gl3v/t4c4/fixarch.py:35–37` — `check_versions` на FIX выпуска регистрации. `h1k.gate` должен звать его.
- Воспроизведение: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_t4c4_h1k.py`; вывод `models_v2/gl3v/t4c4/chan.py:63: VersionMismatch … объявлено T2-FULL, наиболее точная по М17 dev — T2S3.S1`.
- Тесты не ослаблены.
- Статус перепроверки (конец листа): красный, код не исправлен.
- **Статус Р7-T9 (30.11): исправлено Р7-FX2** (`h1k.gate` читает FIX выпуска регистрации через `fixarch`). Метки `xfail` у двух тестов `test_gl3v_t4c4_h1k.py` сняты, тесты зелёные.

### № 3. «ждёт Р7-W8» — выходы потребителей не пересобраны (2 теста)
- `otd_real::test_t2_cells_equal_sources`: `StopIteration` на `x["version"] == "T1S5.h1.Z.K1E1"` в `STAT/SLOZHNOST_V2.csv`: таблица сложности (генератор `stat.slozhnost2`) собрана по снимку R6/R7 и не содержит новой рекомендованной версии HAR-J h1. `python3 -m models_v2.gl3v.stat.slozhnost2 --check` зелёный (сверка со снимком), пересборка под R8 — за автором Р7-W8. Тест не менялся.
- `def7_texts::test_t2019_h5_hybrid_row_says_channel_not_computed_everywhere`: `TAB/T2019/T2019.csv`/`.md` и строка «Гибрид | H = 5» `TAB/TAB_ITOG_3.5.md` ещё несут «C7 ANC (109) … резерв = HAR-C, расчёта нет» (строка «первое место» уже обновлена: «гибрид: P5½ (114) на тесте 2019 не считался»). Ожидание тестом: ступень блока (`P5½`) и «не считался» во всех местах строки h5, без «C7 ANC на тесте 2019» и «резерв = HAR-C, расчёта нет». Тест переписан под R8 (прежний держал «C7 ANC») и останется красным, пока `tab3`/`t2019` не пересоберут тексты.
- Статус перепроверки (конец листа): оба красные (выходы не пересобраны).

## Изменения, не относящиеся к листу

`docs/otchety/gl3v/REESTR.csv` изменён чужим листом (регистрации `T4C9*`, цикл C9, последняя запись 14:00:13); sha до/после листа расходится только по нему. Тесты листа в реестр и боевые каталоги не пишут (sha 31 файла `FIX/*`, `VERIFY_STATUS_ITOG.csv` и др. равны).
