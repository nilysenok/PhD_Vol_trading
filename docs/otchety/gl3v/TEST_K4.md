# TEST_K4 — тестировщик пакетов волн 3c–3d (Р3-TST4, 27.11.2026)

Тестировщик не автор. Код моделей не менялся; мутанты — копии модулей в `scratchpad/gl3v/R3T4/`. Боевые реестр, журнал и ряды не писались (реестр до и после `--check` — одинаковый md5).

## Что добавлено

| файл | что проверяет |
|---|---|
| `tests/test_gl3v_r4t_util.py` | загрузчик мутантов (якорь обязан встречаться один раз) |
| `tests/test_gl3v_r4t_cli.py` | неизвестный флаг у 19 CLI (ненулевой код; код 2 у 15), охрана `__main__`, блоки `__main__` без записи у модулей, не читающих argv, раннеры `c4_run`/`c5_run`/`ad_run` не вызывают регистрацию и расчёт при отказе |
| `tests/test_gl3v_r4t_runner.py` | `t1c4.c4_runner` (общий для циклов 4, 5, 3B1): регистрация до расчёта, ключ кэша по каждому входу, отказ перезаписи ряда, мутанты «без проверки регистрации» и «перезапись разрешена» |
| `tests/test_gl3v_r4t_t3.py` | `t3c4`/`t3c5`: регистрация до счёта (матрица не читается), совпадение ключа и кода, отказ перезаписи, `--check-reg` по времени файла, `record` только после ряда и один раз, разбор команд |
| `tests/test_gl3v_r4t_t2h.py` | калибровка по зёрнам, запись ряда КЛ2 без перезаписи, признаки диагностики HYDR (рыночные признаки, опорные среднее и σ) |
| `tests/test_gl3v_r4t_c5.py` | контроли цикла 5: разности к B0, сводка и p по перестановкам, выбор самой простой |
| `tests/test_gl3v_r4t_svod_fig.py` | `fig.kalfig` (известный ответ, допуск, отказы, `--check` не пишет) и `svod.sections` |
| `tests/test_gl3v_r4t_t4c2.py` | граница MIN_POOL, границы DEV_END, `reg` |
| `tests/test_gl3v_m17_steps_svod.py` | приведён к (29)/(30): цель по основной спецификации (ряд + выбранная калибровка), проверка «воспроизведено», мутанты «цель по некалиброванному М17» и «таргет без проверки» |

Мутации поймано: runner 2, t3c4/t3c5 1 (`--check-reg`), t2h 3, c5_tables 6, kalfig 2, t4c2 2, SVOD 2.

## Р3-G-TST (27.11): метки сняты, дефекты 1–5 исправлены волной 3f

Метки xfail сняты с 8 тестов и `test_real_check_is_green` (XPASS strict после правок 3f и `svod.build --write`). Для каждой снятой метки добавлен мутант (копия модуля в `scratchpad/gl3v/R3TG/`, код не правился); тест на честном коде зелёный, на мутанте красный:

| Дефект | Тест на честном коде | Мутант (тест) |
|---|---|---|
| 1 | `test_unknown_step_name_refuses_before_registering_anything` (c4, c5) | `fit__no_check_steps`: убран `_check_steps` (`test_unknown_step_mutant_without_check_is_caught`) |
| 2 | `test_full_registration_without_acceptance_refuses_and_main_without_steps_too` (c4, c5) | `fit__no_accept_check`: ранний `return` для full (`test_full_registration_mutant_without_acceptance_check_is_caught`) |
| 3 | `test_full_must_not_register_non_hypothesis[C1, ZZ]` | `c4_run`/`c5_run__no_hyp_check_*`: убрана проверка `S.HYP` (`test_full_mutant_without_hypothesis_check_is_caught`, 4 варианта) |
| 4 | `test_wave_reads_process_count_at_end_of_ownership_line` | `sections__procs_line_start`: якорь `^` у `PROCS` (`test_wave_process_count_mutant_anchored_at_line_start_is_caught`) |
| 5 | `test_every_lead_of_current_wave_has_main_output` | `sections__lead_out_empty`: статичный словарь (`test_lead_out_mutant_with_static_dict_is_caught`) |
| SVOD | `test_real_check_is_green` | сама проверка — сверка с пересборкой; мутанты сводки — в `svod.build --check-known` и `test_gl3v_m17_steps_svod.py` |

Мутации поймано: +9 (в сумме по листу 8 вариантов параметров плюс 2 для сводки). Каталог мутантов по умолчанию в `tests/test_gl3v_r4t_util.py` теперь `R3TG`.

Прогон: `python3 -W ignore -m pytest tests/test_gl3v_*.py -q -p no:cacheprovider` — 1477 passed, 2 xfailed (прежние: `test_gl3v_m7_sha_iso.py`, `test_gl3v_m7z_mut.py::test_nn_cache_key_changes_with_epochs`), 0 failed, 343 с.

Ниже — история до волны 3f (разделы «Найденные дефекты» и «Красное не из этого листа» устарели: все пять дефектов исправлены).

## Найденные дефекты (xfail strict, код не правился) — историческое

1. `t3c4.fit.register` / `t3c5.fit.register`: неизвестное имя ступени молча игнорируется, `register dev ОПЕЧАТКА` пишет в реестр только карточку, rc 0. Тест `test_unknown_step_name_must_refuse_before_registering_anything`.
2. `register full` без перечня регистрирует все ступени (docstring: «full — только для принятых»; принятие кодом не проверяется). Тест `test_full_registration_without_explicit_steps_must_refuse`.
3. `t1c4.c4_run.run_full` / `t1c5.c5_run.run_full`: регистрирует `F<selected>` для любой строки `decision.json` до проверки, что это гипотеза; следом расчёт падает на assert, строка реестра остаётся. Тест `test_full_must_not_register_non_hypothesis` (C1, ZZ).
4. `svod.sections._wave`: «Процессов ≤ N» читается только с начала строки; три листа текущей волны пишут «Процессов 1.» в конце строки «Владение:», в сводке «—». Тест `test_wave_reads_process_count_at_end_of_ownership_line`.
5. `svod.sections.LEAD_OUT` перечисляет выходы листов только волны 3d; листы волны 3e получают «—». Тест `test_every_lead_of_current_wave_has_main_output`.

Наблюдения без теста: у `t2h.fix_ready`, `hydr_report`, `simp_out`, `simp` неизвестный флаг даёт код 1 (`SystemExit("текст")`), у прочих 2; `t2h.hydr`, `hydr_feat`, `t4c2.reg` argv не читают (`hydr_feat` при запуске обучает модель, `reg` — сухой прогон).

## Красное не из этого листа

- `tests/test_gl3v_m17_steps_svod.py::test_real_check_is_green`: `SVOD.md` расходится с пересборкой — раздел «Чем заняты кодеры» берёт последнюю волну из файла заданий (теперь 3e), а `SVOD.md` собран на 3d. Нужна пересборка `svod.build --write` автором сводки. Сама проверка зависит от файла заданий, который правится каждую волну (класс № 178/215: закрытый артефакт сверяется с изменяемым источником).
- Автор T4 дописывает `t4c2`: на момент прогона (`pytest tests/test_gl3v_*.py`) красного от его правки нет.

## Итог прогона

`python3 -W ignore -m pytest tests/test_gl3v_*.py -q -p no:cacheprovider`: 1447 passed, 10 xfailed (5 дефектов листа в 10 вариантах параметров плюс прежние), 1 failed (`test_real_check_is_green`, причина выше), 349 с.

## Не сделано

- `t1c4` и `t1c3b/ad_*` отдельных мутаций сверх уже имеющихся тестов авторов не добавлено: `c4_walk`, `c4_feat`, `c5_slope` покрыты `test_gl3v_t1c4_*`, `test_gl3v_t1c5_*` (PIT, вложение B0 побитно, мутанты). Независимый пересчёт на реальной панели не делался (долго, без сети).
- `t3c4.fit.run_series` / `t3c5.fit.forecast` — обучение не запускалось; проверены только порядок проверок до матрицы и отказ перезаписи.
- `hydr_feat.run` и `fig.plot` — не проверялись.
