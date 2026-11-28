# GATES_V6 — лист Р5-FIXR6 (волна 5j), 29.11.2026

Команды — из корня репозитория, `python3 -W ignore -m models_v2.gl3v.<модуль>`. Коммит не делается. Процессов ≤ 2.
Номер выпуска FIX — 6 (R4 = первое переиздание Р4-FIX, R4B, R5 = Р5-FIXV, R6 = этот); пишется в манифест полем `release`.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Прежние манифесты и SPEC в архиве | `shasum` до и после копирования в `FIX/arhiv/*_5f5e6188.*` | sha равны | архив `arhiv/FIX_h{1,5,22}_5f5e6188.json` на месте (проверка sha при копировании — в начале листа) |
| G2 | Роли HAR-J: h1 simple и рек. `T1S4.h1.R1`, h5 `T1S4.h5.Cjfe`, exact без изменений; HAR-RV — только строки контроля | `common.fix_h --check 1/5/22`; `pytest tests/test_gl3v_t1s4_roles.py` | роли без скачков — нет | `--check` rc 0 для 1, 5, 22; два теста `test_every_harj_role_in_fix_has_jump_feature` XPASS(strict) — ожидаемо |
| G3 | Остальные роли и каналы гибрида не менялись | сравнение с архивом (скрипт scratchpad `cmp_fix.py`) | расхождения только у HAR-J h1, h5 | расхождения только у HAR-J h1, h5 |
| G4 | Заморозка | `common.fix_h --check h` для 1, 5, 22 | rc 0 | rc 0, rc 0, rc 0 |
| G5 | id T2019 по (105): суффикс `.F6`; регистрация до расчёта | `t2019 --write`, `--check` | rc 0 | `--check` rc 0; в `REESTR.csv` 6 строк `reg` `.F6` до расчёта |
| G6 | Цепочка пересобрана | `--write` stat (ni_fix, slozhnost, tekushchie, final, slozhnost2), tab3, fig4, svod, pres, cov; затем все `--check`, `--check-known` | rc 0 | все `--check` и `--check-known` rc 0 (scratchpad `checks.sh`) |
| G7 | Закрытые снимки зелёные | `t4c2.rep`, `t4c3.rep`, `t2ust.build`, `t2019`, `t2s2/t3s2.report dev/full` `--check` | rc 0 | 8 из 8 rc 0 (scratchpad `checks2.sh`) |
| G8 | В svod/cov HAR-J простая/рекомендованная — со скачками, HAR-RV — строкой контроля | чтение `SVOD.md`, `COVERAGE/TSELI_12.md`, `STATUSY.md` | есть | `T1S4.h1.R1`, `T1S4.h5.Cjfe` в SVOD; строка «Контроль HAR-RV, не замена HAR-J (101)» в TSELI_12.md; основание в STATUSY |
| G9 | Тесты по маскам; красные — класс (а) и (г) | `pytest -q tests/test_gl3v_{…}*.py` | перечень в `RED_V6.md` | 26 failed, 581 passed, 1 skipped; перечень в `RED_V6.md`; два красных класса (п) без связи с R6 |
| G10 | `RED_V6.md` | чтение файла | все красные перечислены | перечислены 26 (по строкам таблицы); значения — из генераторов `--check`, не пересчёт из parquet |
