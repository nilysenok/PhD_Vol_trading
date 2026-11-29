# GATES — T1S6: HAR-J h5, свободный член по геометрическому уровню бумаги (Cjg), kodir (автор T1), 29.11.2026

Карточка: `docs/otchety/gl3v/RAZBOR_9/LIST_HJ5.md`. Новизна против отвергнутого P1/S2-P1: см. `S6_DEV.md`, разд. 1.

## G1 — регистрация до счёта: 7 пар dev (KL0, КЛ1, КЛ2, КЛ3, КЛ6, КЛ6b, CjgP) до расчёта; ряды записаны не раньше регистрации; N по своим строкам; тесты не пишут в боевой реестр
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s6_reg.py
EXPECT: зелёные
EVIDENCE: 9 passed (в общем прогоне t1s6+t1s4: 89 passed). Регистрации — `T1S6.h5.Cjg.{KL0,KL1,KL2,KL3,KL6,KL6b}` и `T1S6.h5.CjgP`, 7 пар, 11:56 до счёта; мутант «регистрация после счёта» и «КЛ Cjfe поверх Cjg» ловятся; `no_real_registry_writes` — автоиспользуемая заглушка

## G2 — уровень m строго PIT: порча RV после t не меняет m_{i,t} и прогноз строки t; мутанты (уровень по всей выборке, день t+1, уровень в уровнях, <125 дней, константа) ловятся
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s6_pit.py
EXPECT: зелёные
EVIDENCE: 7 passed; мутанты lead, whole, in_levels, filled ловятся (прогноз до года порчи не меняется, после меняется)

## G3 — известный ответ: вложение (m → 17 фиктивных = Cjfe побитно; κ ≡ 0 = P1 побитно), восстановление κ на синтетике, κ̂ ≈ 0 без связи, Cjg ≠ P1 при κ̂ ≠ 0
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s6_known.py tests/test_gl3v_t1s6_tables.py
EXPECT: зелёные
EVIDENCE: 5 + 3 passed; на реальных dev-данных `dummies` = `T1s4.Cjfe.KL0.dev.h5`, `none` = `T1s4.P1.KL0.dev.h5` побитно; κ̂ = 0,50 при истинных 0,50 (допуск 0,10), без связи |κ̂| ≤ 0,16 (допуск 0,20); решение (42) на ряде Cjfe воспроизводит `S4/decision.json`

## G4 — контроль CjgP (перестановка m между бумагами внутри года, 20 реализаций, seed 20261129); чужая калибровка (Cjfe поверх Cjg) ловится
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s6_perm.py
EXPECT: зелёные
EVIDENCE: 7 passed; перестановка — биекция бумаг внутри года, сечение по датам сохранено, PIT, p = (1 + k)/(n + 1) на известном ответе; dev: k = 0 из 20, p = 0,048

## G5 — dev: ряд Cjg, КЛ по (24) на своём ряде (37), решение (42) против точной (FINAL + КЛ1) и справочно против T1S4.h5.Cjfe; decision.json
CHECK: python3 -W ignore -m models_v2.gl3v.t1s6.run --dev
EXPECT: rc 0; decision.json, inputs.json, s6_dev_variants.csv, строки res в реестре
EVIDENCE: rc 0 (11:57). Cjg + КЛ1: М17 dev 0,3791 против точной 0,3740; потеря 1,35 %, граница 4,29 % — (а) нет, (б) нет, не принята; против Cjfe 1,30 % / 4,35 %; 7 строк res в реестре

## G6 — full только принятой; при непринятой full не считается
CHECK: python3 -W ignore -m models_v2.gl3v.t1s6.run --full
EXPECT: rc 2 «не принята» без записи (принята — rc 0)
EVIDENCE: rc 2, «full не считается: Cjg не принята по (42) на dev»; регистрации `T1S6.h5.Cjg.full.*` нет, S6_FULL.md не создан

## G7 — отчёт генератором S6_DEV.md; `--check` совпадает и ничего не пишет; неизвестный флаг — отказ без записи
CHECK: python3 -W ignore -m models_v2.gl3v.t1s6.report --write; python3 -W ignore -m models_v2.gl3v.t1s6.report --check; python3 -W ignore -m pytest -q tests/test_gl3v_t1s6_report.py
EXPECT: OK; зелёные
EVIDENCE: «OK: отчёты совпадают с пересчётом», rc 0; 8 passed; мутанты «--check пишет», подмена числа, снятая строка ловятся

## G8 — узкая проверка: py_compile, файлы t1s6 ≤ 300 строк, соседи T1S4 зелёные, FIX не тронут
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s6_*.py tests/test_gl3v_t1s4_*.py; git status --short docs/otchety/gl3v/FIX
EXPECT: зелёные; FIX не изменён
EVIDENCE: 89 passed; py_compile ok; файлы 76–128 строк; `git status` по FIX пуст

## ABANDON (только с причиной)
нет

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
