# GATES — Р4-T1C6, HAR-J h22 цикл 6, kodir, 28.11.2026

## G1 — карточка C6_CARD.md до счёта, регистрация 7 пар до расчёта
CHECK: `c6_run --reg`; сверка времени строк реестра (10:16:02) и файлов `T1c6.*` (10:17:2x)
EXPECT: 7 пар зарегистрированы раньше рядов
EVIDENCE: «зарегистрировано новых пар: 7»; reg 10:16:02, ряды dev 10:17; тест `test_series_files_registered_before_written` зелёный

## G2 — аналитический контроль: c = среднее y/F минимизирует QLIKE на закрытом пуле
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c6_calc.py
EXPECT: зелёные
EVIDENCE: 6 passed (`test_analytic_control_mean_ratio_minimises_qlike`, `test_one_group_equals_common_c_and_kal_kl3`)

## G3 — PIT: «закрыто + 1», границы групп по всей выборке, режим дня d + 1 — мутанты ловятся
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c6_pit.py
EXPECT: зелёные
EVIDENCE: 4 passed вместе с calc (10 passed)

## G4 — контроли CL и CS (20 сдвигов, seed 20261201, сетка dev), правило принятия
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c6_ctrl.py tests/test_gl3v_t1c6_build.py
EXPECT: зелёные
EVIDENCE: 8 + 1 passed; все 23 теста листа: `pytest -q tests/test_gl3v_t1c6_*.py` → 23 passed

## G5 — dev: 3 варианта + контроли, правило принятия, decision.json
CHECK: zapusk T1C6-dev2 `c6_run --dev`
EXPECT: dev_*.csv, decision.json
EVIDENCE: статус ok; selected = null, принято 0 из 3

## G6 — отчёт генератором и --check
CHECK: python3 -W ignore -m models_v2.gl3v.t1c6.c6_report --write ; --check
EXPECT: OK
EVIDENCE: OK

## G7 — full только принятых
CHECK: c6_run --full
EXPECT: отказ «ни один вариант не принят»
EVIDENCE: «full не считается: ни один вариант не принят на dev», rc=1

## G8 — чужие файлы не затронуты, файлы ≤ 200 строк
CHECK: git status по путям вне владения; wc -l
EXPECT: правок чужого нет; ≤ 200
EVIDENCE: правки только в t1c6/, T1/C6/, tests/test_gl3v_t1c6_*; максимум 108 строк (реестр дозаписан: 7 reg, 7 res, 1 побочная reg T1-C6-FCL — см. C6_DEV.md разд. 8)

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
