# GATES — LIST_HJ1: упрощение HAR-J h = 1 сверх S4 (kodir, автор T1, 29.11.2026)

Отступление: файл гейтов записан после кода и счёта (не до), доказательства — из прогонов ниже.

## G1 — регистрация пар до счёта; карточка = sha `RAZBOR_9/LIST_HJ1.md`; N по своим строкам (18 пар: 15 dev + 3 full ≤ 22); тесты не пишут в боевой реестр
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s5_reg.py
EXPECT: зелёные
EVIDENCE: 13 passed; пары K1 (2), E1 (6), R3 (6) зарегистрированы до первого счёта, Z.K1E1 (1) — перед своим счётом, full 3 пары; мутант «регистрация после счёта» ловится

## G2 — вложение и PIT: σ̂² := 0, раздельные коэффициенты, шаг 2 = `T1s4.R1.KL0/KL1` побитно (реальные dev-данные); σ̂² и модель якоря не используют пары после 31.12.(A − 1); мутанты ловятся
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s5_calc.py
EXPECT: зелёные
EVIDENCE: 20 passed; мутанты: ddof = 0, сумма w и m в уровнях, расписание якорей, σ̂² по всей выборке, общий коэффициент вне окна, калибровка по всей выборке / по чужому ряду

## G3 — dev: K1, E1, R3 против точной (FINAL + КЛ1), сочетание, рекомендация
CHECK: python3 -W ignore -m models_v2.gl3v.t1s5.run --dev
EXPECT: decision.json, inputs.json, s5_dev_*.csv; строки res в реестре
EVIDENCE: rc 0. K1 0,17/0,72 да; E1 0,31/0,88 да; R3 1,08/1,66 нет; Z.K1E1 0,40/0,83 да; рекомендована Z.K1E1 (5 параметров, 1 компонент)

## G4 — full принятых (K1, E1, Z.K1E1); регистрация до расчёта
CHECK: python3 -W ignore -m models_v2.gl3v.t1s5.run --full
EXPECT: s5_full_*.csv
EVIDENCE: rc 0. М17 full K1 0,3754; E1 0,3752; Z.K1E1 0,3763 (R1 0,3744; цель 0,480)

## G5 — отчёты генератором; `--check` совпадает и ничего не пишет; неизвестный флаг — отказ без записи
CHECK: python3 -W ignore -m models_v2.gl3v.t1s5.report --write; python3 -W ignore -m models_v2.gl3v.t1s5.report --check; python3 -W ignore -m pytest -q tests/test_gl3v_t1s5_report.py
EXPECT: OK; зелёные
EVIDENCE: «OK: отчёты совпадают с пересчётом», rc 0; 11 passed (мутант «check пишет», подмена числа, фраза об исчерпании, формулы)

## G6 — у каждой версии скачок (101); HAR-RV только «контроль, не замена»; в FIX ничего не выпущено
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s5_reg.py -k rule_101; python3 -W ignore -m pytest -q tests/test_gl3v_t1s5_report.py -k harrv
EXPECT: зелёные
EVIDENCE: зелёные; изменений в `docs/otchety/gl3v/FIX` этим листом нет
