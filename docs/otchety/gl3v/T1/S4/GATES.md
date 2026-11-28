# GATES — Р5-HJS4: простая HAR-J со скачками, h = 1 и h = 5 (kodir, автор T1, 28.11.2026)

## G1 — карточка S4_CARD.md до счёта; регистрация каждого кандидата до его расчёта; N в пределах потолка; тесты не пишут в боевой реестр
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s4_reg.py tests/test_gl3v_t1s4_rule.py
EXPECT: зелёные
EVIDENCE: зелёные (в общем прогоне t1s4_*: 48 passed, 2 xfailed). Регистраций листа 46 пар (44 dev + 2 full) ≤ 120; Cj h1 не регистрировалась заново; `no_real_registry_writes` — автоиспользуемая заглушка; ряды записаны после регистрации

## G2 — вложение и PIT: база h1 (Cj) — ряд S3 побитно; кандидаты меняют ровно один названный компонент; КЛ на своём ряде; мутанты ловятся
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s4_calc.py tests/test_gl3v_t1s4_spec.py
EXPECT: зелёные
EVIDENCE: зелёные; Cj, посчитанная модулем S4, равна ряду S3 побитно (КЛ0 и КЛ1, реальные dev-данные); PIT на синтетике h1/h5; мутанты «модель шага из будущего», «скачок со строки t + 1» ловятся

## G3 — dev: цепочки (50)/(87) по h, правило (42) против точной (FINAL + КЛ1), сочетание, рекомендация; decision.json
CHECK: zapusk T1S4-dev `s4_run --dev`
EXPECT: decision.json, inputs.json, s4_dev_variants.csv, строки res в реестре
EVIDENCE: ok (T1S4-dev rc 0, 23:35). h1: Cj 0,27/0,90 да; C1 8,26/10,97 нет; R1 0,09/0,68 да; R2 0,53/1,70 нет; F1 1,07/2,00 нет → рекомендована R1. h5: Cjfe 0,05/0,19 да; P1 1,46/3,26 нет; C1 5,77/11,55 нет; R1 0,36/3,45 нет; F1 4,67/9,50 нет → рекомендована Cjfe

## G4 — full принятых; регистрация до расчёта
CHECK: zapusk T1S4-full `s4_run --full`
EXPECT: s4_full_*.csv
EVIDENCE: ok (T1S4-full rc 0, 23:37): Cj h1 0,3733 (из S3); R1 h1 0,3744; Cjfe h5 0,6337 (цели 0,480 и 0,740 достигнуты)

## G5 — отчёты генератором S4_DEV.md, S4_FULL.md, SPEC_MIN.md; `--check` совпадает и ничего не пишет; неизвестный флаг — отказ без записи
CHECK: python3 -W ignore -m models_v2.gl3v.t1s4.s4_report --write; python3 -W ignore -m models_v2.gl3v.t1s4.s4_report --check; python3 -W ignore -m pytest -q tests/test_gl3v_t1s4_report.py
EXPECT: OK; зелёные
EVIDENCE: «OK: отчёты совпадают с пересчётом»; зелёные (check не пишет; флаг --chek → rc 2 без записи; подмена числа в decision.json и в тексте, удаление строки «параметров» ловятся; HAR-RV только «контроль, не замена»)

## G6 — тест ролей: каждая роль HAR-J в FIX содержит скачки; на текущем FIX h1/h5 красный (xfail strict до выпуска по (101)); мутант «роль без скачка» ловится
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s4_roles.py
EXPECT: зелёные (xfail strict — ожидаемый)
EVIDENCE: 5 passed, 2 xfailed (h1, h5, strict); красные роли на живом FIX — `T1S2.R1` (h1), `T1-U5-K6x0` (h5); мутанты «роль без скачка», «has_jump ≡ True» ловятся

## G7 — роли HAR-J в FIX h22 содержат скачки (ничего не считать)
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s4_roles.py -k h22
EXPECT: зелёный
EVIDENCE: зелёный; роли h22 (точная, простая, рекомендованная) — только `T1-FULL-FINAL` со скачками; счёта нет

## G8 — узкая проверка: py_compile, соседи T1 (t1s, t1s2, t1s3) зелёные; FIX не тронут
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s3_*.py tests/test_gl3v_t1s2_*.py tests/test_gl3v_t1s_*.py; git status --short docs/otchety/gl3v/FIX
EXPECT: зелёные; FIX этим листом не изменён
EVIDENCE: py_compile ok; 132 passed. Изменения в `FIX/` в `git status` — не мои (вероятно, лист Р5-FIXV); лист FIX только читал
