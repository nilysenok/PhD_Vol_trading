# GATES — Р5-HJS3: HAR-J h = 1, систематическая абляция (kodir, автор T1, 28.11.2026)

## G1 — карточка S3_CARD.md до счёта; регистрация каждого кандидата до его расчёта; N ≤ 100; тесты не пишут в боевой реестр
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s3_reg.py tests/test_gl3v_t1s3_rule.py
EXPECT: зелёные
EVIDENCE: 11 passed (28.11 22:5x). Регистраций листа 80 пар (72 dev + 8 full) ≤ 92 (карточка, разд. 6) ≤ 100; карточка sha 5e2d794e… во всех; ряды записаны после регистрации (`test_series_files_registered_before_written`); `no_real_registry_writes` — автоиспользуемая заглушка в rule-тестах

## G2 — вложение: спецификация FINAL ≡ точная версия (KL1) побитно на dev; кандидаты убирают ровно один названный компонент
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s3_calc.py tests/test_gl3v_t1s3_spec.py
EXPECT: зелёные
EVIDENCE: 13 passed (`test_real_final_dev_series_equals_fix_exact_bitwise`: ряд FINAL листа с КЛ1 равен `FIX` побитно; d, w, m ≡ T1S2 побитно; сочетание «без скачков + общий» ≡ S1 побитно на реальных рядах — в tests/test_gl3v_t1s3_report.py)

## G3 — PIT: модель шага из прошлого, признаки скачков без будущего, калибровка на своём ряде; мутанты ловятся
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s3_pit.py
EXPECT: зелёные
EVIDENCE: 8 passed (мутанты: модель шага из будущего; ln J_t со строки t + 1 — ловятся)

## G4 — правило (42) через `stat.ni_upper` против точной (и справочно против S1); сочетание и откат; рекомендация
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s3_rule.py tests/test_gl3v_t1s3_tables.py
EXPECT: зелёные
EVIDENCE: 14 passed (воспроизводятся закрытые решения: S1 против FINAL 0,27 % / 0,87 % — `T1/S/decision.json`; K6x0 против FINAL — `STAT/NI_FIX.csv`; мутанты: откат убирает меньшую потерю, база правила S1, перепутанный знак потери — ловятся)

## G5 — dev: одиночные абляции, ABD-контроль, сочетание; decision.json
CHECK: zapusk T1S3-dev `s3_run --dev`
EXPECT: s3_dev_variants.csv, decision.json, inputs.json, строки res в реестре
EVIDENCE: ok (ZAPUSKI.csv, T1S3-dev rc 0, 22:30). Рекомендована T1S2.R1 (прежняя); сочетание Z.Aj0Aj1Aj2Aj3Aj4Bp принято и совпадает с S1

## G6 — full принятых новых кандидатов
CHECK: zapusk T1S3-full `s3_run --full`
EXPECT: s3_full_*.csv; регистрация до расчёта
EVIDENCE: ok (T1S3-full rc 0, 22:31); 8 кандидатов, `s3_full_rows.csv`

## G7 — время обучения (вычисление, не выбор)
CHECK: zapusk T1S3-time `s3_run --time`
EXPECT: timing.json
EVIDENCE: ok (T1S3-time rc 0, 22:32), 10 версий

## G8 — отчёты генератором: S3_DEV.md, S3_FULL.md, S3_SLOZHNOST.csv, SPEC_MIN.md; `--check` совпадает и ничего не пишет
CHECK: python3 -W ignore -m models_v2.gl3v.t1s3.s3_report --write; python3 -W ignore -m models_v2.gl3v.t1s3.s3_report --check; python3 -W ignore -m pytest -q tests/test_gl3v_t1s3_report.py
EXPECT: OK; зелёные
EVIDENCE: «OK: отчёты совпадают с пересчётом»; 8 passed (подменённое число в отчёте и в decision.json ловится; ссылки файл:строка = коду; Z ≡ S1 по сохранённым рядам)

## G9 — соседи не сломаны: закрытые `--check` S, S2 зелёные
CHECK: python3 -W ignore -m models_v2.gl3v.t1s2.s2_report --check; python3 -W ignore -m models_v2.gl3v.t1s.s_report --check
EXPECT: OK
EVIDENCE: оба «OK: отчёты совпадают с пересчётом»; тесты t1s, t1s2: 86 passed
