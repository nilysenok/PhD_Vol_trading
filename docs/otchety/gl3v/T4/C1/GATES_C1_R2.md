# GATES — Р2-T4F2: шкала С гибрида без сессий выходного дня, kodir (автор T4), 27.11.2026

Основание: толкование (17), протокол разд. 2 (шкала С), лист `docs/zadaniya/2026-11-27_gl3v_k2.md` «Р2-T4F2».

Расследование (до правки): в складе M10 цикла 1 выходных сессий не 2, а 5 дат (2016-02-20, 2018-04-28, 2018-06-09, 2018-12-29, 2021-02-20; 80 строк склада); в панели dev на t⁺ в выходной — 68 строк на h (4 даты × 17) и столько же с началом в выходной. Карточка и тест называли только 28.04.2018 и 20.02.2021.

## G1 — карточка возвращена к тексту регистрации цикла 1
CHECK: shasum -a 256 docs/otchety/gl3v/T4/C1_CARD.md
EXPECT: начинается с 8a8813e6
EVIDENCE: 8a8813e68f97b08ae93e994aae5605aa92e36d85d1cf9066f328244d7c86a18b (копия `git show gl3-v:docs/otchety/gl3v/T4/C1_CARD.md`)

## G2 — склад M10 без сессий выходного дня; test_card_no_weekend_sessions — XPASS
CHECK: python3 -W ignore -m pytest tests/test_gl3v_t4_c1_dre.py -q -p no:cacheprovider
EXPECT: test_card_no_weekend_sessions даёт XPASS(strict); test_working_saturday_session_is_kept_by_code красный (фиксировал прежнее поведение)
EVIDENCE: «[XPASS(strict)] VERIFY_C1 З3 …»; FAILED test_working_saturday_session_is_kept_by_code, FAILED test_card_no_weekend_sessions (strict-XPASS); склад: 31 878 → 31 798 строк (−80)

## G3 — регистрация `.r2` до счёта
CHECK: python3 -W ignore -m models_v2.gl3v.t4.c1_run check-reg-r2; python3 -W ignore -m models_v2.gl3v.t4.c1_run check-reg
EXPECT: «реестр: ок» обе
EVIDENCE: «реестр: ок» rc 0 обе; register-r2: 63 пары (21 id × 3 h) + 2 абляции h = 1 (регистрация абляций — в `_unit`, до их расчёта); id `T4.<ступень>.C.r2`, note `rev=r2`, code_sha 77e25f76…; PIT-проверки pit-r2: «все проверки пройдены»

## G4 — старые строки и ряды не тронуты
CHECK: shasum -a 256 -c (снимок 14:19 до правки: 15 файлов docs/otchety/gl3v/T4/C1 и 119 файлов data/regen/gl3v/T4); head -n 1415 REESTR.csv | shasum -a 256
EXPECT: все OK; sha префикса реестра 9505dfb6…
EVIDENCE: 0 расхождений из 15 и 0 из 119; префикс реестра 9505dfb647d699b3… (совпал)

## G5 — шкала О не изменилась побитно
CHECK: python3 -W ignore -m models_v2.gl3v.t4.c1_r2 prove-o
EXPECT: все величины и ряды равны сохранённым
EVIDENCE: по h = 1, 5, 22: 28 из 28 равны (`C1_R2_O_PROOF.csv`: ряды, d1, цепочка, кадр, контроли, абляции, шаги); файлы O (T4.*.h*.parquet без `.C`, C1_unit_h*_O.pkl) входят в G4

## G6 — «что изменилось» (М17 и D1 отдельно) и сверка
CHECK: python3 -W ignore -m models_v2.gl3v.t4.c1_r2 --check; python3 -W ignore -m models_v2.gl3v.t4.c1_rep --check
EXPECT: «сверка ок» обе
EVIDENCE: «ревизия r2: сверка ок»; «отчёт: сверка ок»; изменившихся величин 1 237 (D1_ряды 72, M17_ряды 69, таблицы цикла 1 по таблицам)

## G7 — узкие проверки
CHECK: python3 -m py_compile models_v2/gl3v/t4/c1_*.py; python3 -W ignore -m pytest tests/test_gl3v_t4_c1_*.py -q
EXPECT: красных нет, кроме названных в G2
EVIDENCE: компиляция ок; 87 passed, 2 failed (оба из G2); файлы ≤ 200 строк (max c1_m10 189)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
