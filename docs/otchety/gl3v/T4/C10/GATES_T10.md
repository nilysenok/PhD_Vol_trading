# GATES_T10 — лист Р7-T10 (тестировщик, пробелы тестов гибрида C10; 30.11.2026)

Рабочая копия — `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v`, ветка `gl3-v`. Файл листа: `tests/test_gl3v_t4c10_gaps.py` (код `models_v2/` не менялся). Мутанты — копии модуля с заменой одной строки (как в `VERIFY_C10/v10_mut.py`), не в основном дереве. Не коммитить.

G1 — W2 (пул «закрыто + 7 дней»): тест проходит на коде и падает на мутанте.
CHECK: python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_t4c10_gaps.py -k w2
EXPECT: 2 passed
EVIDENCE: 2 passed (число пар пула 2076 против 2096 у мутанта; подмена целей пар t⁺ ≥ 1.1.2018 меняет ряд 2018 у мутанта на 3.0e-3, у кода — 0 побитно)

G2 — W3 («1 из 3»): синтетика чистого шума (signal 0, seed 4, 3 бумаги), где точка с одним выигранным блоком обязана остаться g ≡ 0; плюс проверка передачи `rule_k = 2`.
CHECK: python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_t4c10_gaps.py -k w3
EXPECT: 3 passed
EVIDENCE: 3 passed (мутант даёт λ = 10 в 2017 и 2018 при won = 1; на реальных данных h1 ряд не меняет — по VERIFY_C10 — поэтому нужна синтетика)

G3 — W6 (итог на T последнего блока): ряд года = независимая подгонка на всём пуле (LIN 2017–2020, GBM 2019).
CHECK: python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_t4c10_gaps.py -k w6
EXPECT: 2 passed
EVIDENCE: 2 passed (макс. расхождение мутанта 0.119 против допуска 1e-9; у кода ≤ 4e-12)

G4 — L1 (HG на офсете K) и S1 (F1 = 0,6/0,4).
CHECK: python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_t4c10_gaps.py -k "l1 or s1"
EXPECT: 4 passed
EVIDENCE: 4 passed

G5 — все тесты C10 зелёные; потоки 1 и 2.
CHECK: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_t4c10_*.py
EXPECT: passed, 0 failed
EVIDENCE: 86 passed in 41.35s (75 прежних + 11 новых); gaps отдельно: 11 passed при OMP 1 и 2

G6 — изоляция: подмены не утекают, боевые каталоги и реестр не пишутся.
CHECK: git status --short -- models_v2 docs/otchety/gl3v/REESTR.csv data/regen/gl3v
EXPECT: нет изменений от листа
EVIDENCE: лист пишет только `tests/test_gl3v_t4c10_gaps.py` и этот файл; мутанты — в `tmp_path`, `sys.modules` не затрагивается; ручная проверка

Закрыто 6 из 6.
