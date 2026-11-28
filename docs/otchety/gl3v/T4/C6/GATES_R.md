# GATES_R — лист Р5-T4C6R: гибрид C6, регистрация, счёт, R1, full, отчёты (kodir, автор T4, 28.11.2026)

Владение: `models_v2/gl3v/t4c6/{ladder,reg,run,rep}*.py`, `docs/otchety/gl3v/T4/C6/*`, `tests/test_gl3v_t4c6_{reg,run,rep}*.py`. Готовые ступени `t4c6/h*_*.py` не правятся.

## R1 — лестница по h; разделы «правка кодера: окончательная лестница» в трёх карточках
CHECK: python3 -m pytest -q tests/test_gl3v_t4c6_reg.py tests/test_gl3v_t4c6_rep.py
EXPECT: тесты зелёные; в каждой карточке раздел 11 (тест `test_cards_have_coder_ladder_section...`)
EVIDENCE: 49 passed (reg 17, run 14, rep 18), 28.11.2026

## R2 — регистрация: незаявленное и K1 — отказ до записи, повтор — отказ, неизвестный флаг — отказ без записи; тесты не пишут в боевой реестр
CHECK: python3 -m pytest -q tests/test_gl3v_t4c6_reg.py
EXPECT: все тесты зелёные
EVIDENCE: 17 passed; после правки разбора `-` (прочерк цепочки) `reg full 22 -` печатает «пар: 0» вместо отказа по флагу

## R3 — боевая регистрация до счёта
CHECK: python3 -W ignore -m models_v2.gl3v.t4c6.reg ; grep -c "^reg,T4C6H" docs/otchety/gl3v/REESTR.csv
EXPECT: пар 36 (h1: 11, h5: 14, h22: 11)
EVIDENCE: grep -> 36; ворота старта h1/h5/h22: ок

## R4 — счёт dev, единицы `T4C6H<h>.unit_h<h>_O.pkl`, результаты в реестр
CHECK: pytest tests/test_gl3v_t4c6_run.py tests/test_gl3v_t4c6_run_real.py ; ls data/regen/gl3v/T4 | grep T4C6
EXPECT: тесты зелёные; три единицы
EVIDENCE: run 14 passed, run_real 5 passed (28 с); единицы T4C6H1/H5/H22 есть; res-строк в реестре 24

## R5 — full только принятым
CHECK: python3 -W ignore -m models_v2.gl3v.t4c6.run full 22
EXPECT: на dev ничего не принято -> отказ NotFrozen, full-файлов и full-пар нет
EVIDENCE: отказ «на dev ничего не принято (цепочка пуста): full-пар нет, F ≡ B0»; `reg full 22 -` — пар: 0

## R6 — отчёты, 2×2, сравнение (98)
CHECK: rep --write; rep --check dev|full|cmp; pytest tests/test_gl3v_t4c6_rep.py
EXPECT: ok; тесты зелёные
EVIDENCE: --write ok; --check dev/full/cmp ok (только проверка); 18 passed. Файлы C6_DEV.md, C6_R1.csv, C6_2X2_DEV.csv, C6_FULL.md (+csv), C6_CMP.md/csv (sha FIX b60d07f272684a2d в шапке)

## R7 — `FIX_PREDLOZHENIE.md`, если принято
CHECK: ls docs/otchety/gl3v/T4/C6/FIX_PREDLOZHENIE.md
EXPECT: при принятии файл есть, иначе «принято нечего»
EVIDENCE: не создан: принято нечего (ни одна ступень не принята на h1, h5, h22); записано в шапке C6_FULL.md

## R8 — размеры и синтаксис; запретные данные
CHECK: wc -l; py_compile; grep "fwd|test_locked|.env|dre_fwd"
EXPECT: файлы ≤ 200 строк; rc 0; совпадений нет
EVIDENCE: максимум 116 строк (reg.py); compiled; grep пуст

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
