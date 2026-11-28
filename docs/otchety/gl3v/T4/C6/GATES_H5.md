# GATES_H5 — лист Р5-C6H5: код ступеней RB, RBlin, AG гибрида C6 (h = 5), kodir, 28.11.2026

Без регистрации и счёта (83): QLIKE кандидатов не считается. Карточка — `C6_CARD_h5.md`. Владение — `models_v2/gl3v/t4c6/h5_*.py`, `tests/test_gl3v_t4c6_h5_*.py`, этот файл и `G_h5.md`.

## G1 — расчёты Г для h5 (Р-Г4, Р-Г6, определение цели для AG) записаны в `G_h5.md`
CHECK: grep -c "^## \(Р-Г4\|Р-Г6\|AG: цель\)" docs/otchety/gl3v/T4/C6/G_h5.md
EXPECT: 3
EVIDENCE: 3 (rc 0); числа из `python3 -W ignore -m models_v2.gl3v.t4c6.h5_g`: M17 dev B0 = 0,3708, S1 побитно 21 454 из 21 454

## G2 — семь признаков RB: PIT (окна кончаются днём d), пропуск рынка (< 12 из 17) даёт NaN без заполнения (мутанты 1, 2)
CHECK: python3 -m pytest -q tests/test_gl3v_t4c6_h5_feat.py
EXPECT: все тесты зелёные
EVIDENCE: 8 passed

## G3 — RB и RBlin: известный ответ на синтетике; вложение (нет поправки → ln F = ln F⁰ побитно); оператор S (мутант 8)
CHECK: python3 -m pytest -q tests/test_gl3v_t4c6_h5_rb.py
EXPECT: все тесты зелёные
EVIDENCE: 8 passed

## G4 — PIT обучения (закрытые пары t⁺ < начала месяца; мутанты 3, 4), init_score = ln F⁰ (5), без ранней остановки (6), одинаковый набор признаков RB и RBlin (7)
CHECK: python3 -m pytest -q tests/test_gl3v_t4c6_h5_pit.py
EXPECT: все тесты зелёные
EVIDENCE: 11 passed (мутант 7 — в `test_gl3v_t4c6_h5_rb.py`, входит в G3)

## G5 — AG: известный ответ рекурсии, шаги = 5, окна без наблюдённых RV дней d+1…d+4, импульс D1 дня d, PIT m_it и m₀, β = 0 ≡ B0 побитно, AG0 без импульса (мутанты 9–12)
CHECK: python3 -m pytest -q tests/test_gl3v_t4c6_h5_ag.py
EXPECT: все тесты зелёные
EVIDENCE: 10 passed

## G6 — контроли: плацебо со сдвигом 252 без переноса (13), к2 блоками по 22; контроль разрушает механизм на синтетике (класс № 218 (е))
CHECK: python3 -m pytest -q tests/test_gl3v_t4c6_h5_ctrl.py
EXPECT: все тесты зелёные
EVIDENCE: 7 passed

## G7 — S1 h1 (пересчёт коэффициентов по шагам) воспроизводит ряд `T1s.S1.KL0.dev.h1` побитно (условие AG, карточка разд. 2)
CHECK: python3 -m pytest -q tests/test_gl3v_t4c6_h5_s1.py
EXPECT: все тесты зелёные (реальный тест — на dev, без ≥ 2022)
EVIDENCE: 2 passed

## G8 — размеры и синтаксис: файлы ≤ 300 строк, функции ≤ 40
CHECK: wc -l models_v2/gl3v/t4c6/h5_*.py ; python3 -m py_compile models_v2/gl3v/t4c6/h5_*.py
EXPECT: каждый файл ≤ 300 строк; rc 0
EVIDENCE: максимум 112 строк (h5_g.py), всего 8 файлов; py_compile rc 0; функции ≤ 40 строк (самая длинная `ag_path`/`walk_rb` ~ 25)

## G9 — запрещённые данные не открывались (≥ 2026-03-02, test_locked, data/fwd*, data/dre_fwd, .env); только dev (t⁺ ≤ 2021-12-31)
CHECK: РУЧНОЙ — загрузчики режут dev и бросают при t⁺ > 2021-12-31 (тест `test_dev_guard_load_h5_and_impulse`); grep qlike в h5_* — только оценщики γ/β/бустинга и диагностика базы B0 в `h5_g.py`
EXPECT: тест зелёный; QLIKE кандидатов нигде не считается
EVIDENCE: тест зелёный (в 11 passed G4); читались `T4C4H5.unit_h5_O.pkl` (dev, t⁺ max 2021-12-30), `T4C4K.full_h1.parquet` (только столбцы date, ticker, tp, f_F, f_L и строки tp ≤ 2021-12-31 после фильтра — файл содержит full, фильтр сразу после чтения), `T1s.S1.KL0.dev.h1.parquet`, панель `common/data.load("dev")`; QLIKE посчитан только у B0 (М17 dev 0,3708)

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0. Мутанты карточки разд. 5, относящиеся к коду этого листа: 1–13 — покрыты (13 из 15); 14 (правило «проще» — решение отчёта) и 15 (K1) — не в этом листе.
