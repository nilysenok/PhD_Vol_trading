# GATES — лист Р4-T2019 (тест 2019 по исторической процедуре, 28.11.2026)

Гейты написаны до первой правки кода. `EVIDENCE` — вывод команд, выполненных 28.11.2026 (12:0x по часам Мака).

## G1. Спецификация до счёта
CHECK: `ls docs/otchety/gl3v/TAB/T2019/T2019_SPEC.md`; строки `reg,T2019.*` в `REESTR.csv` позже файла спецификации; `params_sha` = sha256(спецификация + `FIX_h{1,5,22}.json`).
EXPECT: файл есть; регистрация после него.
EVIDENCE: спецификация записана до кода расчёта и до `--register`; `grep -c "^reg,T2019" docs/otchety/gl3v/REESTR.csv` → 24. Спецификация дополнена пунктом о HAR-C/КЛ/файле full до регистрации (после неё не правилась). ЗАКРЫТ.

## G2. Регистрация до счёта
CHECK: `python3 -W ignore -m models_v2.gl3v.t2019 --register` (до `--write`); тест `test_write_refuses_without_registration`, `test_register_idempotent_and_before_compute`.
EXPECT: все пары (id, h) таблицы зарегистрированы; `--write` без регистрации отказывает до записи.
EVIDENCE: «зарегистрировано новых пар: 24», повтор → 0; оба теста прошли (27 passed). ЗАКРЫТ. Оговорка: после регистрации правился только генератор таблицы (`render.py`); расчёт (`calc.py`, `spec.py`, `run.py`) не менялся — `code_sha` регистрации относится к коду на момент регистрации.

## G3. Граница обучения и оценки (мутанты листа)
CHECK: `python3 -W ignore -m pytest tests/test_gl3v_t2019_bound.py -q`
EXPECT: тесты падают на трёх подложенных ошибках — пара с t⁺ в 2019 в обучении; блок ранней остановки с датой в 2019; оценка не на 2019 — и проходят на честной границе обоих режимов wf на реальных парах h = 1, 5, 22.
EVIDENCE: 12 passed (6 честных + 3 мутанта + пустой вход + повтор HAR-J со сдвигом 1e-9). Мутанты: `test_mutation_pair_with_tplus_in_2019_in_training_is_caught`, `test_mutation_early_stopping_block_from_2019_is_caught`, `test_mutation_estimation_not_on_2019_is_caught`. ЗАКРЫТ.

## G4. Ряды — по манифестам FIX, без подбора
CHECK: `python3 -W ignore -m models_v2.gl3v.t2019 --check` (М17 full пересчёта = число манифеста, допуск 1,5e-4; `calc.check_manifest`).
EXPECT: все версии сошлись; расхождение — отказ с именем версии.
EVIDENCE: «T2019 --check: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ», rc 0. Пойманы два расхождения манифеста и применены без подбора: (а) LightGBM h = 22 манифеста указывает файл dev `T3c3.F3.h22.s0` (М17 0,5265 против 0,9280) — берётся одноимённый full; (б) US.L4 + КЛ1 (h = 5): калиброванного файла нет — множитель `kal.pit` по закрытым парам. ЗАКРЫТ.

## G5. Повторный расчёт HAR-J FINAL на шаге 2019
CHECK: `python3 -W ignore -m models_v2.gl3v.common.zapusk start --task T2019-rerun … -- python3 -W ignore -m models_v2.gl3v.t2019 --rerun`
EXPECT: ln ŷ шага 2019 движком T1 (scope dev) побитно равен записанному `T1-FULL-FINAL` для h = 1, 5, 22.
EVIDENCE: `T2019_RERUN.csv`: h = 1, 5, 22 — 4 284 строки, max|Δ| = 0, побитно True. ЗАКРЫТ. Для XGBoost, LightGBM, LSTM, GRU, GJR повтор шага 2019 не делался (↺ отступление, см. спецификацию, разд. 3).

## G6. Таблица
CHECK: `--write` (через `zapusk`: T2019-write2 ok, T2019-write3), затем `--check`; файлы `T2019.csv`, `T2019.md`.
EXPECT: 6 моделей × 3 h (гибрид — «будет после цикла 4»); n; обе агрегации; рядом табл. 3.5; оговорка (58) в шапке.
EVIDENCE: `--check` rc 0; `T2019.md` содержит обе таблицы, число наблюдений (4 284 × 17 бумаг), историческую колонку и оговорку. Попытка T2019-write (fail: ошибка генератора на строке гибрида, до первой записи) — в `ZAPUSKI.csv`, исправлено. ЗАКРЫТ.

## G7. Сверка с печатными рядами
CHECK: `pytest tests/test_gl3v_t2019_calc.py::test_printed_series_reproduce_dissertation_numbers`
EXPECT: пул печатных рядов теста 2019 = числа табл. 3.5 до 6e-4.
EVIDENCE: passed. ЗАКРЫТ.

## G8. Чистота
CHECK: `git status --short` по своим путям; sha `REESTR.csv` до и после тестов (autouse-сторож `_real_registry_guard`).
EXPECT: новых файлов вне владения нет; тесты не пишут в боевой реестр.
EVIDENCE: untracked только `models_v2/gl3v/t2019/`, `tests/test_gl3v_t2019_*.py`, `docs/otchety/gl3v/TAB/T2019/` (+ `data/regen/gl3v/T2019/`, вне git); сторож зелёный. Реестр: 24 строки `reg` (регистрация листа, не тестов). ЗАКРЫТ.

Закрыто 8 из 8.
