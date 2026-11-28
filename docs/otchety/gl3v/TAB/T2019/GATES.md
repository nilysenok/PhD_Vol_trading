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

Закрыто 8 из 8 (лист Р4-T2019).

---

# GATES — лист Р4-T2019b (тест 2019 по снимку FIX; 28.11.2026, волна 4e)

Расследование (до правки): `--check` красный, потому что `run.check` вызывает `spec.all_units()`, а он читает живые `FIX/FIX_h*.json`. После переиздания FIX (Р4-NI2, толкования (59), (61)) роли слились: у LightGBM h5, XGBoost h5, XGBoost h22 простая версия стала «точной = рекомендованной» (`.both`), а пар `T2019.LGB.both` h5, `T2019.XGB.both` h5/h22 в реестре не было — только прежние `.exact`/`.rec`. Закрытый этап зависит от живого входа (класс № 178/222 (б)). Новые версии рядами побитно равны прежним `.rec` (те же файлы и КЛ); прежние `.exact` (исходная полная T3-FULL / T2-FULL, КЛ4/КЛ0) — теперь «справочно».

## H1. Расследование — тест xfail strict до правки
CHECK: `python3 -W ignore -m pytest -q tests/test_gl3v_t2019_snap.py -k republish`
EXPECT: до правки `xfailed` (check по живому FIX после переиздания отказывает «не зарегистрировано»); после правки метка снята, passed.
EVIDENCE: до правки «1 xfailed in 2.59s» (strict, raises=SystemExit); после правки метка снята, `test_republish_check_independent_of_live_fix` passed. ЗАКРЫТ.

## H2. Снимок FIX с sha при `--write`, `--check` по снимку
CHECK: `python3 -W ignore -m pytest -q tests/test_gl3v_t2019_snap.py`
EXPECT: passed; `check` не читает живые манифесты (мутант: вызов `spec.all_units` в check ловится), без снимка — отказ, подмена версии в снимке ловится (sha), check ничего не пишет.
EVIDENCE: `pytest tests/test_gl3v_t2019_snap.py` — 9 passed (в сумме 36 passed с calc/render/bound). Мутанты: `test_check_never_touches_live_manifests`, `test_no_snapshot_and_tampered_snapshot_refuse`, `test_snapshot_unit_with_substituted_number_is_caught`, `test_check_writes_nothing`. ЗАКРЫТ.

## H3. Новые роли (59): регистрация до счёта, счёт, `--write`; прежние строки — справочно
CHECK: `--register` (3 новые пары); `zapusk start --task T2019b-write … -- python3 -W ignore -m models_v2.gl3v.t2019 --write`; в `T2019.csv` строки `tag=ref` для прежних `.exact`
EXPECT: «зарегистрировано новых пар: 3»; регистрация раньше записи в `ZAPUSKI.csv`; ряды новых ролей = прежних `.rec` побитно.
EVIDENCE: «зарегистрировано новых пар: 3» (REESTR.csv строки 2573–2575, 13:08:2x); запуск `T2019b-write` в `ZAPUSKI.csv`: ok, rc 0, 13:08:28–13:08:31 (позже регистрации). `test_new_roles_registered_before_compute_and_old_rows_kept_as_reference` и `test_new_roles_series_equal_old_rec_bitwise` passed. Новые числа (пул = М17): LightGBM h5 `.both` 0,3961; XGBoost h5 0,4194; XGBoost h22 0,4659 (равны прежним `.rec`); справочно: LightGBM h5 0,3685, XGBoost h5 0,3644, XGBoost h22 0,4662. ЗАКРЫТ.

## H4. `t2019 --check` rc 0
CHECK: `python3 -W ignore -m models_v2.gl3v.t2019 --check`
EXPECT: «ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ», rc 0.
EVIDENCE: «T2019 --check: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ», rc 0 (28.11, 13:1x). ЗАКРЫТ.

## H5. Чистота: тесты не пишут в боевой реестр; файлы ≤ 200 строк
CHECK: autouse-сторож sha `REESTR.csv` в `test_gl3v_t2019_snap.py`; `wc -l models_v2/gl3v/t2019/*.py`
EXPECT: сторож зелёный; максимум ≤ 200.
EVIDENCE: сторож зелёный (53 passed по `t2019_*` и `us_*`); максимум 131 строка (`calc.py`). ЗАКРЫТ. Оговорка: `code_sha` трёх новых регистраций относится к коду после правки; прежние 24 строки — к коду до неё.

Закрыто 5 из 5 (лист Р4-T2019b, часть T2019).
