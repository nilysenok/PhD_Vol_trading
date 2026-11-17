# W10-Y — гейты тестировщика (Ж-289 п. 6)

Тестировщик команды Y. Начало работы 17.11.2026 12:29:34 MSK по `date`; этот файл записан до первого запуска тестов (первый запуск — 12:34:29 по `date`); evidence дописан 12:44 (по `date`). Формат `"v": "wy-gates-test-1"`. Автор код не правил; тестировщик код команды не меняет. Реальная RV не используется (кадр `wy_walk.syn_frame`, rv = NaN; RV_syn = F_A·e^ε); QLIKE реальной RV не считается.

Seeds тестировщика (объявлены до запуска; вне `W10/Y/SEEDS.md`, вне 58000…58999): 71701 нуль, 71702 П1, 71703 П2, 71704 PIT, 71705 линейный, 71710…71719 малые нулевые прогоны условий, 71720…71722 миры условий и случайные входы базиса, 71730…71734 замок.
Подмены — копии исходников в `tmp_path` и monkeypatch; `W10/Y/ADMIT.*`, `data/regen/harj_struct/W10/`, CHECKPOINT, ALL_TRIALS не создаются и не правятся (проверено `ls` после прогона: ADMIT.* нет, каталога выходов нет); боевые `--admit` / `--run` не вызываются.
Файлы: `test_s18_wy_ver.py` (общее, независимая сборка месяца `ref_month`), `_basis.py`, `_known.py`, `_nest.py`, `_pit.py` (PIT, отказы `run`, `--check`), `_mut.py` (мутанты `wy_model` / `wy_walk`), `_syn.py` (миры), `_chkver.py` + `_chk_mut.py` (`wy_chk`).
Запуск: `python3 -W ignore -m pytest tests/test_s18_wy_*.py -q`.

| гейт | что | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| T1 | базис = независимая формула (scipy `CubicSpline` natural + свои усечённые степени); линейность вне; C²; 2 ст. св. (span{1,x,N}); ортогонализация; вырожденные входы | `pytest tests/test_s18_wy_basis.py tests/test_s18_wy_known.py -q` | passed | 12:43:34 в общем прогоне: passed |
| T2 | PIT: узлы / границы / sd / ортогонализация / λ_N только по T; мутанты ловятся на `wy_walk.walk` | `pytest tests/test_s18_wy_pit.py tests/test_s18_wy_mut.py -q` | passed | 12:43:34: passed (TY-m01, m02, m03, m04, m05, m06, m24, m26 пойманы) |
| T3 | edf Y1 = edf U1 (своя формула, шляпная матрица); λ_N не зависит от RV и F_A | `pytest … -k "edf or lamn"` | passed | passed |
| T4 | mean_T A = 1; k_T не применён; обрезка [min_T h, max_T h] | `pytest … -k level` | passed | passed (TY-m08…m12 пойманы) |
| T5 | вложения: пустой пул, h ≡ const, λ_N → ∞, y1q = W9-U1n побитно, Y1l = u1l (b̂ побитно) + независимая нормировка, Y1e | `pytest tests/test_s18_wy_nest.py -q` | passed | passed |
| T6 | F > 0 и конечен | `pytest … -k finite` | passed | passed (честный; мутант без проверки в `run` — TY-m40 пойман) |
| T7 | `wy_chk`: замок до расчёта, отказ повтора, B8 / B8w по каждому ряду, A-P1 / A-P2 по CARD разд. 8, обнуление — провал | `pytest tests/test_s18_wy_chkver.py tests/test_s18_wy_chk_mut.py -q` | passed | passed (TY-c01…c21 пойманы) |
| T8 | `wy_walk.run`: реестр до расчёта, отказ при файле, d / t_plus / rv = rck, конечность F; `--check` читает | `pytest … -k "run or check"` | passed | passed (TY-m37…m44 пойманы) |
| T9 | каждая мутация роняет хотя бы один тест | `pytest tests/test_s18_wy_*.py -q` | все пойманы | 12:43:34, rc 0: 139 passed, 2 xfailed (51,98 с); мутантов 71: проход / модель 27, базис 9, run / check 8, миры 6, `wy_chk` 21 |

xfail(strict): 2 слепых места собственных проверок `--pre` автора (не дефекты кода) — `test_own_pre_edf_sees_wrong_edf_formula`, `test_own_pre_level_sees_kT_applied_in_walk` (см. отчёт).
Не покрыто (честно): ветка `wy_walk.check()` с записанными рядами (ряды не записаны); мутанты не подкладывались на условие `q < F_A` в `wy_chk` (следует из доли ≥ 0,40 — эквивалентно), на `EPS_SD` в `wy_model.basis` (вырожденность ловится и правилом узлов), на A-F в мирах П1 / П2 / линейном `wy_chk._world`.
