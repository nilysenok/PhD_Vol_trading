# RG — гейты листов K4/K5 (оценка: `drg_eval_t.py`, `drg_eval.py`, `drg_doc.py`) — 22.11.2026, до кода

Автор — кодер; тесты пишет другой агент (T3). Реальных рядов RG и регистрации нет: проверка — синтетика и временная копия корня в scratchpad (`rge/`); боевые CHECKPOINT / ALL_TRIALS / выходы RG не создаются и не меняются. EVIDENCE — после запуска.

| № | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | `main_rows`: 8 строк R1–R8, знак Δ = Q_h − Q_b (минус — h лучше), направление «h лучше b», verdict/confirmed_* функции `row` не выводятся | `scratchpad/rge/smoke_t.py` (известный ответ на 5 датах + сверка с `w15_eval.row`) | rc 0, строки совпадают закрыт: `scratchpad/rge/smoke_io.py` на копии корня с подставными рядами — 8 строк; R2 Δ = −1,2571 % = вклад группы «верх» DX_T4 (сверка 12 знач. цифр в `compute`) |
| G2 | Холм 8 (`p_holm8`, m = 8) и N программы (`p_N = min(1, N·p)`, N из ключа) — два столбца с подписями семейств; N ≠ числу строк | то же | rc 0 закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |
| G3 | словарь вердиктов R1 (4 исхода, 3 уровня α), каждый заканчивается фразой о просмотре; «подтвержд» нигде нет | то же + `drg_doc.check` | rc 0 закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |
| G4 | `bound_rows`: A_K2, A_K3, A_min, интервалы A*_b, L_min, L^N_min, статусы 3/4/5, A^sw_b = 100·(Q_DRe − Q_RGe)/Q_b прямо из потерь; те же на 2197 датах | то же | rc 0 закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |
| G5 | `regime`: клетки «режим × знак DRe», тождества Σ клеток = Δ % и = Q ряда (1e-12), вне «верх» c_RGe = 0, в «верх» c_RGe = c_DRe | то же (+ выброшенная дата ломает тождество) | rc 0 закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |
| G6 | `years`: Σ c_p = Δ (1e-10), 24.02.2022, без 24.02.2022, без 22 и 110 лучших, интервалы R1/R2 | то же | rc 0 закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |
| G7 | `drg_doc.report` только из таблиц; сканер запретов; сканер чисел, вписанных в генератор: 0 | `python3 -W ignore -m models_v2.s18.drg_doc` (самопроверка без аргументов) | OK закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |
| G8 | `load`: отказ без `S.RG.registered`, при n ≠ n_base + rows, ids ≠ RG-e/r/s, sha рядов ≠ `S.RG.eval`, d / t⁺ / rv ≠ rck, F ≤ 0; N не из `S.W15.DR.registered` | `scratchpad/rge/smoke_io.py` на копии корня | все отказы до записи закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |
| G9 | `--write` на копии: ключ `S.RG.eval` пишется раньше таблиц, атомарно, остальные ключи побитно, ALL_TRIALS побитно; повторная запись — без изменений; иной файл — отказ до записи | то же | OK закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |
| G10 | `--check`: rc 0 и ничего не меняет (снимок CHECKPOINT, ALL_TRIALS, выходов до/после); подмена числа в CSV или отчёте → rc 1 | то же | OK / rc 1 на подмене закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |
| G11 | файлы ≤ 500 строк; `py_compile`; CLI под `if __name__ == "__main__"` | `wc -l`, `python3 -m py_compile` | ≤ 500, rc 0 закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |
| G12 | боевые `CHECKPOINT.json`, `ALL_TRIALS.csv`, `RG/RG_*.csv`, `RG_REPORT.md`, `data/.../RG/` не созданы и не изменены | `git status --short` по путям, `shasum` до/после | без изменений закрыт — вывод `smoke_io.py`/`py_compile`/`wc` 22.11, см. отчёт агента |

D1 (22.11, автор): `drg_doc.check` — `q` строится по строкам `item == "qlike"`. CHECK `python3 -m pytest -q -p no:cacheprovider tests/test_s18_drg_doc.py tests/test_s18_drg_eval_*.py` → 108 passed, 1 XPASS(strict) (тест D1, xfail снимет тестировщик); боевые выходы не создавались.
