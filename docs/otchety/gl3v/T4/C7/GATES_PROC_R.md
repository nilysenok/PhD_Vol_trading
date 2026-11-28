# GATES — Р5-RPORT: общий модуль процедуры R (`models_v2/gl3v/common/proc_r.py`, `proc_r_loss.py`), 28.11.2026

Команды — из корня репозитория, `python3 -m pytest <файл> -q -W ignore`.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | известный ответ: истинная поправка восстанавливается (fit, walk) | `tests/test_gl3v_proc_r_known.py` | passed | 12 passed (28.11) |
| G2 | нулевая поправка → θ = 0, ln F = ln F⁰ побитно; пул < min_pool → ядро побитно | `…known.py::test_null_*`, `test_inactive_*` | passed | в G1 |
| G3 | PIT: порча y (t⁺ > D) и X (d ≥ E) не меняет прогноз до E | `tests/test_gl3v_proc_r_pit.py::test_pit_*` | passed | 13 passed (28.11) |
| G4 | мутанты пойманы: «закрыто + 1», T_b ∋ V_b, θ = 0 вне сетки, «1 из 3», стандартизация по всей выборке (×2: PIT), обрезка не по T (×3), оператор S по T∪R | `…pit.py::test_mutant_*` | passed (мутант падает) | 8 тестов-мутантов passed |
| G5 | сверка с кодом S (ρ_κ, c/m, QLIKE, decide, blocks, потеря и градиент, минимум) | `tests/test_gl3v_proc_r_sber.py` | passed | 3 passed |
| G6 | файлы ≤ 300 строк | `wc -l models_v2/gl3v/common/proc_r*.py` | 160 и 75 | 160, 75 |

Не сделано: полный `r_walk.choose` не сверен — он обучает архитектуры A2/C-K (6 параметров, seeds), линейной формы в них нет.
