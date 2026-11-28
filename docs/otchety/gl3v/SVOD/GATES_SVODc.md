# GATES_SVODc: числа клеток SVOD.md из одного источника

G1. Источник каждого из двух чисел назван.
CHECK: чтение `svod/hyb.py`, `svod/data.py`, `svod/ext.py`
EXPECT: гибрид h=1 — `C2H1_FULL.md` (hyb.py `MD1`, `overrides`), XGBoost h=1 — `KAL_OSN.csv` ряда `T2-C3-ENS.full` (`data.py` `CURRENT_H`, `ext.cal_cell`)
EVIDENCE: закрыт (см. отчёт)

G2. Таблица «клетка | svod | источник | Δ».
CHECK: `scratchpad/svodc/cmp.py` до и после правки
EXPECT: до: четыре клетки с |Δ| > 0,0005 (XGBoost h=1, XGBoost h=5, LightGBM h=5, гибрид h=1); после: ни одной
EVIDENCE: закрыт (после правки максимум |Δ| 0,0004 — округление до трёх знаков)

G3. Клетки моделей — из FIX, гибрид h=1 — из `C4_FULL.md`.
CHECK: `pytest -q tests/test_gl3v_svod_src.py`
EXPECT: зелёные
EVIDENCE: 5 passed

G4. Мутанты «число клетки не из FIX», «гибрид h1 не из цикла 4», «подменена цифра» падают (ловит `problems`).
CHECK: `tests/test_gl3v_svod_src.py::test_mutation_*`
EXPECT: пойманы
EVIDENCE: 3 мутанта пойманы

G5. `svod.build --write`, `--check`, `--check-known`.
EXPECT: rc 0
EVIDENCE: сверка ок; известный ответ ок, мутантов 26 из 26

G6. `cov.build --write`, `--check`; `pres.build --check`.
EXPECT: rc 0
EVIDENCE: сверка ок; OK

G7. `pytest -q tests/test_gl3v_svod_*.py tests/test_gl3v_cov_*.py tests/test_gl3v_pres_*.py`.
EXPECT: зелёные
EVIDENCE: 160 passed (тесты, закрепляющие старые числа, не правились; два формата пришлось сохранить: клетка «С калибровкой» оканчивается на «≤ цели», подпись источника — перед числом)
