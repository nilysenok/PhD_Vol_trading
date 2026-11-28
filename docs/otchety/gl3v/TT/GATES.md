# GATES Р4-TT (28.11)

Владение: только тесты из перечня + `tests/test_gl3v_t2019_hyb_pit_strong.py`. Исходно красных 9 (прогон 28.11, 335 с).
Итог: G1–G8 закрыты 28.11. Общий прогон перечня — 301 passed за 327 с (CHECK из G8). Мутанты G7 — scratchpad `test_mut_tt.py`, 7 passed.

G1 final_rows[22]: резерв h22 = LightGBM (67), ожидание из `C4_CARD.md` (буква B0), не HAR-J FINAL
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_stat_final_rows.py
EXPECT: зелёный; мутант с подписью «HAR-J FINAL» красный
EVIDENCE: 9 passed; мутант m1 пойман

G2 stat_gen: резерв h22 = LightGBM в `DM_TEKUSHCHIE.csv`
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_stat_gen.py
EXPECT: зелёный
EVIDENCE: зелёный в общем прогоне

G3 svod_povtor: резерв h22; S из FIX (68), не вписано руками
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_svod_povtor.py
EXPECT: зелёный
EVIDENCE: 9 passed

G4 cov_cells (две функции), cov_status (69), cov_matrix
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_cov_cells.py tests/test_gl3v_cov_status.py tests/test_gl3v_cov_matrix.py
EXPECT: зелёный
EVIDENCE: 13 + 9 + 9 passed; мутанты m2–m5 пойманы

G5 t2tab_flow: рекомендованная версия XGBoost h5 из снимка вместо роли simple
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t2tab_flow.py
EXPECT: зелёный
EVIDENCE: 18 passed; проверка m7: роли simple в снимке нет

G6 новый тест PIT гибрида 2019 со случайным множителем + контроль чувствительности
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t2019_hyb_pit_strong.py
EXPECT: зелёный; мутант «закрыто + 1» красный
EVIDENCE: 4 passed; замер: константа ×3 на закрытых — 1,8e-9, случайный множитель — 7,0e-4; мутант m6 пойман

G7 мутанты: старое ожидание -> красный (G1–G5)
EVIDENCE: 7 passed в scratchpad/test_mut_tt.py

G8 общий прогон перечня
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_stat_*.py tests/test_gl3v_svod_*.py tests/test_gl3v_cov_*.py tests/test_gl3v_t2tab*.py tests/test_gl3v_t2019_*.py
EXPECT: все зелёные
EVIDENCE: 301 passed in 327.12s (stat — в конце, при работающем Р4-STATKL на момент прогона)
