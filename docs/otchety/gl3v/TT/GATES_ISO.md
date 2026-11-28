# GATES Р4-TT-ISO (28.11)

Владение: `tests/test_gl3v_t4c3_scale.py`, новый `tests/test_gl3v_iso_t4c4_after_t4c3_scale.py`. Код модулей не правится.

Виновник (бисекция, 28.11): `tests/test_gl3v_t4c3_scale.py:96`, `_read` присваивает `mod.role_files = lambda ...` реальному модулю `t4c3.frame` без восстановления (класс № 43/52/110).

G1 виновник не оставляет подмену
CHECK: python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_t4c3_scale.py tests/test_gl3v_t4c4_frame.py
EXPECT: зелёный (до правки 6 failed)
EVIDENCE: pending

G2 сторож изоляции ловит мутанта «подмена без восстановления»
CHECK: python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_iso_t4c4_after_t4c3_scale.py
EXPECT: зелёный
EVIDENCE: pending

G3 общий прогон без 9 падений t4c4
CHECK: python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_*.py
EXPECT: красный не более одного (`test_gl3v_pres_check.py::test_changed_value_in_input_is_caught_in_slide`)
EVIDENCE: pending
