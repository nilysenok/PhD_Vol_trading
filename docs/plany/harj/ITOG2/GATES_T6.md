# GATES — блок 11, раздел Т6: возврат строгих утверждений

Тесты правит тестировщик; код пакетов не тронут. Прогон 07.12.2026, `OMP_NUM_THREADS=2`.

## G1 — xfail снят, тест проходит
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_paket_versii.py`
EXPECT: все прошли, xfail нет
EVIDENCE: в составе части «paket + kandidat_paket»: 47 passed.

## G2 — пример d_t в README, шапки git и sha кода, `ctl`, независимость `--check` от пути
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_paket_shirina.py tests/test_gl3v_harj_gl3_vyhody.py tests/test_gl3v_harj_itog2_put.py`
EXPECT: все прошли
EVIDENCE: itog2 + gl3: 157 passed; itog2_put: 5 passed вместе с двумя файлами перебора (120 с).

## G3 — среднее девяти годовых: базовая и K11.Jl15 с мутантом
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_centr_bez_vybora.py`
EXPECT: все прошли
EVIDENCE: часть «centr + pril + okno»: 301 passed.

## G4 — перебор «лишний байт» для K11.Jl15 возвращён
CHECK: `python3 -m pytest -q tests/test_gl3v_harj_paket_k11_bajt_2026.py tests/test_gl3v_harj_paket_k11_bajt_pakety.py`
EXPECT: все прошли
EVIDENCE: 2 passed (30 с и 45 с); вынесены в отдельные файлы ради лимита хука 60 с на файл.

## G5 — число утверждений не меньше
CHECK: сравнение числа `assert`/`pytest.raises` с `git show 027964b2c:<файл>`
EXPECT: нигде не меньше
EVIDENCE: vyhody 40→55, itog2_check 9→13, itog2_ryady 16→30, itog2_sravn 29→31, kandidat_paket 21→25, paket_shirina 25→38, paket_versii 27→32, centr_bez_vybora 38→40.

## Оговорка
Хук остановки гоняет все затронутые файлы подряд за 300 с; суммарно им нужно больше — вердикт по частям выше.
