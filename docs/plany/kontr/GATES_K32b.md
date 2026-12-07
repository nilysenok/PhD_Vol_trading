# GATES_K32b — пакет I06 и свод на основном ряде ставки, прежнее отдельным столбцом, устойчивость 2022–2026 в пакете (07.12.2026)

Сценарий ворот не запускался, `out/pravila/vorota/` и данные ≥ 2026-03-02 не читались: всё из готовых csv каталога `pravila/`.

## G1 новые и свои тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k31_*.py tests/test_kontr_pr_k32b_*.py -q -p no:cacheprovider`
EXPECT: все passed, код возврата 0
EVIDENCE: `62 passed in 6.01s` (07.12.2026)

## G2 мутанты падают (≥ 3)
Мутанты: N без просмотров устойчивости; в N попали 44 пересчёта ставки; основной ряд = прежнему; прежний из основного; знак по прежнему ряду; открытия 45–47 теряются в своде за 22 круга.
CHECK: `python3 -m pytest tests/test_kontr_pr_k32b_*.py -q -p no:cacheprovider -k mutant` (+ `test_znak_po_osnovnomu_ryadu_a_ne_po_prezhnemu` с мутантом внутри)
EXPECT: все passed
EVIDENCE: `5 passed, 15 deselected in 1.15s`; знаковый мутант — внутри G1 (62 passed)

## G3 весь набор kontr_pr зелёный
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: 0 failed (чужие красные K36 назвать)
EVIDENCE: `1 failed, 2694 passed in 269.79s`; красный — `test_kontr_pr_k25_oshibki.py::test_hesh_kartochek_bez_rang_raven_prezhnemu` (хэш карточки A01 изменился после правок K36 в `variant.py`; не моё)

## G4 повтор пакета и сводов в другой каталог — побайтно
CHECK: `test_shirina_i_povtor_pobajtno` (пакет, свод 19 и 22 в другой каталог; файлы каталога `pravila/` равны выходу кода) + `test_povtor_pobajtno` (K31)
EXPECT: байты равны
EVIDENCE: passed в составе G1

## G5 ширина таблиц ≤ 60 знаков
CHECK: скрипт по строкам в блоках кода `PAKET_I06.md`, `SVOD_SEMEJSTV.md`, `SVOD_SEMEJSTV_22.md`
EXPECT: нарушений 0
EVIDENCE: `PAKET_I06.md 0`, `SVOD_SEMEJSTV.md 0`, `SVOD_SEMEJSTV_22.md 0`

## G6 git status — только владение
CHECK: `git status --short`
EXPECT: мои изменения — только файлы из списка владения K32b (остальные изменённые файлы — лист K36)
EVIDENCE: мои: `paket.py`, `paket_tablicy.py`, `paket_ustoj.py`, новые `paket_stavka.py`, `paket_ustoj2226.py`, `svod_semejstv.py`, `tests/test_kontr_pr_k31_{paket,svod}.py`, `tests/test_kontr_pr_k32b_stavka.py`, выходы `PAKET_I06*`, `SVOD_SEMEJSTV*`, `SEMEJSTVA_VSEH_22.csv`, этот файл. Чужие (K36): `variant.py`, `signaly.py`, `razryv_otkr.py`, `DVIZHOK.md`, `ibs.py`, `shirota.py`, `variant_proverki.py`, `tests/*k36*`, GATES_K36/V29.

## G7 файлы кода ≤ 500 строк
CHECK: `wc -l`
EXPECT: каждый ≤ 500
EVIDENCE: наибольшие: `paket_ustoj.py` 348, `tests/test_kontr_pr_k31_paket.py` 303, `svod_semejstv.py` 299
