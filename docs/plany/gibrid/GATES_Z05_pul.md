# GATES — Z05 лист П (К02 — пул), kodir, 08.12.2026

Файлы во владении: `models_v2/gl3v/gibrid/krug2_pul.py`, `pravila_p.py`, `krug2_pul_tabl.py`, `krug2_pul_otchet.py`, `tests/gl3v_gibrid/test_krug2_pul.py`, `docs/plany/gibrid/krug_2/pul/`, `data/regen/gl3v_gibrid/krug_2/pul/`, этот файл.
Уточнение при закрытии: команда G4 заменена на готовую `--otchet` (в первой редакции было `--otchet-chek`); добавлены модули `krug2_pul_tabl.py`, `krug2_pul_otchet.py` (таблицы и сверка отчёта) — требование то же.

## G1 — тесты листа прошли, мутации ловятся
CHECK: python3 -m pytest tests/gl3v_gibrid/test_krug2_pul.py -q
EXPECT: все тесты passed (в том числе утечка: синтетика и настоящие ряды, две даты; мутации: tp > d в окне, окно W не применяется, P4 берёт худших, максимум вместо минимума QLIKE, мета берёт argmax)
EVIDENCE: «26 passed in 24.90s» (rc 0). Мутации на правке исходника (по одной, затем возврат): meta argmax → падает test_meta_nezavisimyj_argmin…; +3 строки tp > d в окне → падают 3 теста утечки; P4 срез [-k:] → падает test_P4_k_luchshih….

## G2 — `--check` rc 0; М17 основы A2 и трёх базовых компонент равны числам круга 1
CHECK: python3 -m models_v2.gl3v.gibrid.krug2_pul --check; echo rc=$?
EXPECT: «ИТОГ: ВСЁ СОВПАЛО», rc=0; строки «основа и базовые компоненты против круга 1: макс. |Δ| …» ≤ 1e-9; утечка на настоящих рядах: 0
EVIDENCE: check_rc=0; «основа и базовые компоненты против круга 1: макс. |Δ| М17 = 1.11e-16»; «утечка … веса 0.0e+00, прогнозы 0.0e+00, выбор меты 0»; «ИТОГ: ВСЁ СОВПАЛО»; все 9 CSV «совпал».

## G3 — все варианты карточки × 3 горизонта × 3 периода в REZ.csv
CHECK: python3 -c "import pandas as pd; r=pd.read_csv('docs/plany/gibrid/krug_2/pul/REZ.csv'); print(len(r), r.groupby(['h','period']).size().unique(), sorted(r.pravilo.unique()))"
EXPECT: 81 строка; в каждой паре (h, period) по 9 правил: A2, P1, P2_W504_ur, P2_W504_log, P2_Wexp_ur, P2_Wexp_log, P4_k3, P4_k5, P_meta
EVIDENCE: «81 [9] ['A2', 'P1', 'P2_W504_log', 'P2_W504_ur', 'P2_Wexp_log', 'P2_Wexp_ur', 'P4_k3', 'P4_k5', 'P_meta']»

## G4 — отчёт, все числа из таблиц прогона; дополнительные таблицы на месте
CHECK: ls docs/plany/gibrid/krug_2/pul/ data/regen/gl3v_gibrid/krug_2/pul/ ; python3 -m models_v2.gl3v.gibrid.krug2_pul --otchet
EXPECT: REZ, ZNACH, POPYTKI_pul, OTKRYTIYA_pul, BEZ_ODNOJ, VESA, VKLAD_DATY, OTCHET.md, 6 рядов P_meta parquet; все числа с шестью знаками в OTCHET.md найдены в таблицах
EVIDENCE: ls — BEZ_ODNOJ, LUCHSHIE, OTCHET.md, OTKRYTIYA_pul, POPYTKI_pul, REZ, VESA, VKLAD_DATY, VKLAD_GOD_MES, ZNACH; parquet P_meta_{full,T2019}_h{1,5,22} (6 файлов); «числа OTCHET.md не из таблиц: нет», otchet_rc=0.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
—

## Реестр
закрыто 4 из 4; ABANDON: 0; pending: 0
