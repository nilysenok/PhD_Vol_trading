# GATES — M2, круг 1 честного отбора (карточка K1), kodir, 05.12.2026

Движок: `scripts/diap/m_otbor.py` (+ `m_krug.py`, `m_krug_tablicy.py`). Сетка — `kartochki/K1.md` (не менять), описания — `kartochki/K1_varianty.json`.

## G1 — узкая сетка: 12 (S5) и 24 (S6) конфигурации
CHECK: python3 scripts/diap/m_krug.py --uzkaya
EXPECT: «S5 узкая сетка: 12 конфигураций» и «S6 узкая сетка: 24 конфигураций»
EVIDENCE: код 0; «S5 узкая сетка: 12 конфигураций», «S6 узкая сетка: 24 конфигураций» (условие на поля; тест test_m_krug_uzkaya_setka_chislo_konfiguracij — независимый перебор того же множества)

## G2 — вариант 01 = E1 из m_etalony.csv (12 показателей, допуск 1e-9)
CHECK: python3 scripts/diap/m_krug.py --sverka-e1
EXPECT: «E1: 12 показателей совпали, макс. разность ≤ 1e-9»
EVIDENCE: код 0; «E1: 12 показателей совпали, макс. разность 0.00e+00 ≤ 1e-9»

## G3 — прогон круга 1: код 0; 52 строки круга 1 в реестре (26 на стратегию), строки круга 0 прежние; повтор ничего не добавляет
CHECK: python3 scripts/diap/m_krug.py --kartochka K1 --krug 1 --processy 4; затем повторный запуск; затем сверка реестра с HEAD (скрипт g3_proverka.py: байты HEAD — префикс каждой строки круга 0)
EXPECT: код 0; krug=1: 52 строки, по 26 S5 и S6; пять строк круга 0 — прежние байты в прежних столбцах; повтор — «к счёту 0», реестр не меняется
EVIDENCE: прогон: «вариантов 52, к счёту 50 … готово за 1257 с», код 0 (вариант 01 был посчитан раньше отдельным запуском `--nomera 01`, 70 с). Повтор: «вариантов 52, к счёту 0 / готово за 1 с», код 0, md5 реестра до и после 7043dfb7a645decf45a34ba6738f6a2a, 58 строк. Сверка: «строк в HEAD: 6 сейчас: 58; заголовок и 5 строк круга 0: прежние байты в прежних столбцах, справа пустое поле — OK; круг 1: 52 S5: 26 S6: 26 уникальных хэшей: 57 из 57; G3 OK»

## G4 — четыре таблицы записаны; m_krug1_varianty.csv — 52 строки; мера пересчитана независимо
CHECK: независимая команда python3 (g4_proverka.py) пересчитывает меру из показателей таблицы и celi_chestnyj.csv
EXPECT: 52 строки; макс. разность меры ≤ 1e-6
EVIDENCE: «строк в таблице: 52 S5: 26 S6: 26; макс. разность меры (пересчёт − таблица): 8.4375e-07 (округление таблицы до 6 знаков); строк круга 1 в реестре: 52; макс. разность меры таблица − реестр: 0.0; G4 OK». Файлы: tables/m_krug1_varianty.csv, m_pary.csv, m_luchshij_po_tikeram.csv, m_granicy_ryadom.csv

## G5 — в таблицах круга нет дат после 30.12.2025
CHECK: grep -rEn "2026|05\.01\.|-01-0[5-9]" tables/m_krug1_varianty.csv tables/m_pary.csv tables/m_luchshij_po_tikeram.csv tables/m_granicy_ryadom.csv
EXPECT: пусто (код 1 grep)
EVIDENCE: вывод пуст, код grep 1 (дата переотбора 01.01.2026 из таблицы параметров убрана)

## G6 — тесты test_m_ проходят; три мутации ловятся
CHECK: python3 -m pytest tests/diap -q -k test_m_
EXPECT: passed, 0 failed; тесты мутаций «узкая сетка берёт не то условие», «разные ряды: дубликаты не убраны», «пара берёт не лучший вариант» — в составе
EVIDENCE: «94 passed, 330 deselected»; `-k mutaciya`: 16 passed (в т. ч. test_m_krug_mutaciya_uzkaya_setka_ne_to_uslovie_lovitsya ×6, test_m_krug_mutaciya_dubli_ne_ubrany_lovitsya, test_m_krug_mutaciya_para_ne_luchshij_variant_lovitsya, test_m_krug_mutaciya_obshchij_kesh_statistik_podmenyaet_rezultat)

## G7 — a_proverka.py
CHECK: python3 scripts/diap/a_proverka.py
EXPECT: OK
EVIDENCE: последняя строка «OK», код 0 (pytest tests/diap -k 'not integr': код 0, 97 с)

## G8 — git status: только файлы владения
CHECK: git status --short -uall
EXPECT: из моих — только файлы владения
EVIDENCE: M reestr_popytok.csv, M scripts/diap/m_otbor.py, M tests/diap/test_m_yadro_mera.py (смена формата реестра), ?? GATES_M2.md, kartochki/K1_varianty.json, tables/m_{granicy_ryadom,krug1_varianty,luchshij_po_tikeram,pary}.csv, scripts/diap/m_krug.py, m_krug_tablicy.py, tests/diap/test_m_krug_{dvizhok,oborot}.py, vyhod/m/krug1/ (936 малых файлов, 4,3 МБ), M2_OTCHET.md; vyhod/ishodnye и vyhod/povtor — не мои (были до работы)

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
