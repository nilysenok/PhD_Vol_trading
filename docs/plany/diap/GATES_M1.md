# GATES — M1: движок честного отбора S5/S6 (подход A), разбор провала и границы, kodir, 04.12.2026

## G1 — кэш позиций построен; размеры и время записаны; повторный запуск даёт тот же SHA
CHECK: python3 scripts/diap/m_kesh.py --vyhod docs/plany/diap/vyhod/m --processy 4; затем то же с --vyhod docs/plany/diap/vyhod/m/povtor --processy 3 и сравнение manifest.json
EXPECT: manifest.json есть; sha256 всех 34 бинарников pos/idx и 17 ryad при повторе совпадают
EVIDENCE: сборка «готово за 1870 с; рядов: 5710870» (16 254 720 конфигураций, 16 ГБ на диске); повтор «готово за 2782 с; рядов: 5710870»; сверка: manifest целиком равен: True; sha pos совпали 34 из 34; sha idx 34 из 34; sha ryady равны: True (код возврата 0)

## G2 — контроль: 30 случайных рядов = прямому вызову исходной функции; ансамбли V0 и V1 = vyhod/l7
CHECK: python3 scripts/diap/m_kontrol.py --vyhod docs/plany/diap/vyhod/m
EXPECT: max разность 0,0 по 30 рядам; V0 и V1 из кэша = pozicii_A_varianty.parquet, max разность 0,0, число сверенных ключей напечатано
EVIDENCE: «30 случайных рядов: max разность 0.0»; «ансамбли V0 и V1 (2022–2025): max разность 0.0; ключей 272; строк позиций 72084» (код возврата 0; запущено три раза, последний — после правки ядра портфеля)

## G3 — тест честности: подмена цен с даты T и позже не меняет выбор и позиции до T для всех okno и pereotbor; мутация «окно включает бар даты T» ловится
CHECK: python3 -m pytest tests/diap/test_m_chestnost.py -q
EXPECT: passed; тест мутации падает на мутанте, проходит на движке
EVIDENCE: 15 параметризованных случаев (5 значений okno × 3 pereotbor, по 3 даты T) + obshchie/ansambl/sostav — passed; test_m_chestnost_myutaciya_okno_s_barom_T_lovitsya: на исправленном движке нарушений 0, на мутанте (окно [a, индекс(T))) тест находит нарушение (assert any(...) выполнен); весь набор «57 passed» (код возврата 0)

## G4 — тесты движка по известному ответу на синтетическом кэше (kriterij, ob_ekt, ansambl, min_sdelok, sostav, pereotbor, mera/planki)
CHECK: python3 -m pytest tests/diap -q -k test_m_
EXPECT: passed, 0 failed
EVIDENCE: «57 passed, 330 deselected» (код возврата 0); покрыты: 4 kriterij × 2 комиссии против независимого эталона, K = 1/5/10/20, ручной кэш с известным ответом, min_sdelok (порог и порог выше всех), sostav, ob_ekt (средний ранг 2,0 против 2,5 и 3,0), pereotbor god/polgoda/kvartal/fiks, окна N лет, setka uzkaya и отказ на неизвестных полях; ядра против numpy; портфельные показатели против l7_ocenka.ocenit (в том числе с дырами в календаре); мера и планки (П5…П50, перепутанный знак просадки, Шарп ≤ 0); реестр; отказ на датах после 03.02.2026

## G5 — таблицы части 3 записаны; M1_OTCHET.md содержит семь пунктов
CHECK: ls docs/plany/diap/tables/m_*.csv; grep -c "^## [1-7]\." docs/plany/diap/M1_OTCHET.md
EXPECT: таблицы пп. 2–7 есть; счёт заголовков = 7
EVIDENCE: 12 файлов m_*.csv (nizhnyaya_granica, nizhnyaya_po_bumagam, potolki, etalony, ustojchivost_po_bumagam, ustojchivost_svodka, sdelki_konfiguracij, sdelki_ansambl, sdelki_vyvod, pustye_yachejki, vremya_dvizhka); grep -c = 7 (проверка ниже в разделе «Реестр»)

## G6 — реестр попыток: строки круга 0 есть; повторный запуск не дублирует
CHECK: python3 scripts/diap/m_diagnostika.py (дважды); cmp docs/plany/diap/reestr_popytok.csv копия_после_первого
EXPECT: файл побайтно тот же, строк 6 (заголовок + 5 попыток: потолки а, б, в, E1, E2)
EVIDENCE: после перехода на ряд ставки ветки реестр пересоздан, затем полный повторный запуск диагностики (900 с, 4 процесса): cmp — SAME, `wc -l` = 6 (код возврата 0); до перехода такой же повтор тоже дал побайтно тот же файл

## G7 — дат после 03.02.2026 в кэше и выходах нет; отказ на данных с такой датой
CHECK: python3 scripts/diap/m_kontrol.py --vyhod docs/plany/diap/vyhod/m --daty; pytest test_m_otkaz_dat_posle_03_02_2026
EXPECT: макс. дата ≤ 2026-02-03; тест отказа passed
EVIDENCE: «макс. дата кэша и выходов: 2026-02-03; ≤ 2026-02-03: True»; test_m_otkaz_dat_posle_03_02_2026 passed (Kesh → OtkazDat; proverit_daty → отказ)

## G8 — в git status только файлы владения
CHECK: git status --short -uall
EXPECT: из моих — только scripts/diap/m_*, tests/diap/test_m_*, docs/plany/diap/{vyhod/m,tables/m_*,celi_chestnyj.csv,reestr_popytok.csv,M1_OTCHET.md,GATES_M1.md}
EVIDENCE: из моих файлов — только scripts/diap/m_*.py (8), tests/diap/test_m_*.py (5), docs/plany/diap/{GATES_M1.md, M1_OTCHET.md, celi_chestnyj.csv, reestr_popytok.csv, tables/m_*.csv (11), vyhod/m/ (манифест, 17 ryad_*.npy, vremya_postroeniya.json, .gitignore; pos/idx/nizhnyaya/povtor/логи — в .gitignore каталога)}; остальные M/?? в статусе — файлы соседнего кодера и дирижёра (a_obshchee, l6_*, l7_ocenka, l7_otbory, l9_*, stavka_klyuchevaya.csv, zadaniya/M1_dvizhok_i_diagnostika.md), мной не тронуты (код возврата 0)

## ABANDON (только с причиной; гейт не удалять и не переписывать)

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
