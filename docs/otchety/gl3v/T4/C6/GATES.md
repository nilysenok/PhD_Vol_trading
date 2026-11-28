# GATES — лист Р5-ARH3: разбор гибрида после C5 и карточки C6, arhitektor, 28.11.2026

## G1 — RAZBOR_6.md содержит пять обязательных разделов (почему C5 пуст; п. 7.3; архитектура C6; запас по оракулам; ценность гибрида)
CHECK: grep -c "^## [1-5]\." docs/otchety/gl3v/T4/RAZBOR_6.md
EXPECT: 5
EVIDENCE: 5 (28.11 21:1x, rc 0)

## G2 — таблица п. 7.3 перечисляет все 20 пунктов (h1 — 7, h5 — 6, h22 — 7) с одним из статусов
CHECK: grep -cE "^\| (1|5|22) \| [0-9]+ \|" docs/otchety/gl3v/T4/RAZBOR_6.md
EXPECT: 20
EVIDENCE: 20 (rc 0)

## G3 — три карточки C6 существуют
CHECK: ls docs/otchety/gl3v/T4/C6/C6_CARD_h1.md docs/otchety/gl3v/T4/C6/C6_CARD_h5.md docs/otchety/gl3v/T4/C6/C6_CARD_h22.md
EXPECT: три пути без ошибки
EVIDENCE: три пути напечатаны, rc 0

## G4 — в каждой карточке есть ожидаемый Δ против MDE, контроль, абляция и мутанты PIT
CHECK: grep -lE "MDE" docs/otchety/gl3v/T4/C6/C6_CARD_h*.md ; grep -c "мутант" docs/otchety/gl3v/T4/C6/C6_CARD_h1.md docs/otchety/gl3v/T4/C6/C6_CARD_h5.md docs/otchety/gl3v/T4/C6/C6_CARD_h22.md
EXPECT: три файла с MDE; в каждой карточке мутантов ≥ 1
EVIDENCE: MDE — h1, h22, h5; «мутант» — h1:3, h5:2, h22:2 (таблицы мутантов: 12 / 15 / 12 строк)

## G5 — порог p = 0,10 и правило R1 не меняются (явная строка в каждой карточке)
CHECK: grep -c "p = 0,10" docs/otchety/gl3v/T4/C6/C6_CARD_h1.md docs/otchety/gl3v/T4/C6/C6_CARD_h5.md docs/otchety/gl3v/T4/C6/C6_CARD_h22.md
EXPECT: каждый файл ≥ 1
EVIDENCE: 2 / 2 / 2

## G6 — числа взяты из файлов (ручная сверка выборочных чисел с источниками)
CHECK: РУЧНОЙ — сверка смысла числа с источником командой не выражается; выборочно grep чисел в источниках
EXPECT: числа 0.2725, 0.3708, 0.5265, 0.5667, 0.0391, 0.0157, 0.4717, 6.90 найдены в C5_DEV.md / G0.md
EVIDENCE: C5_DEV.md — 48 строк с 0.2725/0.3708/0.5265/0.5667 (строка 101: Z1t 0.5667, строка 106: p 0.059); G0.md строка 25 «медиана 6.90, среднее 11.39», строка 45 «L_h22 | 0.5265 | 0.0391 | 0.0157 | 0.4717 | 0.252»

## G7 — запрещённые данные не открывались (≥ 2026-03-02, test_locked, data/fwd*, data/dre_fwd, .env)
CHECK: РУЧНОЙ — чтения перечислены в отчёте; новых расчётов нет
EXPECT: только docs/ и чтение исходного текста models_v2/gl3v/t4/c1_m10.py, t4c5/lam.py, t3c8/train.py
EVIDENCE: прочитаны docs/zadaniya (k5, k4, блоки Ж-315/316, вопросы 10:00), docs/resheniya/tolkovaniya.md, docs/otchety/gl3v/{T4/*, T1/RAZBOR_8, T1/C9/C9_DEV, T3/RAZBOR_8, KARTA_SBER/KARTA.md, M7/GRU_H22/PRICHINY.md, MAT/OPISANIYA.md, TAB/CH2/2_6_priznaki.csv, T3/C8/C8_CARD.md}, код c1_m10.py:1-80, t4c5/lam.py (grep), t3c8/train.py:43 (grep); данных не открывал

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
