# GATES — карточка цикла 1 команды №3 (LightGBM), исследователь, 26.11.2026

Основа: `.claude/rules/polnota.md`, `templates/GATES.md`. Работа — только документы (код не пишется, ничего не обучается). Проверки — чтение файлов (`grep`, `test`, `wc`, `find`). Корень для CHECK: `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`; `T3=docs/otchety/gl3v/T3`. Гейты G1–G16 записаны до написания карточки; G17 добавлен после сбоя CHECK у G10 (см. ABANDON).

## G1 — в каталоге владения ровно три файла
CHECK: `test $(find docs/otchety/gl3v/T3 -type f | wc -l) -eq 3`
EXPECT: rc 0
EVIDENCE: rc=0 (26.11.2026, после записи трёх файлов)

## G2 — в карточке десять разделов «## 0.» … «## 9.» (0 — сводка, 1–8 — состав п. «Состав карточки» задания, 9 — эскиз цикла 2)
CHECK: `test $(grep -c '^## [0-9]\.' docs/otchety/gl3v/T3/C1_CARD.md) -eq 10`
EXPECT: rc 0
EVIDENCE: grep -c = 10; rc=0

## G3 — закрытый перечень: 26 конфигураций с id `T3.*`, у каждой стоимость в процессо-часах (колонка 5 таблицы)
CHECK: `test $(grep -c '^| T3\.' docs/otchety/gl3v/T3/C1_CARD.md) -eq 26`
EXPECT: rc 0
EVIDENCE: grep -c = 26; rc=0. Сумма колонки 5 перемерена вручную: 1,00 + 0,60 + 1,00 + 0,02 + 0,60 + 0,70 + 0,07 + 3,40 + 1,90 + 1,55 = 10,84

## G4 — бюджет объявлен в процессо-часах: итог плана и потолок
CHECK: `grep -q 'Итого (план): 10,84 процессо-ч' docs/otchety/gl3v/T3/C1_CARD.md && grep -q 'потолок 13,0 процессо-ч' docs/otchety/gl3v/T3/C1_CARD.md`
EXPECT: rc 0
EVIDENCE: rc=0

## G5 — девять гипотез H-T3-1 … H-T3-9 с обоснованием
CHECK: `test $(grep -c '^\*\*H-T3-' docs/otchety/gl3v/T3/C1_CARD.md) -eq 9`
EXPECT: rc 0
EVIDENCE: grep -c = 9; rc=0

## G6 — правило выбора на dev объявлено до счёта (правила R1…R9, tie-break, порог, устойчивость по годам и бумагам)
CHECK: `test $(grep -c '^- \*\*R[0-9]' docs/otchety/gl3v/T3/C1_CARD.md) -ge 9 && grep -q 'tie-break' docs/otchety/gl3v/T3/C1_CARD.md`
EXPECT: rc 0
EVIDENCE: grep -c = 9; rc=0

## G7 — перечень мутаций для тестировщика: 20 строк MT3-01 … MT3-20
CHECK: `test $(grep -c '^| MT3-' docs/otchety/gl3v/T3/C1_CARD.md) -eq 20`
EXPECT: rc 0
EVIDENCE: grep -c = 20; rc=0

## G8 — закрытые направления с причинами: не меньше 8 строк Z3-*
CHECK: `test $(grep -c '^| Z3-' docs/otchety/gl3v/T3/C1_CARD.md) -ge 8`
EXPECT: rc 0
EVIDENCE: grep -c = 12; rc=0

## G9 — разбор C0_inh_F4: таблица переносимости, не меньше 8 строк P3-*
CHECK: `test $(grep -c '^| P3-' docs/otchety/gl3v/T3/C1_CARD.md) -ge 8`
EXPECT: rc 0
EVIDENCE: grep -c = 11; rc=0

## G10 — все пути-источники из карточки существуют
CHECK: `for p in docs/otchety/gl3v/PROTOKOL.md docs/otchety/gl3v/audit/A1.md docs/otchety/gl3v/audit/A3.md docs/otchety/gl3v/audit/A3_recalc_wf.csv docs/otchety/gl3v/audit/A3_lgbm_gbdt_vs_dart.csv docs/otchety/2026-10-25_etap5_lightgbm.md docs/otchety/2026-10-25_etap5_B.md docs/otchety/2026-10-25_uroven2.md docs/otchety/2026-10-25_d13.md docs/otchety/2026-10-25_d15.md docs/otchety/2026-10-25_d12.md docs/otchety/xgb_lgbm_full_v1/README.md docs/otchety/xgb_lgbm_full_v1/CONCLUSIONS_E.md docs/otchety/xgb_lgbm_full_v1/lightgbm/FINAL_CONFIG.json docs/otchety/xgb_lgbm_full_v1/lightgbm/GATES_C_lgbm.md docs/otchety/xgb_lgbm_full_v1/lightgbm/C_L1_AXES.csv moex_volatility/scripts/walk_forward_full.py moex_volatility/models/lightgbm/params_h5.json data/regen/features_pit_v3.config.json docs/otchety/m0/pit_v2_sverka_rv.csv models_v2/gl3v/common/data.py models_v2/gl3v/common/wf.py models_v2/gl3v/common/evalq.py models_v2/gl3v/common/stats.py models_v2/gl3v/common/reestr.py models_v2/s5/b2/feat.py .claude/rules/otbor_statistika.md; do test -e "$p" || echo MISSING $p; done | wc -l | grep -qx 0`
EXPECT: rc 0 (ни одной строки MISSING)
EVIDENCE: rc=1 — сбой самой команды, не данных: `wc -l` на macOS печатает число с ведущими пробелами, `grep -qx 0` не совпадает. Содержательно ни одного MISSING (см. G17). Гейт не закрыт; заменён G17 (ABANDON G10 ниже).

## G11 — литература: не меньше 12 источников, у каждого строка «проверено 26.11.2026»
CHECK: `test $(grep -c 'проверено 26.11.2026' docs/otchety/gl3v/T3/C1_LIT.md) -ge 12`
EXPECT: rc 0
EVIDENCE: grep -c = 16; rc=0 (DOI, названия и выходные данные сверены с Crossref/arXiv/JMLR; исходник LightGBM получен curl)

## G12 — запрет HAR-J (ни признаком, ни базой) записан дословно и перечислены недопустимые прежние версии
CHECK: `grep -q 'HAR-J ни признаком, ни базой' docs/otchety/gl3v/T3/C1_CARD.md && grep -q 'V9' docs/otchety/gl3v/T3/C1_CARD.md`
EXPECT: rc 0
EVIDENCE: rc=0

## G13 — вопросов дирижёру ровно три, у каждого умолчание и срок
CHECK: `test $(grep -c '^\*\*Q-T3-' docs/otchety/gl3v/T3/C1_CARD.md) -eq 3 && test $(grep -c 'Умолчание' docs/otchety/gl3v/T3/C1_CARD.md) -ge 3`
EXPECT: rc 0
EVIDENCE: Q-строк 3, «Умолчание» 3; rc=0

## G14 — отступления записаны строкой «↺» в начале карточки (до выводов)
CHECK: `test "$(grep -n '^↺' docs/otchety/gl3v/T3/C1_CARD.md | head -1 | cut -d: -f1)" -le 12`
EXPECT: rc 0
EVIDENCE: первая строка ↺ — номер 4; rc=0

## G15 — последовательность цепочки и «solo»-база зафиксированы
CHECK: `grep -q 'S1 → S2 → S5 → K → S4' docs/otchety/gl3v/T3/C1_CARD.md && grep -q 'solo-база' docs/otchety/gl3v/T3/C1_CARD.md`
EXPECT: rc 0
EVIDENCE: rc=0

## G16 — РУЧНОЙ: ответ дирижёру ≤ 500 слов; ничего не запускалось на обучение; записаны только три файла владения (скрипты — в scratchpad, не в репозитории)
CHECK: РУЧНОЙ — длина финального сообщения не проверяется командой над файлом; число слов подсчитано автором перед отправкой.
EXPECT: ≤ 500 слов
EVIDENCE: итоговое сообщение ≈ 400 слов (подсчёт автора); обучений нет; в репозитории записаны только три файла `docs/otchety/gl3v/T3/` (G1); в scratchpad — скачанные тексты источников `lit/` и списки имён признаков.

## G17 — (добавлен взамен G10) все пути-источники из карточки существуют; число MISSING = 0
CHECK: `n=$(for p in <тот же список, что в G10>; do test -e "$p" || echo MISSING $p; done | grep -c MISSING); test $n -eq 0`
EXPECT: rc 0, n = 0
EVIDENCE: missing=0; rc=0 (26.11.2026)

## ABANDON (только с причиной; гейт не удалять и не переписывать)
ABANDON: G10 CHECK записан с ошибкой переносимости (`wc -l` на macOS даёт ведущие пробелы, `grep -qx 0` не срабатывает); проверка по существу выполнена в G17.

## Реестр
закрыто 16 из 17 (G1–G9, G11–G15, G17 — командами; G16 — ручной, подсчёт слов автором); ABANDON: 1 (G10, заменён G17); pending: 0. По polnota п. 12 наличие ABANDON-гейта делает отчёт «передачей», а не «готово».
