# GATES — W15 раздел 0a: карта вариантов 01–05, arhitektor A, 19.11.2026

Шаблон — `templates/GATES.md`. Во всех CHECK используются обозначения:
- `R=/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`;
- `S=/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15a` — скрипты и выводы, только чтение данных;
- `F=$R/docs/otchety/harj_struct/W15/KARTA_01_05.md`.

Отступление от `polnota.md` п. 1: файл гейтов записан в 16:25 по `date`, после карты, а не до неё. Состав гейтов повторяет семь пунктов пакета (раздел 0a) по каждому варианту. EVIDENCE снято в 16:26 по `date`.

## G0 — входы не изменены: sha256 21 файла совпадают с таблицей разд. 0 карты
CHECK: `cd $R && shasum -a 256 -c $S/inputs.sha256 | grep -c ": OK$"`
EXPECT: `21` — в файле `inputs.sha256` 21 строка, по одной на каждую строку-файл разд. 0.
EVIDENCE: `21` (rc 0), 16:26.

## G1 — скрипты фактов воспроизводимы и не читают колонку rv
CHECK: `cd $S && for f in schema graph05 bars_dm m10v2; do python3 -W ignore $f.py "$R" > ${f}_2.txt && cmp ${f}_out.txt ${f}_2.txt && echo "$f same"; done; grep -l '"rv"' schema.py graph05.py bars_dm.py m10v2.py | wc -l`
EXPECT: четыре строки «same» и `0`.
EVIDENCE: `schema same`, `graph05 same`, `bars_dm same`, `m10v2 same`, `0` (rc 0), 16:26.

## G2 — вариант 01: семь пунктов; H/L есть, OHLC согласованы в архиве и в новом периоде
CHECK: `grep -c "^\*\*01\.[1-7] " $F; grep -c "ohlc_bad_main 0 " $S/schema_out.txt`
EXPECT: `7`, `2`
EVIDENCE: `7`, `2` (rc 0), 16:26.

## G3 — вариант 02: семь пунктов; K2 и K3 на всех 2198 датах, t⁺ совпадает с X1
CHECK: `grep -c "^\*\*02\.[1-7] " $F; grep -c "K23_ON_M 2198 missing 0 tp_equal True" $S/schema_out.txt`
EXPECT: `7`, `1`
EVIDENCE: `7`, `1` (rc 0), 16:26.

## G4 — вариант 03: семь пунктов; склад V2 покрывает 2019 из 2198 дат d, 180 новых дат отсутствуют
CHECK: `grep -c "^\*\*03\.[1-7] " $F; grep -c "d in m10_daily 2019 of 2198" $S/m10v2_out.txt`
EXPECT: `7`, `1`
EVIDENCE: `7`, `1` (rc 0), 16:26.

## G5 — вариант 04: семь пунктов; длины сессий на днях d окна M
CHECK: `grep -c "^\*\*04\.[1-7] " $F; grep -c "bars per day {41: 1, 43: 1, 46: 1, 48: 3, 53: 2192}" $S/bars_dm_out.txt`
EXPECT: `7`, `1`
EVIDENCE: `7`, `1` (rc 0), 16:26.

## G6 — вариант 05: семь пунктов; звенья графа K1 → cfg8 → S-RCK → W1-A → W9 по архиву побитно
Звенья: H = K1, ℓ, rck.cfg8 = cfg8, W9.F_A = W1-A1.F.
CHECK: `grep -c "^\*\*05\.[1-7] " $F; grep -c "H == K1 sigma2: n_ne 0 \|W9.F_A == W1-A1.F: n_ne 0 \|rck.cfg8 == cfg8 archive F: n_ne 0 \|ell == ln(sqrt(K2K3)/H): max abs 0.0" $S/graph05_out.txt`
EXPECT: `7`, `4`
EVIDENCE: `7`, `4` (rc 0), 16:26.
Недостающее звено (веса роутера cfg8) записано в карте, 05.4. Это результат, а не провал гейта.

## G7 — сводка: одна строка на каждый вариант 01–05
CHECK: `grep -c '^| 0[1-5] |' $F`
EXPECT: `5`
EVIDENCE: `5` (rc 0), 16:26.

## G8 — ссылки `файл:строка` в карте указывают на существующие файлы и строки
CHECK: `python3 -W ignore $S/refs.py "$R"`
EXPECT: «ошибок 0», rc 0.
EVIDENCE: 16:26 — `ссылок со строкой 88 ошибок 0` (rc 0).
Первый прогон в 16:25, до записи этого файла, дал одну ошибку «нет файла W15/GATES_0A.md» (rc 1). Повтор после записи — выше.

## G9 — владение: каталог данных W15 не создан, в W15 записаны только свои файлы
CHECK: `cd $R && test ! -e data/regen/harj_struct/W15 && echo absent; ls docs/otchety/harj_struct/W15/`
EXPECT: `absent`. Из файлов A в списке есть `KARTA_01_05.md` и `GATES_0A.md`. Файлы B (`KARTA_06_10.md`, `OSNOVA.md`, `GATES_0B.md`) могут быть, их не трогали.
EVIDENCE: 16:26 — `absent`; `GATES_0A.md GATES_0B.md KARTA_01_05.md KARTA_06_10.md` (rc 0).

## ABANDON
нет

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
