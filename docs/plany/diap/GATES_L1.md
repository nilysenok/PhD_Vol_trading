# GATES — L1 инвентаризация S5/S6, arhitektor, 04.12.2026

Команды — из корня копии `PhD_Vol_trading_gl3v_diap`.

## G1 — инвентаризация записана: разделы 1–6 есть, каждая ссылка `путь:строка` указывает на существующий файл и строку
CHECK: python3 scripts/diap/check_l1.py
EXPECT: OK
EVIDENCE: `OK (разделов 6, ссылок проверено: 138)`, код возврата 0 (04.12.2026, после последней правки документа)

## G2 — изменены только файлы владения L1
CHECK: git status --short | grep -E 'L1_INVENTAR|GATES_L1|check_l1'
EXPECT: три строки (L1_INVENTAR.md, GATES_L1.md, check_l1.py); прочие строки `git status` принадлежат дирижёру и листам L2, L3 (их файлы владения), моих правок вне владения нет
EVIDENCE: НЕ СОВПАЛО С EXPECT — вывод две строки (`?? docs/plany/diap/GATES_L1.md`, `?? docs/plany/diap/L1_INVENTAR.md`), код возврата 0. Причина — ошибка в моей команде: `git status --short` сворачивает неотслеживаемый каталог `scripts/diap/` в одну строку, `check_l1.py` отдельно не печатается. Гейт не переписан; тот же результат проверен командой G3.

## G3 — то же, что G2, командой, которая раскрывает неотслеживаемые каталоги (добавлен 04.12 после сбоя команды G2)
CHECK: git status --short -uall | grep -E 'L1_INVENTAR|GATES_L1|check_l1'
EXPECT: три строки (L1_INVENTAR.md, GATES_L1.md, check_l1.py)
EVIDENCE: `?? docs/plany/diap/GATES_L1.md` / `?? docs/plany/diap/L1_INVENTAR.md` / `?? scripts/diap/check_l1.py`, код возврата 0. `git diff --stat` пуст: отслеживаемые файлы не изменены. Остальные строки `git status --short -uall` — файлы дирижёра (`GATES.md`, `ZHURNAL.md`, `zadaniya/`) и листов L2, L3 (`GATES_L2.md`, `GATES_L3.md`, `L2_OTCHET.md`, `tables/l2_*`, `tables/l3_*`, `vyhod/`, `scripts/diap/l2_*`, `l3_*`, `pereschet.py`, `legacy_c22a4b3/`, `tests/diap/`); я их не создавал и не менял.

## ABANDON (только с причиной; гейт не удалять и не переписывать)

## Реестр
закрыто 2 из 3 (G1, G3); G2 не закрыт из-за дефекта команды проверки, его результат подтверждён G3; ABANDON: 0; pending: 0
