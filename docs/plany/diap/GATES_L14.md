# GATES L14 — основной ряд ставки: ключевая по датам вступления; пересчёт главной таблицы, kodir, 04.12.2026

Задание: `docs/plany/diap/zadaniya/L14_stavka_osnovnaya.md`. Блок владельца Д-008. Статус: закрыто, выводы команд ниже (04.12.2026).

## G1 — stavka_klyuchevaya.csv собран командой
CHECK: `python3 scripts/diap/l7_stavka.py && head -3 docs/plany/diap/stavka_klyuchevaya.csv`
EXPECT: код 0; в файле шаги 2021-12-20 8,5; 2022-02-14 9,5; 2022-02-28 20; последняя дата ≤ 03.02.2026
EVIDENCE: код 0, «записан …/stavka_klyuchevaya.csv: 42 шагов»; строки файла: `2022-02-14,9.50,"первоисточник cbr.ru, решение 2022-02-11: https://www.cbr.ru…"`, `2022-02-28,20.00,"ряд владельца…"`, последняя `2025-12-22,16.00,"файл 2025–2026…"` (шаг 2026-02-16 не вошёл); `l7_stavka.py --check` → OK. Тесты сборки: `test_a_stavka_osnovnaya.py` (поправка добавляется; противоречие — отказ; дата после 03.02.2026 не входит) — passed.

## G2 — таблицы L6 пересобраны, сверка с печатью по ряду диссертации
CHECK: `python3 scripts/diap/l6_a_tablicy.py && python3 scripts/diap/l6_a_tablicy.py --check`
EXPECT: код 0, последняя строка `OK`; пять показателей, не зависящих от ставки, прежние; Шарп по ряду диссертации 1,2794 и 2,0571
EVIDENCE: оба кода 0, последняя строка `OK`. `l6_svod.csv` П1: S5 доходность 1,84376, экспозиция 1,06599, сделок в год 0,74136, просадка −1,8653, доля прибыльных 57,8066; S6 3,70543, 3,08599, 1,97244, −4,6641, 61,3842 — столбцы основного ряда и ряда диссертации равны. Шарп по схеме печати: ряд диссертации 1,27937 (S5) и 2,05707 (S6); ключевая 1,28789 и 2,06280. Сверка с печатью идёт по ряду диссертации.

## G3 — таблицы L7 пересобраны, хэши позиций прежние
CHECK: `python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta && python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --sverka && python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --check`
EXPECT: код 0 у каждой; `--sverka` и `--check` — `OK`; раздел позиций манифеста не менялся
EVIDENCE: коды 0; `--sverka` (с `--check`, `--proverka-svoda`) → `OK`, V0 = эталон L4, расхождений 0. `git diff -U0 manifest.json` — изменились только раздел `ocenka` (хэши кода оценки, `stavka_osnovnaya_sha256`, `stavka_p1_sha256`, убран `stavka_hvost_sha256`); хэши позиций и параметров, код позиций — без строк в diff.

## G4 — отчёт пересобран
CHECK: `python3 scripts/diap/l9_otchet.py && python3 scripts/diap/l9_otchet.py --check`
EXPECT: код 0, `OK`
EVIDENCE: код 0, `--check` → `OK`. Основной Шарп — по ключевой ставке, рядом ряд диссертации; раздел 9 «Ставка» с источниками (таблицы 8а, отрезки, 9а, 9б), февраль 2022 в таблице расхождений.

## G5 — тесты
CHECK: `python3 -m pytest tests/diap -q -k "not integr and not test_m_"`
EXPECT: passed, 0 failed
EVIDENCE: `329 passed, 53 deselected` (0 failed). Тесты tests/diap/test_l9_*.py, test_l6_klyuch.py, test_l7_poziciya.py, test_a_obshchee.py, test_l7_manifest.py переведены; прежнее и новое ожидание перечислены в отчёте.

## G6 — единая проверка подхода A
CHECK: `python3 scripts/diap/a_proverka.py`
EXPECT: все шаги OK, итог OK
EVIDENCE: семь шагов `OK` (l7 --sverka, --check, --proverka-svoda; l6 --check; сверка таблиц l6 и l7; l9 --check; pytest без интеграционного — включая чужие test_m_), итог `OK`.

## G7 — в рабочей копии только файлы владения
CHECK: `git status --short -uall`
EXPECT: из моих — только файлы владения L14
EVIDENCE: изменены `scripts/diap/{a_obshchee,l6_*,l7_ocenka,l7_otbory,l7_stavka,l9_*}.py`, новые `l6_svod_stroki.py`, `l9_tablica6.py`; тесты в `tests/diap/test_{a,l6,l7,l9}_*.py`, новый `test_a_stavka_osnovnaya.py`; `stavka_klyuchevaya.csv`, `napechatano_A.csv`, `tables/l6_*`, `l7_*`, `manifest.json` (раздел ocenka), `OTCHET_A.md`, `L6_OTCHET.md`, `L7_OTCHET.md`, `GATES_L14.md`. Остальное в статусе (m_*, vyhod/m, ishodnye, povtor, issledovaniya, zadaniya, `ZHURNAL.md`, GATES_M1, celi_chestnyj) — чужое, не трогалось.

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
