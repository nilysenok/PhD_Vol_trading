# GATES — L9b: общий модуль a_obshchee вместо дублей в l6 и l7, kodir, 04.12.2026

SHA-256 «до» снят до правки: `scratchpad/sha_do.txt` (12 таблиц l6/l7 + позиции и параметры l7); манифест «до» — `scratchpad/manifest_do.json`.
Манифест после правки: изменился только раздел `ocenka` (хэши кода оценки; добавлен `a_obshchee.py`); раздел позиций — прежний. Обновлён штатной командой `l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --sverka` (без полного прогона).

## G1 — SHA-256 таблиц l6 и l7 и файлов позиций l7 до и после равны
CHECK: shasum -a 256 docs/plany/diap/tables/l6_*.csv docs/plany/diap/tables/l7_*.csv docs/plany/diap/vyhod/l7/pozicii_A_varianty.parquet docs/plany/diap/vyhod/l7/parametry_A_varianty.csv | diff - sha_do.txt
EXPECT: пустой вывод diff, код 0
EVIDENCE: после пересборки обеих групп таблиц (l6_a_tablicy.py, l7_otbory.py --bez-rascheta --sverka) diff пуст, код 0 — «SOVPALI»

## G2 — l6 --check
CHECK: python3 scripts/diap/l6_a_tablicy.py --check
EXPECT: последняя строка OK
EVIDENCE: OK

## G3 — l7 сверка и проверка
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --sverka; python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --check
EXPECT: оба кончаются OK
EVIDENCE: --sverka: OK; --check: OK

## G4 — тесты
CHECK: python3 -m pytest tests/diap -q -k "l6 or l7 or obshchee"
EXPECT: passed; не меньше 86 прежних плюс новые; 0 failed
EVIDENCE: 106 passed, 73 deselected (прежних 86 + 18 новых test_a_obshchee.py + 2 из -k по чужому файлу test_l9_otchet.py); test_a_obshchee.py отдельно: 18 passed

## G5 — дублей определений нет
CHECK: grep -n "def sha256\|def portfel_vesa\|def .*stavk" scripts/diap/l6_*.py scripts/diap/l7_*.py
EXPECT: пусто (допустимы только импорты)
EVIDENCE: определений-дублей нет: sha256, portfel_vesa, чтение ставки — только в a_obshchee (sha256 — одно определение в l3_proverka). Совпадения шаблона по имени параметра, не дубли: l6_a_tablicy.py:30 `def vhody(stavka=None)`, :45 `def postroit(stavka=None)`, l7_otbory.py:51 `def hashi_ocenki(stavka_fajl)`.

## G6 — в git status только файлы владения
CHECK: git status --short -uall
EXPECT: из моих — a_obshchee.py, l6_*, l7_ocenka.py, l7_otbory.py, l7_stavka.py (отступление), test_a_obshchee.py, GATES_L9b.md, manifest.json
EVIDENCE: M manifest.json, l6_raschet.py, l6_vhod.py, l7_ocenka.py, l7_otbory.py, l7_stavka.py; ?? a_obshchee.py, test_a_obshchee.py, GATES_L9b.md. Прочее (GATES_L9a, OTCHET_A, l9_*, test_l9_otchet, vyhod/ishodnye, vyhod/povtor) — не мои. Таблицы l6/l7 в status не значатся: байт в байт прежние.

## G7 — тест общего модуля ловит подложенные ошибки
CHECK: мутации в копии a_obshchee (scratchpad/mut) → pytest tests/diap/test_a_obshchee.py
EXPECT: каждая мутация роняет хотя бы один тест
EVIDENCE: 7 из 7 пойманы: нет проверки начала ряда ставки (1 failed); проверка дат снята (2 failed); веса перевёрнуты [::-1] (2 failed); порог обучения 30→0 (1 failed); поздние строки файла не отказ (1 failed); /100→/10 (5 failed); склейка > → >= (1 failed). На правке 18 passed.

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
