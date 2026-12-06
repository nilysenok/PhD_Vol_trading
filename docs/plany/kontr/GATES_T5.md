# GATES T5 — 07.12.2026

Правка: в 9 тестах кругов 10–18 перебор «прежних вариантов» пропускает файлы с ключом верхнего уровня `sborka` (по содержимому).

G1 CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: все зелёные
EVIDENCE: 2173 passed, 12 warnings in 139.15s

G2 CHECK: `git diff --stat -- tests/test_kontr_pr_krug1*_karta.py`; изменённые строки — только фильтры перебора
EXPECT: ни одной изменённой строки с assert
EVIDENCE: 9 файлов, 18 вставок / 18 удалений; `git diff -U0 | grep '^[-+] ' | grep -c assert` = 0

G3 CHECK: число обычных прежних вариантов (без своих круга и без sborka) до / после
EXPECT: не уменьшилось (пороги >= N не менялись)
EVIDENCE: до (включая W01–W04, на них тесты падали) / после: круг10 336/332, 11 340/336, 12 348/344, 13 344/340, 14 346/342, 15 346/342, 16 336/332, 17 336/332, 18 338/334; убраны ровно W01–W04, обычные варианты те же; все пороги (200…334) выполняются

G4 CHECK: `git status --short moex_volatility docs/plany/kontr/pravila/varianty`
EXPECT: без изменений от исполнителя
EVIDENCE: изменения (krug.py, pokazateli*.py, vorota.py, sborka_*.py, W01–W04, KARTOCHKA_19) существовали до T5 (лист K29); мной не правились
