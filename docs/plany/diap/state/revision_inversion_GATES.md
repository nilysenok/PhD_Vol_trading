# Д-215. CHECK дирижёра

G1 PASS независимая критика до кода и фиксация 9f55313b1.
Уточнены два направления, одновременность снимка и проверка ключей.
G2 CHECK root source, обе матрицы и третья синтетическая проверка
прямой формулы H по всем партнёрам. FIFO также совпадает с
выделением D из последних отрицательных вкладов в обратном порядке.
G3 Только после фиксации исходников и отдельного GO по одному
saved-only запуску каждой стороны с START и terminal.
G4 Проверить оба journal, SHA, равенство trace и всех 12 групп,
решение об охвате независимо для каждого семейства. Не проводить
отбор иной версии по ответу.

G2 PASS root прочитал обе реализации. CHECK
python3 -B -m pytest -p no:cacheprovider -q tests/diap/test_revision_inversion*.py
78 passed 1.95 s. Включена обратная проверка 250 дат с суммами
за пределами int64 и прямым суммированием по парам вместо широты.
SHA256 source author/check, test author/check/root
```
3d7a8f9af8f7aeab958f6f82cad96cb4e2fa7560b3c96036ff8232516a95eeec
eb96221a76e5db80f58245e7cdcf69b3b34a4fc8256cce5485c3b7ec9260ba34
6fb7b91c107e63d92f10123fa77a044b422ad7aab4dba405768cd95c016f9763
7f957abe789a429d6e1be77f320cf69443cd80c96f015174d7e61e3e66f476a6
493b1ff20ba97daae6fee137c43c0a6fc9789c7ccf141bc524ed6036eeeeed72
```
G3 GO после commit данного решения и перечисленных файлов, ровно
по одному python3 -B docs/plany/diap/krugi/revision_inversion_{author,check}.py
последовательно по 9f55313b1. Вне их проекций чтений не разрешает.
