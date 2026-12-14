# Автономный обзор срезов A

G1 CHECK формат krugi/revision_market_slices.py и
krugi/revision_market_verify.py. EXPECT только журнал с SHA,
два сверенных .json.gz, nested до проекции, фиксированные поля.
G2 CHECK python3 -m pytest -q tests/diap/test_revision_panel.py
EXPECT синтетическая матрица 12 книг, ошибки SHA, имён, порядка,
структуры и знаков, запрет перезаписи.
G3 CHECK JavaScriptCore на макете DOM, kanon-check и SHA.
EXPECT переключение книг, групп, путей и NA. Без архивов и
пересчёта сумм, выход только после разрешения.
EVIDENCE pending.

G1 PASS. Сверка журнала START, две роли SAVED и SUCCESS.
До проекции проверяется SHA, длина, полное дерево nested
и допуск. Выбор только D, H, T. Финансовых пересчётов нет.
G2 PASS. 13 passed in 0.74s. Искусственные 12 книг, ошибки
SHA, ролей, пропусков, NA и знаков. Проверена запись x.
G3 PASS. JavaScriptCore на макете DOM прошёл 516 переключений
книг, разделов и срезов. Без визуального осмотра браузера.
kanon-check вернул 0. Реальные срезы не открывались.
SHA256 от корня
07f431a5800380010e6cb7825b61c0df8baec3e9c5df1940704b6fb51b99b9a4  docs/plany/diap/krugi/revision_panel.py
729f783dc47cd30938cf91ee0d1a1053b1860877b56918053741c7c90ab2309e  tests/diap/test_revision_panel.py
0de7a3ae11d2d49e45f6768a71e1036a940c4faa275ddc357bc0c247ddb73c2c  docs/plany/diap/krugi/revision_market_verify.py

После фиксации, PASS срезов и отдельного GO дирижёра
python3 docs/plany/diap/krugi/revision_panel.py --journal-sha256 <SHA256_журнала>
Ожидается новый krugi/revision_panel.html, размер и SHA в stdout.

Root повтор 13 PASS 0,71 с. SHA совпали. Разрешена одна
публикация HTML по журналу срезов после SUCCESS и фиксации.
