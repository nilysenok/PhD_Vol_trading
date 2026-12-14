# Д-212. Ранние K1–K6, роль author, 02

Генератор 01 отверг C из-за моей ошибки в интерпретации
enumerate при составлении карточки и синтетических примеров.
ERROR 01, прежние тесты, код и результаты остаются без изменений.

G1 CHECK изолированное воспроизведение enumerate без импорта проекта
до реализации. EXPECT семь стандартных ID и ровно две пары
R5-9 S5 и R5-10 S6. Никаких альтернативных списков.
G2 CHECK synthetic. EXPECT две карточки в журнале SUCCESS,
отказы при подменах, точная матрица старых проверок и новые
отрицательные случаи, неизменность обеих файлов 01.
G3 CHECK единственный проход 02 после отдельного GO.
G4 CHECK двусторонняя сверка после обеих SUCCESS.

G1 PASS. До написания версии 02 изолированное выражение
[(f"R5-{9 + i}", s) for i, s in enumerate(("S5", "S6"))]
дало R5-9 S5 и R5-10 S6. Весь набор проверен по девяти парам.
Согласованы card и card02 с portfolio.

G2 PASS. Проверка 44 PASS за 0,86 с только на синтетике

```sh
python3 -B -m pytest -p no:cacheprovider tests/diap/test_revision_early_author02.py -q
```

SHA256

```text
d40e51c293dbcd2d97cea2e690c225041a6f703444723c482c6db3f48d020121 revision_early_author02.py
e5694828d66dba74bea2f6746a1c3cc10a404291b85440632a8c7552e2d0b0cb test_revision_early_author02.py
93489a1d8028f7feae2cb4a41d41b21e6f938918ff5c0aec85a3aee8bf11c7ea REVISION_EARLY_02.md
```

Хэши старого кода и теста не изменились. Старый список,
нулевое дополнение R5-09, обмен стратегий и R5-11 отклонены.
G3 и G4 PENDING. Реальные входы не открывал. Только после GO

```sh
python3 -B docs/plany/diap/krugi/revision_early_author02.py --author
```

G4 PASS root. Оба журнала 02 START SUCCESS, cmp и json.load совпали, SHA 265f0143fc6e. Границы и разбор в krugi/revision_early_report.md.
