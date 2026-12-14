# Проверка соседей C117 и C118 по 90e5d8682

G1 CHECK именованные входы, защита SHA и путей, журнал.
EXPECT отказы до проекции при повреждениях. EVIDENCE pending.
G2 CHECK независимый порядок, цели и совместная подстановка.
EXPECT отличать смену порядка внутри 2e−12 от ошибки входов.
EVIDENCE pending.
G3 CHECK python3 -m pytest -q tests/diap/test_revision_neighbors_check.py
EXPECT синтетическая публикация и отрицательные случаи.
EVIDENCE pending. История только после отдельного решения.

G1–3 EVIDENCE PASS. 15 passed in 0.18s. Синтетика покрывает
связи, пути, SHA, попытки, численные типы, обе половины
в контракте с повреждением R1, ложные участники и сравнение
четырёх одновременных изменений внутри допуска по числам.
kanon-check вернул 0. Реальные файлы не читались.
После отдельного решения команда из корня ветки
python3 docs/plany/diap/krugi/revision_neighbors_check.py
SHA256
74bc3a72950634bc4454aba2ae88e4f16041afb28a2cfc172acf347447a6c6f2  krugi/revision_neighbors_check.py
9fd193c65a6290c321230ddf48a4261392d73f340ecf61dca27febcf8ced5ef9  krugi/revision_stats_author.py
a81874e31a3b67399effcf4867785ae7ad81ced33afbf45de44e0f47609ced40  tests/diap/test_revision_neighbors_check.py
