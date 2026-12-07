# GATES I1 - ключевая ставка (07.12.2026)

G1 CSV есть, даты по возрастанию, диапазон покрыт
CHECK: tail -n +2 docs/plany/kontr/fakty/klyuchevaya_stavka.csv | cut -d, -f2 | sort -c && echo SORTED; wc -l; head/tail
EXPECT: SORTED; первая строка 5.50 (действовала на 01.01.2014), последняя 2025-12-22 16.00 (действовала на 03.02.2026)
EVIDENCE: SORTED; 61 строка данных; первая 2013-09-13,5.50; последняя 2025-12-22,16.00; значений после 03.02.2026 нет (grep 2026-0[2-9] даёт 0) - закрыт

G2 у каждой строки ссылка
CHECK: строки без "https:" в поле истточника
EXPECT: 0
EVIDENCE: 0 строк без https; 38 строк с пресс-релизом, 23 с пометкой «дата решения не подтверждена» (+ ссылка на ряд ЦБ у всех, кроме первой, у неё в тексте тоже URL) - закрыт

G3 сверка с двумя файлами записана
CHECK: grep -c "Расхождение\|2019-10-29" docs/plany/kontr/fakty/klyuchevaya_stavka.md
EXPECT: > 0; разделы vladelec.csv и parquet и ступени 2024-2026 есть
EVIDENCE: 2 расхождения vladelec.csv, 5 расхождений parquet, 5 ступеней - в .md - закрыт (ручная проверка: сверка сделана скриптом polars/сравнением вручную)

G4 правлены только файлы владения
CHECK: git status --short (мои файлы)
EXPECT: новые только fakty/klyuchevaya_stavka.{md,csv} и GATES_I1.md
EVIDENCE: другие изменения в статусе (DVIZHOK.md, GATES_K33/V28, VERIFY_*, K33_ustoj_vorota.md) существовали до задания; мной не правились - закрыт
