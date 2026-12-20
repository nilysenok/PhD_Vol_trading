# C131 · служебная фиксация старых входов Д‑212

Ведущий согласовал отдельную проверку контрольных сумм через Git. До чтения чисел и отдельно от будущей предрегистрации F169 применяется только [lock_old.py](lock_old.py). Одна операция в указанном порядке после durable START в новом old01.jsonl, завершение PASS с SHA-256 всех четырёх объектов либо ERROR. Вызовов стратегий 0. Ни чтения рабочих копий, ни разбора полей, ни расчёта F169 эта фиксация не предусматривает.

Источник gl3v_diap, коммит `d1aaf05365a5bb4df5b986ab7c3353401077362d`. Ровно четыре объекта в docs/plany/diap/state. Сверка пути и blob по ls-tree, затем поток байтов cat-file для SHA-256 без декодирования записей.

| Файл | blob |
|---|---|
| revision_stats_author_01/journal.jsonl | c4d0ed586894e9118903781fcab93589d94d195d |
| revision_stats_author_01/result.json | 0a7bd1a81e5ff68c28e8a85ba55d58c1be020a3e |
| revision_stats_check_01/journal.jsonl | 71a4263268c8151724335361b348f25e0718f2cb |
| revision_stats_check_01/result.json | a7ed991cf4e22e2a9cb4137e6a049ab3e794b126 |
