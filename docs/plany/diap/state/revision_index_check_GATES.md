# Д-212. Independent revision index CHECK

До кода и до индексного прохода. Протокол commit f8255e54b.
Авторский индекс не читать. C130 PAUSED, код и расчёты стратегий запрещены.
GO ровно на один индексный проход по согласованному списку.
При ERROR сохранить журнал без повтора.

1. G1 собственный код и synthetic path/schema/SHA checks — PASS14.
2. G2 SHA кода и полный git commit до разрешённого чтения — PASS.
3. G3 durable START, exact allowlist, один проход, no overwrite — PASS.
4. G4 index.json и journal.jsonl, SHA/count crosschecks — ERROR: строгий отказ входа.

01 выполнен ровно один раз: START/ERROR(ValueError); index.json не опубликован.
Код01 b6c0869b03f071df6fa80994bd4b25d4795896a5d95452b0f95934c022a2b889 неизменен.
Повтор01 не выполнялся. Отдельный02 разрешён протоколом868a784a5.
