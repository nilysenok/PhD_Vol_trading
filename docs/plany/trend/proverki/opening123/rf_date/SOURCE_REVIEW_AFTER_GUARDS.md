# Независимый source-only review трёх RF guards

Проверены полный scanner и diff относительно сохранённого initial source.
Сам reviewer не импортировал scanner и не выполнял fake/actual jobs.
Root измерил initial RED:3semanticfail21pass; текущий GREEN запускает root.
Этот документ — source verdict, не результат настоящего date probe.

Initial SHAea51e8e0546accaa32497d4ea051a585a5b346c549093ce818ed92773006e2b8.
Current SHA152ca94b59ed011cacb143c7153e086ea71bae8a9bd9d65a0c9941b8c1d2aaec.
Exact path-list SHA194a57e09be7af5e9a09b2a069c4996b5d96e3a012f8fc376e14d8a71b8bd72d.
Tests unchanged f82ab05a… /59981445…; matching inventory positive control
сохранён. ROOT/fullwrapper не менялись. Source verdict: PASS6/6.

1. Header access PASS. Первый find ограничен первыми5 bytes; comma допустима
   только в0 либо4, token только empty/date. Это выполняется ДО поиска newline
   или полного header slice. Missing header с future-first-date отвергается
   прежде его numeric payload. Затем допустим только первый header≤256bytes,
   whitelist known numeric column names. Это одобренное root исключение для
   metadata header; 256-byte data prefix не материализуется.
2. Future boundary PASS. Дата каждой data row берётся из first10bytes,
   comma обязана следовать непосредственно. После ISOcalendar parsing ветка
   day>2026-02-03 вызывает STOP прежде body newline/quote find или slice.
   Body future row не декодируется, не парсится и не сохраняется.
3. Inventory PASS. Список текущих файлов равен exact approved path-list,
   обе длины1240, expected sorted/unique. Проверка ДО source stats/CSV probes.
   Одной совпавшей численности больше недостаточно.
4. Output PASS. Target resolve сравнивается с resolve('/tmp') на обеих
   сторонах, затем открывается exclusive x. Исправлен macOS alias/private/tmp;
   Root output запрещён. Никаких изменений содержимого CSV нет.
5. Access/stat PASS. После accepted date rest record лишь C-find skip иquote
   rejection: numeric bytes не материализуются/декодируются. FD/path stats
   сверяются до/после каждого map, inventory/allstats после всего probe.
   Stat drift даёт UNKNOWN даже при прежнем результате STOP/BOUNDED.
6. Scope PASS. Нет pandas/readline/float parser/полного payload hash/tail seek,
   только дата/metadata. Остальная будущая ветка иdate/order/stat logic не
   изменились. Модели/доходности/новые агрегаты не считаются.

PoisonMM tests проверяют логический API access. mmap page faults/prefetch и
C vector loads не являются физической изоляцией страниц; такая гарантия
не заявляется. Итог actual probe может подтвердить лишь date range текущих
stat-bound файлов, не финансовые значения и не их SHA-сертификат.

Разрешение actual probe остаётся у root после его24GREEN. При UNKNOWN/STOP
нельзя объявлять current-boundary закрытой и продолжать читать RF payload.
