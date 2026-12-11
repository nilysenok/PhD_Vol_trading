# Final source-peer: точный legacy header alias

Source verdict PASS4/4. Проверен actual diff и текущий полный access contract;
reviewer не запускал дополнительный fake job или настоящий RF probe.
Parent сообщил27passed0.04s, лог /tmp/trend_rf_probe_alias_green.log.

Before alias SHA152ca94b59ed011cacb143c7153e086ea71bae8a9bd9d65a0c9941b8c1d2aaec;
current SHA4713ba0c30065baf27a08fbbb54afdc872b78ee67263be724fb24e6ff29f6bac.
Все3 tests unchanged: f82ab05a… /59981445… /709a83bb….

1. Добавлен только точный b'Unnamed: 0', принятый root как существующий
   positional index alias. Ни regex для произвольных названий, ни startswith
   не используется. Nearlabel Unnamed: O по-прежнему отвергается.
2. First comma теперь ищется максимум в первых11 bytes; разрешены позиции
   0/4/10 и точные tokens empty/date/Unnamed: 0. Эта проверка остаётся ДО
   newline и полного metadata header. Future-first-row YYYY-MM-DD имеет
   длину10, но не равен alias, поэтому отвергается ДО numeric body access.
3. HEADERS по-прежнему допускает только известные numeric-column suffixes,
   header≤256. Сам date-row loop не изменён: строгие10bytes/ISOdate/order,
   branch >03.02.2026 ДО body newline/find/slice. Никакого финансового parser,
   полного payload hash, tail seek или pandas не добавлено.
4. Exact inventory1240, TMP resolve/x output, FD/path/allstats logic byte-level
   source diff не затронуты. Initial UNKNOWNafter993 остаётся историческим
   результатом; alias acceptance не объявляет настоящий диапазон проверенным.

PoisonMM доказывает логический API доступ, а не физическую page/cache
изоляцию mmap. Итог current-file boundary всё ещё требует отдельного actual
date-only probe root. Этот PASS сам не читает ни одной реальной CSV строки
и не разрешает читать numeric payload после cutoff при любом STOP/UNKNOWN.
