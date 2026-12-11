# Targeted unit trace43B — только план, actual GO пока нет

Проверяем ТОЛЬКО прежний S4 B20q50+dv, без контрфактической стратегии,
нового параметра/trial, P&L пересчёта или изменения source/метрик/порогов.
Предыдущий own barsim43 и admission остаются историческими; gate43 HOLD.

Вопрос1: есть ли реально ПРИНЯТЫЕ quality-gate исходные фазы, чьё
20-переходное окно на дне решения включает пару raw OHLC по разные
стороны известной IRAO boundary20.01.2015? Решение берётся ОДИН раз
по последнему completed OWN дневному бару до исходного старта.
Вопрос2: переносится ли исходная базовая фаза через boundary? Это
отдельный inherited-base факт, сам по себе не доказывающий ошибку
нового overlap. B43 не сравнивает F/H, правило44 сюда не переносим.
Контекст: только literal saved IRAO P/G/cost/entries на unitday,
не пересчёт эффекта/не коррекция/не гипотетический результат.

Будущий разрешённый диагностический процесс:
1. Один Arrow read прежнего rawH1 source, ticker==IRAO,
   datetime<2021-12-31, с самого начала для точного начального состояния
   ST40/H4 и CN50/H1. Никаких2022/heldout. Только OHLC/time.
2. Собственная прежняя rawST+CN AND-entry/OR-hold реконструкция базовой
   фазы IRAO, без rank/allocator/портфельных весов/доходностей. Soft
   mf100e50 меняет лишь multiplier, не raw base state и не quality
   admission; индекс/ставка для данного вопроса не нужны и не читаются.
3. Прежняя OHLC aggregation/OWN daily sequence; собственный overlap20,
   exact≤.50/history, frozen whole phase. Для каждого решения сохраняются
   все20 пар дат, literal overlap и признак known-unit-boundary crossing.
   Выводятся все принятые/отклонённые cross-window случаи и отдельно
   inherited base phases, пересекающие границу. Не сжимаем даты иначе,
   чем заданная source43B OWN daily sequence; no GLOBAL17 защита уB.
4. Второй, saved-only Arrow read ТОЛЬКО daily ряда этого же кандидата,
   tickerIRAO/date20.01.2015 с явным date<2021-12-31, fields P/G/C/E.
   Literal значения для контекста, без нового P&L/метрик/контрфактов.
5. Source/code/файловыеstat/manifest pins before-after; output толькоTMP.
   Если окно пересекает единицы при принятом решении — это concern
   нового признака; если фаза лишь унаследована, так и назвать отдельно.
   Итог не отменяет/подтверждает допуск автоматически — parent decision.

Actual execution НЕ разрешён этим планом. Подготовить короткий checker,
AST/text/hash only, прислать parent команду и SHA ДО первого data read.
