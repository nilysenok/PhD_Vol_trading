# ALFRED VIXCLS/VXVCLS: ограниченный pilot подтвердил свежие as-of состояния

Dupcheck отличил старый current FRED VIXCLS (К 26/29/32) от PIT vintages.
В проверенных source passports и MECHANISMS admitted daily ALFRED VIX/VXV
нет. Редкий Cboe VXV capture и VVIX — другие версии/каналы, не дубликат.

Выполнены ровно 12 исходно запланированных single-series запросов,
два коротких окна 2014/2018, максимум 2 concurrent, timeout30s.
Суммарные тела 3237 байт включая failed/orphan; paired/retry не было.
Российские данные, Y/fit/forecast scoring не читались/не выполнялись.

## Девять проверенных снимков

| Ряд/окно | Подтверждённые vintages | Latest observation | Age на earliest origin D+2 |
|---|---|---|---:|
| VIXCLS 2014 |16.04 и 18.04|16.04 и 17.04|2–3 дня|
| VXVCLS 2014 |18.04|17.04|3 дня|
| VIXCLS 2018 |03/04/05.01|03/04/05.01|2 дня|
| VXVCLS 2018 |03/04/05.01|03/04/05.01|2 дня|

Для всех девяти exact historical header, request/final URL, hash, window,
уникальность/сортировка дат и finite positive values прошли.
В каждом 2018 snapshot14 известных строк и 2 явных NA (25.12 и 01.01).
Каждая последовательная vintage 2018 добавляет 1 известный observation;
значения на перекрытии не изменились в четырёх adjacent comparisons.
У VIX 16→18.04.2014 также 0 numeric/NA изменений на 14 общих датах,
плюс 1 новое observation. Это локальная сверка, не гарантия отсутствия
пересмотров на всём интервале и не заявление о первой публикации каждой точки.
В 2014 CSV часть нерабочих дат пропущена; в 2018 праздники представлены NA.
Их не превращали в ноль и не восстанавливали календарным backfill.

## Первый отказ и его исправление сохранены

VXVCLS request vintage 16.04.2014 получил HTTP200 и колонку
VXVCLS_20261216. Это текущая редакция, не запрошенный historical as-of.
Header gate остановился до числового разбора этого тела. Статус до первой
подтверждённой vintage — NO_VERIFIED_ASOF, не значение/NA.
Тело физически в quarantine/, mapping и hash в FIRST_STOP.json.

Начальный writer проверял HTTP внутри pair, а header только offline.
После обнаружения подмены collector немедленно остановлен SIGINT;
два in-flight 17.04 тела сохранились как incomplete orphans без полного
request-result trace, один из них пуст. Их не повторяли и не принимали.
Сохранились pilot_attempt1.py, manifest_first_pair.json и FIRST_STOP.json.
Первоначальное поле receipt_utc на самом деле request-start; это явно
отмечено в FIRST_STOP, не используется как историческое время receipt.

После диагностики root разрешил оставшиеся 8 исходных запросов.
pilot_remaining8.py пишет полный result каждого worker до следующей pair,
проверяет exact header внутри pair ДО следующей pair и CSV numeric parse.
Все 8 прошли, statuses/headers/hashes сохранены. Повторов первых 4 нет.
Новые request_started_utc и receipt_utc разделены. Raw headers с cookies
только локально в local_headers/; public manifests удаляют Set-Cookie/2.

## Метод, oldest vintage и граница вывода

METHOD.md содержит прямые ALFRED/Cboe/SEC ссылки. VIX —30-day implied
SPX volatility; VXV —constant 3-month, не CFE futures и не российская RV.
ALFRED metadata Units меняется Percent→Index 17.04.2014. Наблюдавшиеся
14 общих значений VIX не изменились, но это не универсальное доказательство
масштаба всей серии. Cboe circular отдельно меняет spot VIX options universe
с 06.10.2014 (Weeklys), не следует смешивать эти два события.

Metadata Release Dates начинаются 22.11.2010 для VIX и 17.04.2014 для VXV.
Это не полная проверка самого старого vintage VIX. Реально проверенные
as-of тела здесь начинаются 16.04.2014 VIX и 18.04.2014 VXV. Orphan 17.04
не продвигается в PASS, даже если его header выглядит историческим.
Pre-first fallback показывает, почему observation date не доказывает PIT.

Условный conservative clock ALFRED civil-day D+2 перенесён из принятой
семантики NFCI, не из текущего HTTP Date и не из предположения о timezone.
Две трёхдневные группы не доказывают непрерывный daily архив 2014–2019,
полную historical methodology continuity или прогнозную полезность.
Но 2018 группа показывает реальные последовательные свежие состояния
при same-vintage synchronisation обоих индексов. Ratio/slopes не считались.

Результат: bounded CSV pilot PASS для 9 конкретных verified snapshots;
pre-first VXV NO_VERIFIED_ASOF;2 orphans incomplete. Расширение collection
требует отдельного плана/review. Source-model/predictor admission=false.

CHECK: python3 docs/plany/gibrid/source_alfred_vix_pilot/check_verified.py
