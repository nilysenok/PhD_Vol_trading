# Предложение dense as-of покрытия 2014–2018 — НЕ ЗАПУЩЕНО

Цель source-only: проверить точный snapshot origin−2 для каждого заранее
зафиксированного разрешённого origin, с явной свежестью. Это измеримый
иной канал, чем stale weekly quote или редкие Cboe captures. Предварительный
pilot показывает age2 дня в 2018, но не гарантирует это на всей истории.

## Зафиксированная сетка без новых model данных

Из прежнего независимо проверенного NF early520 source coverage извлечено
ТОЛЬКО поле origin. Имена файла/hash в dense_plan_metadata.json.
Это 1152 даты 09.06.2014–29.12.2018. Их CSV/hash сохранены как
DENSE_ORIGINS.csv; никаких RV/Y/model arrays здесь не читалось.

Для origin s требуем exact vintage D=s−2calendar days, обе серии
VIXCLS,VXVCLS отдельно. D диапазон 07.06.2014–27.12.2018, всего 2304
series-vintage keys. Список DENSE_REQUESTS.csv создан offline.
Две ключевые записи (обе серии D=03.01.2018) уже имеют exact verified
pilot response с тем же query/window; их SHA/path отмечены REUSE_VERIFIED_EXACT.
Оставшиеся 2302 одиночных запроса только предложены, не выполнены.
Предполагаемый scope не включает Jan–May2014 без разрешённых origin,
2019 или OOS. Orphan/wrong-header тела не используются и не повторяются.

## Bounded исполнение после отдельного решения

- До сети независимый review exact request list/hash и synthetic guards.
- Максимум 2302 новых single-series requests,2workers, timeout30s.
  Никаких paired/multi-vintage probes, current-history запросов, auth,
  JS/cookie/UA overrides или автоматических retry.
- По 26 уникальных D в chronological chunk. Перед каждой pair сохраняется
  checkpoint; после response worker atomically пишет body/request/result
  до продолжения scheduler. В перерыве не терять in-flight metadata.
- Окно как в pilot: cosd=D−21days,coed=D. Максимум 8000 байт/тело;
  общий бюджет 2 МБ включая failed/truncated responses. Перед pair держать
  резерв 16002 байта на два sentinel reads, иначе STOP до запросов.
- Коллектор не исполняется на import.
  Дубли request keys, незаявленный URL или незаявленная дата — STOP.
- В runtime BEFORE numeric parse и следующей pair: HTTP200, финальный
  URL ТОЧНО requested URL, Content-Type application/csv (observed pilot),
  exact SERIES_YYYYMMDD header, нужная одна колонка. Любая подмена/HTML,
  429/auth/transport ошибка/redirect — STOP; тело и headers сохраняются.
  Endpoint pre-first current fallback известен: нельзя менять vintage
  label, подставлять текущий ряд либо считать его provider NA.
- Числа парсить только после header/URL/window gate: date uniqueness,
  sorting, finite/missing semantics. Все необычные sign/zero cases
  сохранять отдельно для диагностики, не фильтровать/заменять молча.
- Любой повтор сбоя только после конкретной диагностики/отдельного
  разрешения, новый attempt с прежним failure hash. Первые отказы не стирать.
  Безопасные publication copies исключают ТОЛЬКО cookie headers, body hashes
  не меняются; raw headers локально, не для git.

## Clock, missingness и независимая приёмка

Требуется именно D=s−2; более ранний скачанный snapshot не замещает
недокачанный D. Missing expected vintage=NO_COLLECTION/STOP, не источник NA.
Граница исторического дня по Москве строго раньше origin, IANA timezone;
D+2 — условный civil-day bound, не доказанный max ingestion lag.

Для каждого source/origin записать exact vintage, last observation row,
last finite observation, оба age, NA/empty/sign diagnostics, body SHA.
NA праздников и отсутствие даты различаются; пропуск не становится нулём.
Last finite внутри ТОГО ЖЕ verified snapshot допустим лишь как отдельное
описательное поле с age, не как восстановленная daily release history.
Исторические значения из позднего snapshot назад не присваиваются.

Сверить adjacent overlaps/revisions и фактическую частоту обновлений;
разобрать 2014method change как ограничение as-released индекса, без
ретро regime flag. Проверить синхронные as-of обоих индексов, но не
строить VXV/VIX slope автоматически. Сопоставить только source states/ages
с неизменённым NF source calendar, без российских целей/потерь.

Полнота 2304keys и independent hashes/CSV/clock/revisions/units/API
проверяется отдельным reserve audit. Частичный chunk не объявляется полным
допуском. До отдельной подписи source-model и predictor admission=false.
Никакие norm/coefficients/fit/full scoring не входят в этот план.
