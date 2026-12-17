# ALFRED: несколько vintages одного ряда, только документация

17.12.2026. Data endpoints/CSV/API не запрашивались, формы не отправлялись,
credentials не искались. Quotes и модельные значения не читались.
Действующий dense2302 collector/protocol не менялся.

## Документированная публичная web-форма

[Официальный Download Data Help](https://alfred.stlouisfed.org/help/downloaddata)
описывает форму Download Data со страницы ОДНОГО series:

- Можно выбрать несколько revision vintage dates и дополнительно ввести
  произвольные vintage dates, разделённые **пробелами**.
- Режим Observations by Vintage Date, All Observations даёт observation
  dates по строкам и запрошенные vintage dates по столбцам; каждый столбец
  — состояние наблюдений на соответствующий исторический день.
- New and Revised Observations Only содержит только впервые появившиеся
  или пересмотренные значения; это НЕ готовые полные as-of snapshots.
- Zipped Tab Delimited Text содержит data и README; README описывает
  attributes по real-time periods и перечисляет выбранные vintages.
- Для Excel документация описывает разделение на worksheets после255
  vintage columns; это не подтверждённый request limit публичного text ZIP.

Help представляет это как public web workflow, без упоминания API key.
Это документальный положительный результат для multi-vintage web export,
но не проверка нынешнего form action, POST/GET payload, session требований,
пределов размера или успешного anonymous download. Точный машинный URL
без key пока НЕ подтверждён. Предполагаемая HTML-form ссылка
`https://alfred.stlouisfed.org/downloaddata/?seid=GNPC96` оказалась
недоступной web tool; это не HTTP-вердикт и не подтверждение её синтаксиса.
Никакого обхода/повторного data probe не было.

## API — другой интерфейс, ключ обязателен

[Официальный fred/series/observations](https://fred.stlouisfed.org/docs/api/fred/series_observations.html)
для одного series_id документирует:

- api_key обязателен; anonymous API путь здесь не установлен.
- vintage_dates — список YYYY-MM-DD через **запятые**.
- output_type2 означает полные observations by vintage date,3 — только
  new/revised,1 — real-time intervals,4 — initial releases.
- Поддерживаются JSON/XML/XLSX/ZIP CSV; для daily series при output_type2
  указаны пределы450 CSV или225 XLSX vintages на запрос.

Comma-vintage syntax API НЕ переносится на public `alfredgraph.csv`.
Поддержка нескольких vintage через запятую в graph CSV не доказана;
paired-ID маршрут остаётся quarantined. Ключи/регистрация не запрашивались.

## Следствие для будущей эффективности

Возможен отдельный будущий review public multi-vintage text-ZIP workflow,
если точная форма/семантика допускают ограниченные anonymous batches.
Нужны свои URL/body/header checks, явные выбранные vintages, полный режим,
проверка columns/README/NA и bitwise parity с уже admitted одиночными
снимками. Этот документ не разрешает такой пилот или замену текущего
коллектора; bulk сам по себе не доказывает PIT receipt/D+2 или source admission.
