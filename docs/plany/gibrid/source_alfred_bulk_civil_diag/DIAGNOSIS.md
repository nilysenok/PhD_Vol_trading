# Future-cell STOP: независимая raw диагностика

Первый полный bank source audit остановлен ДО Decimal. Frozen reader/gates,
root grant/logs и исходный критерий не менялись. Ни fill/drop/NA repair,
ни повторных HTTP. Отдельная диагностика строк, numeric conversions0.

Ровно6 нарушений: C13 обоих VIXCLS/VXVCLS, observation_date2018-10-08
в колонках vintages2018-10-05/06/07 (ordinals46/47/48). Exact header
mapping совпадает с заданным plan; token category NUMBER_LIKE_STRING,
не пустая ячейка/dot/whitespace/NA-word. Все3 tokenSHA совпадают внутри
каждого ряда; сам token/value не опубликован и численно не преобразован.
Остальные26 batches прошли raw date/future-mask scan, не numerical audit.
Полные category/SHA/date traces: FUTURE_CELLS.json.

Сохранённое METHOD_SUPPLEMENT источника source_alfred_vix_method
подтверждает labels/history и условный ALFRED D+2 civil-day contract.
Оно не документирует исключения для future-dated observations2018-10-08.
Причина провайдера остаётся UNKNOWN: не доказаны holiday-shift, неверный
observation label, backfill, ingestion error или иное объяснение. Сходство
трёх соседних колонок — факт raw carrier, не доказательство причины.

Полный bank source numerical audit НЕ ПРОЙДЕН, не считать metadata
completion либо прежние двухвинтажные finite certificates полным допуском.
No source-model/predictor admission; RussianY/forecast/model reads0.
