# Тот же реальный ZIP: независимая metadata/schema PASS

Проверен только уже полученный артефакт. Дополнительных HTTP/POST0,
CSV rows и numeric values0. Оригинальный failed receipt не заменён:
SHA2160bd93d5809278042a7408972ae0e361ff27d607ddabb5eef0a9fe958ea93c.
Исходная подпись подготовки относится к commitad4f871fb; её validation.json
не переписывалась вслед за изменением grammar parser.

## Подтверждённое содержимое

ZIP5282bytes, SHA9770f550c0f0f95134801f62fc0d2b2fd3cfda3d2f58c742da78f3d2a5a7c306.
Два безопасных members: README.txt1731bytes и
vintages_starting_2014-06-07.csv16959bytes; суммарно18690uncompressed.
Оpaque чтение/CRC не декодирует data rows; декодирован только CSV header.

README сообщает Series ID VIXCLS и Output Format «Observations by Vintage
Date, All Observations». Units:Index с17.04.2014; Frequency:Daily,Close.
Это label metadata, не доказательство преобразования annualized units.
Настоящий footer называется «Vintage Dates Specified:», за ним dashed
разделители и ровно2014-06-07,2018-01-03. Header:

    observation_date,VIXCLS_20140607,VIXCLS_20180103

Таким образом, лишнего/current vintage в header нет. Слово Current в
Real-Time End атрибутов и File Created2026 — metadata нынешнего export,
а не выбранные snapshots и не время первой исторической публикации.
Дата2014-06-07 в filename относится к vintage, не observation window.

## Почему это исправление checker, а не данных

Первый STOP был только из-за того, что regex понимал «Vintage Dates:»,
но не документированный фактический footer с «Specified». Единственное
изменение contract.py — anchored section heading с optional Specified.
Transport, POST payload, decoder режим, issued data и bounds не менялись.
Old и new synthetic suites, включая лишний/current footer и invalidUTF8
после header, проходят. Это не удаление неудобного observation/column.

Primary schema replay создан отдельным schema_metadata_v2.json и сверён
с независимым разбором строк README/footer и exact header. Original
false download_metadata.json и bytes ZIP остались неизменными.
Новое разрешение на HTTP этим исправлением не выдаётся; повтор запрещён.

## Что ещё не доказано

Captured POST payload SHA совпадает с заранее заданным unitslin,
file_type2,file_formatcsv,двумя vintages и window2014-05-17..2018-01-03.
Это доказательство REQUESTED window и advertised FULLsnapshot mode.
Фактические observation dates, NA/future-cell semantics, полнота windows
и значения ещё НЕ проверены: CSV rows не читались.

Следующий отдельный offline numeric grant может разрешить строгий
Decimal/NA parity с двумя уже bound single-CSV snapshots на их собственных
windows. Сначала date/column/future-cell masks, затем Decimal; раннему
vintage нельзя присвоить поздние nonmissing observations. Такой grant
не следует автоматически из настоящей schema подписи.

Это наблюдённый положительный transport/schema результат anonymous public
POST200 ZIP после GET200, всего2requests/352741BODYbytes. Он не устанавливает
предел public batch size, полноту daily archive или возможность заменить
текущий RecoveryV2 без отдельного протокола. Source/model/predictor
admission остаётсяfalse, V2 budget/ledger и frozen models не менялись.

CHECK: `python3 -W error -m docs.plany.gibrid.source_alfred_bulk_pilot_review.schema_replay --check`
Выход: schema_validation.json; primary sidecar SHA также привязан.
