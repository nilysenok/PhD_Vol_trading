# Независимый offline bulk parity contract — только synthetic подготовка

Владение: source_alfred_bulk_parity/. Никакой import downloader/transport,
новых HTTP или actual numeric reads. V2 collection отдельно продолжается.
Ожидается VIXCLS: vintages2014-06-07/2018-01-03, bulk window
2014-05-17..2018-01-03. Reference bindings читаются как SHA metadata,
solo CSV тела сейчас не открываются. Actual ZIP schema independently PASS; actual quote rows пока закрыты.

1. ZIP type/size/member paths/count/CRC/encryption/symlink, README identity
   и exact vintage list/header ДО CSV numeric values.
2. Все date grids/window/order/row widths проверяются строками.
   Любая cell date>еёcolumn vintage обязана быть provider-missing ДО Decimal.
3. Проверить SHA/header/datewindow каждого solo reference, затем полные
   old windows: различать absent row и present provider NA. Не intersection.
4. Только после всех pre-numeric gates сравнить Decimal/NA точно,
   без tolerance/fill/transforms. Outside-reference numeric cells не читать.
5. Fixtures: current header, README drift, future nonmissing, unequal full
   grids/NA-vs-missing, numeric differences, corrupt ZIP/reference SHA.
6. runner.py подготовлен, но actual запуск требует отдельного root offline
   numeric grant после commit code/schema/review. Grant root_commit обязан
   быть ancestor HEAD; git show сверяет байты всех sealed входов. До body
   reads проверяются grant, reviews, signed schema и reference metadata;
   SHA обоих solo bodies проверяются до raw CSV date parsing.
   Source-model/predictor admission false. Итог ACTUAL_PARITY_RESULT.json
   immutable: повторный запуск при его наличии STOP до body reads.
